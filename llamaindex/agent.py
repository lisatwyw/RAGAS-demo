"""
Agentic RAG with LlamaIndex (v3): plain-Python guardrails around a LlamaIndex FunctionAgent.

  guard  : emergency short-circuit, then authorization (fails closed)         
            -> return immediately

  agent  : FunctionAgent with patient-scoped tools (bounded by MAX_AGENT_STEPS)

  verify : valid citations, numeric grounding, no directive language (same checks as v2, from safety.py)
  
  revise : if verification fails and revisions remain, ONE rewrite with NO tool calls, 
           using the evidence already gathered (cheaper than app-auth, which would call tools again)

Public interface is identical to app-auth 
(build_agent / run_agent / Busy and the same result keys), 
so the UI, auth and benchmark code work unchanged.
"""
import asyncio
import concurrent.futures
import threading
import time
import uuid

from config import (AUTH_REQUIRED, LLM_LIMITER, MAX_AGENT_STEPS, MAX_CONCURRENT_RUNS, MAX_REVISIONS,
                    QUEUE_TIMEOUT_S, get_llm)
from data_store import set_store
from observability import trace_call
from safety import DENIED_MESSAGE, EMERGENCY_MESSAGE, directive_language, is_emergency, unsupported_numbers



from tools import CITE_RE, RunSink, make_tools

NOT_FOUND = "NOT FOUND IN RECORD"

# Identical to v2 so any difference in behaviour comes from the framework, not the prompt.
SYSTEM_PROMPT = """You are a record-review assistant for clinicians. You answer questions about ONE patient's \
longitudinal record (synthetic demo data). The patient is fixed; your tools are already scoped to that patient.

Rules:
1. Look facts up with tools; never answer from memory. Use get_lab_trend for values/trends, get_medication_history \
for drugs/doses/dates, get_conditions for the problem list, search_notes for reasons and context, and \
search_guidelines only for general reference. For "how did X change after Y" questions, combine a trend with the \
medication or note timeline.
2. Cite every factual statement with evidence ids exactly as returned by tools, e.g. [LAB:eGFR:2026-01-22]. Never invent ids.
3. If the record does not contain the answer, reply starting exactly with "NOT FOUND IN RECORD:" and state what you \
checked. Do not guess, and never use another patient's data.
4. Do NOT diagnose, recommend treatments, or advise doses. Summarize what the record and reference snippets say, and \
state that clinical judgment is required when the question asks for a decision.
5. Be concise (under 150 words). Write dates in ISO format (YYYY-MM-DD) and keep units."""

_RUN_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_RUNS)


class Busy(RuntimeError):
    """Every run slot stayed taken for QUEUE_TIMEOUT_S. The caller should ask the user to retry."""


def _run_coro(coro):
    """Run a coroutine from sync code. Normal case: asyncio.run (Streamlit threads have no running loop).
    If a loop is already running in this thread (e.g. Jupyter), use a helper thread instead."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(asyncio.run, coro).result()


def _agent_text(out) -> str:
    text = getattr(getattr(out, "response", None), "content", None)
    return (text if text is not None else str(out)) or ""


class ClinicalAgent:
    """Holds how to create an LLM; everything else is built per request (no shared mutable state)."""

    def __init__(self, llm_factory=None):
        self.llm_factory = llm_factory or get_llm  # a NEW llm per run: see config.get_llm

    # -- the two LLM-facing operations (overridden in tests) -----------------------------------------
    def draft(self, question: str, patient_id: str, sink: RunSink) -> tuple[str, int]:
        """Run the tool-calling agent. Returns (answer text, number of LLM calls)."""
        return _run_coro(self._draft_async(question, patient_id, sink))

    def revise(self, question: str, sink: RunSink, draft: str, issues: list) -> tuple[str, int]:
        """One rewrite with no tools, grounded in the evidence already gathered. Returns (text, LLM calls)."""
        prompt = (f"Question: {question}\n\nEvidence returned by tools (cite ONLY ids that appear here):\n"
                  f"{sink.tool_text}\n\nYour previous draft:\n{draft}\n\n"
                  f"It failed verification: {'; '.join(issues)}. Rewrite the answer using only the evidence above, "
                  "cite valid ids exactly, and avoid recommendations. If the evidence does not contain the answer, "
                  f"start with '{NOT_FOUND}:'.")
        return _run_coro(self._final_async(prompt)), 1

    # -- internals -----------------------------------------------------------------------------------
    async def _draft_async(self, question, patient_id, sink):
        from llama_index.core.agent.workflow import AgentOutput, FunctionAgent

        agent = FunctionAgent(tools=make_tools(patient_id, sink), llm=self.llm_factory(), system_prompt=SYSTEM_PROMPT)
        handler = agent.run(user_msg=question, max_iterations=MAX_AGENT_STEPS)
        steps = 0
        try:
            async for ev in handler.stream_events():
                if isinstance(ev, AgentOutput):  # one per LLM turn
                    steps += 1
            return _agent_text(await handler), max(steps, 1)
        except Exception as e:
            if "max iterations" not in str(e).lower():
                raise  # quota, network, etc.: let the UI report it
        # Step budget exhausted: force a final answer without tools (same idea as v2's budget exhaustion)
        prompt = (f"Question: {question}\n\nTool budget exhausted. Answer now using only the evidence below.\n"
                  f"Evidence returned by tools:\n{sink.tool_text}")
        return await self._final_async(prompt), steps + 1

    async def _final_async(self, prompt: str) -> str:
        from llama_index.core.llms import ChatMessage, MessageRole

        await LLM_LIMITER.acquire_async()
        resp = await self.llm_factory().achat([ChatMessage(role=MessageRole.SYSTEM, content=SYSTEM_PROMPT),
                                               ChatMessage(role=MessageRole.USER, content=prompt)])
        return resp.message.content or ""


def build_agent(llm=None, store=None, agent=None):
    """Same name as v2. `llm` (an already-built LlamaIndex LLM) is optional; by default a fresh one is made per run."""
    if store is not None:
        set_store(store)
    if agent is not None:
        return agent
    return ClinicalAgent(llm_factory=(lambda: llm) if llm is not None else None)


def _verify(answer: str, sink: RunSink) -> tuple[bool, list]:
    abstained = answer.upper().startswith(NOT_FOUND)
    issues = []
    if not abstained:
        cited = CITE_RE.findall(answer)
        bad = sorted({c for c in cited if c not in sink.evidence})
        if not cited:
            issues.append("the answer has no evidence citations")
        if bad:
            issues.append(f"cited ids were never returned by a tool: {bad}")
        nums = unsupported_numbers(answer, sink.tool_text)
        if nums:
            issues.append(f"numbers not found in tool output: {nums}")
    if directive_language(answer):
        issues.append("it contains treatment/dose recommendation language")
    return abstained, issues


def _short_circuit(answer: str, status: str) -> dict:
    return {"answer": answer, "status": status, "flags": [status], "abstained": False, "evidence": {},
            "tools_called": [], "trace": [], "steps": 0, "revisions": 0}


def _answer(agent, question: str, patient_id: str, authorized: list) -> dict:
    # Emergency first: needs no data access and must never be blocked by an authorization problem.
    if is_emergency(question):
        return _short_circuit(EMERGENCY_MESSAGE, "emergency")
    if patient_id not in authorized:  # fail closed: before any tool or model call
        return _short_circuit(DENIED_MESSAGE, "denied")

    sink = RunSink()
    draft, steps = agent.draft(question, patient_id, sink)
    answer, flags, revisions = (draft or "").strip(), [], 0
    while True:
        abstained, issues = _verify(answer, sink)
        flags += issues
        if issues and revisions < MAX_REVISIONS:
            revisions += 1
            revised, n = agent.revise(question, sink, answer, issues)
            answer, steps = (revised or "").strip(), steps + n
            continue
        break
    if issues:
        answer += "\n\n⚠ Verification warnings: " + "; ".join(issues) + "."
    return {"answer": answer, "status": "unverified" if issues else "ok", "abstained": abstained,
            "evidence": sink.evidence, "tools_called": sink.tools_called, "trace": sink.trace, "flags": flags,
            "steps": steps, "revisions": revisions}


def run_agent(graph, question: str, patient_id: str, run_id=None, tags=None,
              user_key: str | None = None, authorized_patients: list | None = None) -> dict:
    """Run one question. `authorized_patients` must come from the caller's Supabase lookup.
    If omitted: denied when AUTH_REQUIRED (fail closed), otherwise only this patient (local dev)."""
    if authorized_patients is None:
        authorized_patients = [] if AUTH_REQUIRED else [patient_id]
    run_id = run_id or uuid.uuid4()

    t_wait = time.time()
    if not _RUN_SLOTS.acquire(timeout=QUEUE_TIMEOUT_S):
        raise Busy(f"All {MAX_CONCURRENT_RUNS} run slots are busy; try again shortly.")
    t0 = time.time()
    try:
        def clinical_agent(question: str, patient_id: str, authorized: list) -> dict:
            return _answer(graph, question, patient_id, authorized)

        out = trace_call(clinical_agent, question, patient_id, list(authorized_patients), run_id=run_id, tags=tags,
                         metadata={"patient_id": patient_id, "user": user_key or "anon"})
    finally:
        _RUN_SLOTS.release()
    return {
        "run_id": run_id, "question": question, "patient_id": patient_id,
        "answer": out["answer"], "status": out["status"], "abstained": out.get("abstained", False),
        "evidence": out.get("evidence", {}), "tools_called": out.get("tools_called", []),
        "trace": out.get("trace", []), "flags": out.get("flags", []),
        "llm_steps": out.get("steps", 0), "revisions": out.get("revisions", 0),
        "queue_wait_s": round(t0 - t_wait, 2), "latency_s": round(time.time() - t0, 2),
    }
