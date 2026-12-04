
"""LangSmith helpers for the LlamaIndex version: PHI-redacting client, one trace per question, feedback logging.

LangSmith's automatic tracing attaches to LangChain/LangGraph runs. LlamaIndex has no such hook, so each question is
traced as ONE run via langsmith's @traceable (inputs/outputs redacted before leaving the process). You do not get the
per-node / per-LLM-call child spans that v2 produced: that granularity difference is part of the comparison.
"""
import os
import threading

from config import AUTH_REQUIRED
from safety import redact, redact_payload

_redacting_client = None
_client = None
_LOCK = threading.Lock()


def tracing_on() -> bool:
    return os.getenv("LANGSMITH_TRACING", "").lower() == "true" and bool(os.getenv("LANGSMITH_API_KEY"))


def redaction_on() -> bool:
    """Always on in authenticated mode; REDACT_TRACES=false only works for local development."""
    return AUTH_REQUIRED or os.getenv("REDACT_TRACES", "true").lower() == "true"


def get_client():
    """Plain client, used for feedback only."""
    global _client
    if _client is None and tracing_on():
        with _LOCK:
            if _client is None:
                from langsmith import Client

                _client = Client()
    return _client


def get_redacting_client():
    global _redacting_client
    if not tracing_on() or not redaction_on():
        return None
    if _redacting_client is None:
        with _LOCK:
            if _redacting_client is None:
                from langsmith import Client

                _redacting_client = Client(hide_inputs=redact_payload, hide_outputs=redact_payload)
    return _redacting_client


def trace_call(fn, *args, run_id=None, tags=None, metadata=None, **kwargs):
    """Call fn(*args, **kwargs), recorded as one LangSmith run when tracing is on; otherwise just call it.
    Tracing setup problems never block the call, and the function is never run twice."""
    client = get_redacting_client()
    if client is None:
        return fn(*args, **kwargs)
    try:
        from langsmith import traceable

        wrapped = traceable(run_type="chain", name="clinical_agent_llamaindex", client=client,
                            tags=list(tags or []), metadata=dict(metadata or {}))(fn)
    except Exception as e:
        print(f"tracing setup failed: {type(e).__name__}")
        return fn(*args, **kwargs)
    extra = {"run_id": run_id} if run_id else None
    return wrapped(*args, langsmith_extra=extra, **kwargs) if extra else wrapped(*args, **kwargs)


def flush() -> None:
    """Make sure traces are uploaded before attaching feedback to them."""
    for c in (get_redacting_client(), get_client()):
        if c is not None and hasattr(c, "flush"):
            try:
                c.flush()
            except Exception as e:  # observability must never break the app
                print(f"langsmith flush failed: {e!r}")


def log_feedback(run_id, key: str, score: float, comment: str | None = None) -> bool:
    client = get_client()
    if client is None or run_id is None:
        return False
    try:
        client.create_feedback(run_id=run_id, key=key, score=score, comment=redact(comment) if comment else None)
        return True
    except Exception as e:
        print(f"feedback failed ({key}): {e!r}")
        return False