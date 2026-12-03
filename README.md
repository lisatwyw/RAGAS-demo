# RAGAS-demos

Agentic RAG for longitudinal clinical-record review, built on **synthetic patients only**. Not medical advice.

| Library | Role in this project |
| :-- | :-- |
| LangChain | Model/provider abstraction, tools, documents and vector stores |
| LangGraph | Orchestrates the agent as a graph: execution takes different paths depending on the situation |
| LangSmith | Tracing, testing and debugging, with PHI-redacting hooks |
| RAGAS | Evaluates how well the RAG pipeline works |
| Supabase (v2) | Sign-in, per-user patient access (row-level security), audit log, shared usage limits |

## Versions

| Version | What it is | Live demo |
| :-- | :-- | :-- |
| **v1** (`v1.0.0`, branch `release/v1`) | RAGAS demo. No sign-in; per-session rate limit | [Posit Connect Cloud](https://lisatwyw-ragas-demo.share.connect.posit.cloud) |
| **v2** (`v2.0.0`, `main`) | Adds Supabase authentication, per-patient authorization, audit log, concurrency limits | [Posit Connect Cloud](https://lisatwyw-ragas-with-auth.share.connect.posit.cloud) |

See [CHANGELOG.md](CHANGELOG.md) for what changed and why.

<br/>

<img width="1356" height="470" alt="image" src="https://github.com/user-attachments/assets/b37b93aa-d32d-4677-a2d1-6eb33e51fea6" />

<br/>

## How a request flows (v2)

```mermaid
flowchart LR
    U[Clinician] --> L[Sign in with Supabase Auth]
    L --> G{gate}
    G -->|session expired| L
    G -->|patient not assigned| X[DENY and audit]
    G -->|over usage limit| R[RATE_LIMITED and audit]
    G -->|ok| A[ALLOW and audit]
    A --> AG[LangGraph agent]
```

Authorization is checked twice: once in `gate()` against the user's `care_team` rows (enforced by Postgres row-level security), and again inside the agent's `guard` node, which refuses any patient not in the user's authorized list.

<details>

<summary>LangChain</summary>

- `get_llm()` returns `ChatGoogleGenerativeAI` or `ChatOpenAI`
- `InMemoryRateLimiter()` keeps requests under Gemini's free-tier limit of about 12 per minute (per process)
- `@tool` functions expose labs, medications, conditions, notes and reference snippets; `patient_id` is hidden from the model and injected by the graph, so the model cannot choose which patient to read

</details>

<details>

<summary>LangGraph</summary>

**The clinical agent**

```mermaid
flowchart TD
    A([START]) --> B[guard]
    B -->|emergency or access denied| Z([END])
    B -->|ok| C[agent]
    C -->|tool calls| D[tools]
    D --> C
    C -->|final answer| E[verify]
    E -->|issues and revisions left| C
    E -->|pass or out of revisions| Z
```

- `guard`: emergency short-circuit, then authorization check (fails closed)
- `agent`: LLM with tools bound, bounded by a step budget
- `tools`: runs tool calls; `patient_id` always comes from state
- `verify`: deterministic checks for valid citations, numbers grounded in tool output, and no treatment or dosing language; one self-correction pass, otherwise flagged as unverified

**Toy example: a customer support agent**

<table>
<tr>

<td width="20%" valign="top">
<img width="334" height="624" alt="image" src="https://github.com/user-attachments/assets/0553918f-77ea-4d29-ba5d-d134cdd9df74" />
</td>

<td width="80%" valign="top">

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define shared state
class SupportState(TypedDict):
    question: str
    category: str
    answer: str

# 2. Define nodes
def classify(state):
    question = state["question"]

    if "payment" in question.lower():
        return {"category": "billing"}

    return {"category": "technical"}

def billing_agent(state):
    return {"answer": "Billing support response"}

def technical_agent(state):
    return {"answer": "Technical support response"}

# 3. Define routing logic
def route(state):
    return state["category"]

# 4. Create graph
builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("billing", billing_agent)
builder.add_node("technical", technical_agent)

# 5. Connect nodes
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {
        "billing": "billing",
        "technical": "technical"
    }
)

builder.add_edge("billing", END)
builder.add_edge("technical", END)

# 6. Compile and execute
graph = builder.compile()

result = graph.invoke({
    "question": "I have a payment problem"
})

print(result["answer"])
```

</td>
</tr>
</table>

```mermaid
flowchart TD
    A([START: Customer Question]) --> B[Classify Question]
    B --> C{Conditional Routing}
    C -->|Billing| D[Billing Agent]
    C -->|Technical| E[Technical Agent]
    D --> F[Billing Response]
    E --> G[Technical Response]
    F --> H([END])
    G --> H
```

</details>

<details>

<summary>LangSmith</summary>

- `observability.py` builds the per-run config (run name, tags, metadata, run ID) and attaches a tracer whose client redacts inputs and outputs before anything leaves the process
- Redaction covers SSNs, phone numbers, emails, MRNs, patient names, JWTs and API keys. It is **regex-based demo redaction** (TODO: proper de-identification service)
- Tags and metadata are not redacted
- Users appear only as a hashed key, never an email
- Thumbs up/down feedback is attached to the run ID

</details>

<details>

<summary>Safety and evaluation</summary>

- Deterministic verifier: citation validity, numeric grounding, no directive language; abstains with `NOT FOUND IN RECORD` when the record lacks the answer
- Emergency short-circuit before any model call
- RAGAS evaluation lives in [`evals/`](evals/). Results: _add faithfulness, context precision and abstention rate after running the same question set on v1 and v2_
- Offline tests for the auth gate, the service-key guard and redaction: see below

</details>

