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

# Deterministic verifier 

- Citation validity
- Numeric grounding
- No directive language (abstains with `NOT FOUND IN RECORD` when the record lacks the answer)
- Emergency short-circuit before any model call

# RAGAS evaluation  

- **Faithfulness**: Uses an LLM-as-judge to verify that every clinical statement in the agent's answer is strictly supported by the retrieved patient tool outputs

- **Context precision**

- **Abstention rate**: how reliably the agent refuses to guess when a clinical fact is missing from the synthetic patient's record

# Auto-runs to test

- Offline [tests](doc/tests.md) for the auth gate, the service-key guard and redaction

</details>

