# How a request flows 

```mermaid
flowchart LR
    U[Clinician] --> L[Sign in with Supabase Auth]
    L --> G{gate}
    G -->|session expired| L
    G -->|care_team error| E1[Fail closed: refuse]
    G -->|patient not assigned| X[DENY and audit]
    G -->|over usage limit / RPC error| R[RATE_LIMITED / refuse]
    G -->|ok| AU{write ALLOW audit}
    AU -->|audit write fails| E2[AuditError: block]
    AU -->|audit ok| AG[LangGraph agent]
    AG --> GRD{guard}
    GRD -->|emergency keywords| EMG[Emergency short-circuit]
    GRD -->|ok| LOOP[agent <-> tools + verify]
```



Access control is enforced across two security layers: 

1. ```gate()``` verifies that the user is assigned to the patient's care team, with PostgreSQL row-level security providing an additional database-level safeguard. 

2. LangGraph tools node retrieves the ```patient_id``` from trusted graph state and overrides any patient ID provided by the LLM, preventing the AI from accessing another patient's records. 

The system also follows a fail-closed approach, i.e. deny access whenever these scenarios occur: 
- authorization checks fail 
- required access audit log cannot be written
- access is denied.
