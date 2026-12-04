
"""LangSmith helpers: PHI-redacting tracer, per-run config, feedback logging.

Concurrency: one shared redacting LangSmith Client (it owns the background uploader), but a FRESH tracer per
run, because tracers keep per-run state and should not be shared between simultaneous requests.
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
    """Redaction is always on in authenticated mode; REDACT_TRACES=false only works for local dev."""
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
    """Client whose hide_inputs/hide_outputs scrub PHI and credentials before anything leaves the process."""
    global _redacting_client
    if not tracing_on() or not redaction_on():
        return None
    if _redacting_client is None:
        with _LOCK:
            if _redacting_client is None:
                from langsmith import Client

                _redacting_client = Client(hide_inputs=redact_payload, hide_outputs=redact_payload)
    return _redacting_client


def get_tracer():
    client = get_redacting_client()
    if client is None:
        return None
    from langchain_core.tracers.langchain import LangChainTracer

    return LangChainTracer(client=client)  # new instance per run


def run_config(run_id=None, tags=None, metadata=None) -> dict:
    cfg = {"run_name": "clinical_agent", "tags": list(tags or []), "metadata": dict(metadata or {})}
    if run_id:
        cfg["run_id"] = run_id
    tracer = get_tracer()
    if tracer:
        cfg["callbacks"] = [tracer]
    return cfg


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