
"""Configuration for the LlamaIndex version (v3): Gemini only, auth settings, concurrency and pacing limits.

All LlamaIndex imports are lazy (inside functions) so this module is cheap to import and easy to test.
"""
import asyncio
import base64
import functools
import inspect
import json
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

HERE = Path(__file__).resolve().parent


def _find_data_dir() -> Path:
    """DATA_DIR env var wins; otherwise the first folder that contains patients.json."""
    env = os.getenv("DATA_DIR")
    candidates = [Path(env)] if env else []
    candidates += [HERE / "data", HERE.parent / "data", HERE.parent / "auth-app" / "data",
                   HERE.parent / "basic-RAGAS" / "data"]
    for c in candidates:
        if (c / "patients.json").exists():
            return c
    return HERE / "data"  # load_patients() will raise a clear FileNotFoundError


DATA_DIR = _find_data_dir()
INDEX_DIR = Path(os.getenv("INDEX_DIR", str(DATA_DIR / "index_llamaindex")))  # persisted vector indexes

# Same defaults as v2 so the two versions are comparable.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))   # max LLM turns in the tool loop
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))       # verifier-triggered rewrites

CHAT_RPM = float(os.getenv("CHAT_RPM", "12"))              # Gemini free tier is ~15/min; stay under it
EMBED_RPM = float(os.getenv("EMBED_RPM", "60"))            # query-embedding calls (one per notes/guideline search)
PACE_LLM = os.getenv("PACE_LLM", "true").lower() == "true"  # set false to bypass the pacing subclass if it misbehaves


class RateLimiter:
    """Spaces calls at least 60/rpm seconds apart. Thread-safe; usable from sync and async code.
    Each caller reserves the next free time slot, so concurrent callers queue fairly."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / max(rpm, 0.001)
        self._next = 0.0
        self._lock = threading.Lock()

    def _reserve(self) -> float:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
            return start - now

    def acquire(self) -> None:
        wait = self._reserve()
        if wait > 0:
            time.sleep(wait)

    async def acquire_async(self) -> None:
        wait = self._reserve()
        if wait > 0:
            await asyncio.sleep(wait)


# Process-wide: each worker process gets its own budget.
LLM_LIMITER = RateLimiter(CHAT_RPM)
EMBED_LIMITER = RateLimiter(EMBED_RPM)

# ---- authentication / multi-user (identical to v2) ------------------------------------------------
AUTH_REQUIRED = os.getenv("AUTH_REQUIRED", "true").lower() == "true"   # fail closed
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()          # anon / publishable key ONLY
PER_USER_PER_HOUR = int(os.getenv("PER_USER_PER_HOUR", "10"))
GLOBAL_PER_DAY = int(os.getenv("GLOBAL_PER_DAY", "200"))
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "3"))
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "45"))


def google_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def has_api_key() -> bool:
    return bool(google_api_key())


def has_supabase() -> bool:
    return bool(SUPABASE_URL and SUPABASE_ANON_KEY)


def _is_privileged_key(key: str) -> bool:
    """True if the key looks like a service-role / secret key (which bypasses row level security)."""
    if key.startswith("sb_secret_"):
        return True
    parts = key.split(".")
    if len(parts) == 3:  # legacy JWT-style key: check its role claim
        try:
            payload = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
            return payload.get("role") == "service_role"
        except Exception:
            return False
    return False


def get_supabase_client():
    """Return a NEW client holding one user's JWT. Never cache it globally (it would leak identities)."""
    if _is_privileged_key(SUPABASE_ANON_KEY):
        raise RuntimeError("SUPABASE_ANON_KEY contains a service/secret key. Use the anon (publishable) key only.")
    from supabase import create_client

    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


# ---- models ----------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _paced_llm_class(base):
    """Subclass that waits for LLM_LIMITER before every tool-calling request, because the agent makes several
    LLM calls per question and LlamaIndex has no built-in per-call limiter that I know of."""

    class PacedGoogleGenAI(base):
        async def astream_chat_with_tools(self, *args, **kwargs):
            await LLM_LIMITER.acquire_async()
            result = super().astream_chat_with_tools(*args, **kwargs)
            return await result if inspect.isawaitable(result) else result

        async def achat_with_tools(self, *args, **kwargs):
            await LLM_LIMITER.acquire_async()
            return await super().achat_with_tools(*args, **kwargs)

    return PacedGoogleGenAI


def get_llm():
    """A NEW LLM object per agent run. Async clients can be bound to the event loop that first used them, and each
    request runs in its own loop (asyncio.run), so sharing one LLM object across requests is risky."""
    from llama_index.llms.google_genai import GoogleGenAI

    cls = _paced_llm_class(GoogleGenAI) if PACE_LLM else GoogleGenAI
    return cls(model=CHAT_MODEL, temperature=0, api_key=google_api_key())


def get_embed_model():
    from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

    return GoogleGenAIEmbedding(model_name=EMBED_MODEL, api_key=google_api_key(), embed_batch_size=100)