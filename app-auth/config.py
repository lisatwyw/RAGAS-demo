
"""Provider/model configuration, auth settings and concurrency limits.
Default LLM: Google Gemini free tier (no credit card). LLM_PROVIDER=openai for paid OpenAI."""
import base64
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before langchain imports so LANGSMITH_* tracing vars are picked up

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
IS_GEMINI = PROVIDER == "gemini"
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite" if IS_GEMINI else "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001" if IS_GEMINI else "text-embedding-3-small")
DATA_DIR = Path(__file__).parent.parent / "data"

MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))   # LLM calls per question before forcing an answer
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))       # verifier-triggered rewrites

# Gemini free tier is ~15 requests/min per model (Google changes this without notice); stay under it.
# NOTE: this limiter is per process. Several worker processes would each get their own budget.
CHAT_RPM = float(os.getenv("CHAT_RPM", "12"))
_limiter = InMemoryRateLimiter(requests_per_second=CHAT_RPM / 60, max_bucket_size=1)

# ---- authentication / multi-user ------------------------------------------------------------
# Fail closed: with AUTH_REQUIRED=true (default) nobody can query a patient without a Supabase login
# and a care_team assignment. Set AUTH_REQUIRED=false ONLY for local development with synthetic data.
AUTH_REQUIRED = os.getenv("AUTH_REQUIRED", "true").lower() == "true"
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "").strip()   # anon / publishable key ONLY

PER_USER_PER_HOUR = int(os.getenv("PER_USER_PER_HOUR", "10"))    # enforced in Postgres (check_and_record_usage)
GLOBAL_PER_DAY = int(os.getenv("GLOBAL_PER_DAY", "200"))
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "3"))  # simultaneous agent runs per process
QUEUE_TIMEOUT_S = float(os.getenv("QUEUE_TIMEOUT_S", "45"))       # how long a request waits for a free slot


def google_api_key() -> str | None:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


def has_api_key() -> bool:
    return bool(google_api_key()) if IS_GEMINI else bool(os.getenv("OPENAI_API_KEY"))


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
    """Return a NEW Supabase client. It will hold one user's JWT, so it must live in that user's session only.
    Never cache it in a module global or st.cache_resource: that would leak one user's identity to others."""
    if _is_privileged_key(SUPABASE_ANON_KEY):
        raise RuntimeError("SUPABASE_ANON_KEY contains a service/secret key. Use the anon (publishable) key only.")
    from supabase import create_client

    return create_client(SUPABASE_URL, SUPABASE_ANON_KEY)


def get_llm():
    if IS_GEMINI:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0, google_api_key=google_api_key(),
                                      max_retries=5, rate_limiter=_limiter)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=CHAT_MODEL, temperature=0)


def get_embeddings():
    if IS_GEMINI:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=google_api_key())
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=EMBED_MODEL)