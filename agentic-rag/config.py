"""Provider/model configuration. Default: Google Gemini free tier (no credit card). LLM_PROVIDER=openai for paid OpenAI."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # before langchain imports so LANGSMITH_* tracing vars are picked up

from langchain_core.rate_limiters import InMemoryRateLimiter  # noqa: E402

PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
IS_GEMINI = PROVIDER == "gemini"
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite" if IS_GEMINI else "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001" if IS_GEMINI else "text-embedding-3-small")
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

print( "Base dir:",BASE_DIR )

MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))   # LLM calls per question before forcing an answer
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "1"))       # verifier-triggered rewrites

# Gemini free tier is ~15 requests/min per model (Google changes this without notice); stay under it.
CHAT_RPM = float(os.getenv("CHAT_RPM", "12"))
_limiter = InMemoryRateLimiter(requests_per_second=CHAT_RPM / 60, max_bucket_size=1)


def google_api_key() -> str | None:
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return key.strip().strip("\"'").strip() if key else None  # tolerate stray quotes/whitespace/newlines


def key_kind(key: str | None) -> str:
    """Classify a key by prefix (never prints it) to catch the most common mistakes."""
    if not key:
        return "missing"
    if "paste-your" in key or key.endswith("..."):
        return "placeholder (not a real key)"
    if key.startswith("AIza"):
        return "legacy AIza key"
    if key.startswith("AQ."):
        return "new AQ. key"
    if key.startswith(("hf_", "lsv2_", "sk-")):
        return "WRONG KIND of key (Hugging Face / LangSmith / OpenAI), not a Gemini key"
    return "unrecognized format"


def has_api_key() -> bool:
    return bool(google_api_key()) if IS_GEMINI else bool(os.getenv("OPENAI_API_KEY"))


def get_llm():
    if IS_GEMINI:
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Gemini 3.x models use fixed sampling defaults and warn if temperature is passed
        extra = {} if CHAT_MODEL.startswith("gemini-3") else {"temperature": 0}
        return ChatGoogleGenerativeAI(model=CHAT_MODEL, google_api_key=google_api_key(),
                                      max_retries=5, rate_limiter=_limiter, **extra)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=CHAT_MODEL, temperature=0)


def get_embeddings():
    if IS_GEMINI:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL, google_api_key=google_api_key())
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=EMBED_MODEL)