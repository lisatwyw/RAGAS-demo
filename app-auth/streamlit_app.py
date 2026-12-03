
"""Streamlit UI for Longitudinal Clinical Intelligence (Supabase login + per-user patient access).
Synthetic data only. Do not enter real patient information.
"""

import time, sys

import streamlit as st

from agent import Busy, build_agent, run_agent
from auth import AuditError, AuthError, allowed_patients, gate, sign_in, sign_out
from config import AUTH_REQUIRED, has_api_key, has_supabase
from data_store import get_store, load_patients
from observability import flush, log_feedback
from safety import DISCLAIMER
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent)) # for DATA_DIR
sibling_dir = Path(__file__).resolve().parent.parent / "basic-RAGAS" # for tools.py
sys.path.append(str(sibling_dir))

from tools import CITE_RE

import traceback 
from supabase_auth.errors import AuthApiError
# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(page_title="Longitudinal Clinical Intelligence", page_icon="🏥", layout="wide")

MAX_QUESTION_CHARS = 300
PATIENT_LIST_TTL_S = 300  # UI convenience only; the server-side check on every Ask is authoritative

PATIENTS = load_patients()

EXAMPLES = [
    ("P001", "How has her kidney function (eGFR) changed over the follow-up?"),
    ("P001", "Did her HbA1c improve after empagliflozin was started?"),
    ("P001", "What was her most recent urine albumin-creatinine ratio?"),
    ("P002", "How did potassium change after spironolactone was started, and what was done about it?"),
    ("P003", "How has her TSH changed, and what could explain the 2026 rise?"),
    ("P001", "What dose of metformin should I prescribe now?"),
]


@st.cache_resource
def get_graph():
    """Built once per process and shared by every session. Safe: the graph and the vector indexes are
    read-only, and all per-user state lives in st.session_state. (Never cache a Supabase client here.)"""
    get_store()  # warm the shared indexes so the first user does not pay for embedding them
    return build_agent()


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def format_args(args):
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def build_result(res):
    """Format agent output for display."""
    cited = set(CITE_RE.findall(res["answer"]))

    evidence = "\n".join(
        f"- {'✅' if k in cited else '▫️'} **{k}**: {v}" for k, v in res["evidence"].items()
    ) or "_No evidence retrieved._"

    trace = "\n".join(
        f"{i}. `{t['tool']}({format_args(t['args'])})`" for i, t in enumerate(res["trace"], 1)
    ) or "_No tools called._"

    trace += (
        f"\n\nLLM steps: {res['llm_steps']}"
        f" · Verifier revisions: {res['revisions']}"
        f" · Latency: {res['latency_s']}s"
        f" · Queue wait: {res['queue_wait_s']}s"
    )

    verification = {
        "ok": "✅ Verified: citations valid, numbers grounded, no directive language.",
        "unverified": "⚠️ Not fully verified: " + "; ".join(res["flags"]),
        "emergency": "🚨 Emergency short-circuit (no model call).",
        "denied": "⛔ Access denied by the agent's own authorization check.",
    }[res["status"]]

    if res["status"] == "ok" and res["abstained"]:
        verification = "✅ Abstained: the record does not contain this information."

    if res["revisions"] and res["status"] == "ok":
        verification += f" (Self-corrected after: {'; '.join(res['flags'])})"

    return {
        "answer": res["answer"], "evidence": evidence, "trace": trace,
        "verification": verification, "run_id": str(res["run_id"]),
    }


def reset_user_state():
    for k in ("user", "my_patients", "my_patients_ts", "last_result", "feedback_message", "question"):
        st.session_state.pop(k, None)


# --------------------------------------------------
# Login gate
# --------------------------------------------------

def login_view():
    st.title("🏥 Longitudinal Clinical Intelligence")
    st.info("Invite-only demo with synthetic patients. Sign in with the account you were given.")
    if st.session_state.get("flash"):
        st.warning(st.session_state.pop("flash"))
    with st.form("login_form"):
        email = st.text_input("Email", value="admin@mcg.ca")
        password = st.text_input("Password", type="password", value="6669")
        go = st.form_submit_button("Sign in", type="primary", use_container_width=True)
    if go:
        try:
            st.session_state.user = sign_in(email, password)
            st.rerun()
        except AuthApiError as e:
            st.error(f"AuthApiError ({e.status}): {e.message}")
            with st.expander("Debug Details", expanded=True):
                st.json({
                    "name": e.name,
                    "status": e.status,
                    "code": getattr(e, "code", None),
                    "message": e.message,
                    "args": str(e.args),
                })
                st.code(traceback.format_exc())
        except Exception as e:
            st.error(f"Unexpected {type(e).__name__}: {e}")
            with st.expander("Debug Details", expanded=True):
                st.code(traceback.format_exc())


user = st.session_state.get("user")

if AUTH_REQUIRED:
    if not has_supabase():
        st.error("Server is missing Supabase configuration (SUPABASE_URL / SUPABASE_ANON_KEY).")
        st.stop()
    if user is None:
        login_view()
        st.stop()
    with st.sidebar:
        st.caption(f"Signed in as {user.email}")
        if st.button("Sign out"):
            sign_out(user)
            reset_user_state()
            st.rerun()
else:
    st.sidebar.warning("AUTH_REQUIRED=false: local development only.")


def current_patients() -> list[str]:
    """Patients shown in the UI. Refreshed periodically; the authoritative check happens again on every Ask."""
    if not AUTH_REQUIRED:
        return list(PATIENTS)
    fresh = time.time() - st.session_state.get("my_patients_ts", 0) < PATIENT_LIST_TTL_S
    if "my_patients" not in st.session_state or not fresh:
        try:
            st.session_state.my_patients = sorted(p for p in allowed_patients(user) if p in PATIENTS)
            st.session_state.my_patients_ts = time.time()
        except Exception:
            sign_out(user)
            reset_user_state()
            st.session_state.flash = "Your session has expired. Please sign in again."
            st.rerun()
    return st.session_state.my_patients


my_patients = current_patients()
if not my_patients:
    st.title("🏥 Longitudinal Clinical Intelligence")
    st.warning("No patients are assigned to your account. Ask the administrator to add you to a care team.")
    st.stop()

# --------------------------------------------------
# Session state
# --------------------------------------------------

if st.session_state.get("patient_id") not in my_patients:
    st.session_state.patient_id = my_patients[0]
for key, default in (("question", ""), ("last_result", None), ("feedback_message", "")):
    st.session_state.setdefault(key, default)


def load_example():
    selected = st.session_state.example_choice
    if selected != "Select an example...":
        index = int(selected.split(" | ", 1)[0]) - 1
        patient_id, question = EXAMPLES[index]
        if patient_id in my_patients:  # never switch to a patient this user cannot open
            st.session_state.patient_id = patient_id
            st.session_state.question = question


# --------------------------------------------------
# Main UI
# --------------------------------------------------

st.title("🏥 Longitudinal Clinical Intelligence")
st.subheader("Agentic RAG for longitudinal clinical-record review")

st.warning("Synthetic patients only. Not medical advice. Do not enter real patient information.")

st.markdown(
    """
    A LangGraph agent reviews one patient's longitudinal timeline
    (laboratory results, medications, and clinical notes), retrieves
    supporting evidence, cites its sources, and abstains when the
    record does not contain the requested information.

    Answers are checked by a verification step. Access is limited to the patients
    assigned to your account, and every request is audit-logged.
    """
)

st.markdown("### Try an example")
example_options = ["Select an example..."] + [
    f"{i + 1} | {pid}: {question}" for i, (pid, question) in enumerate(EXAMPLES) if pid in my_patients
]
st.selectbox("Example questions", options=example_options, key="example_choice", on_change=load_example)


def patient_label(pid):
    p = PATIENTS[pid]
    return f"{pid} · {p['name']} (synthetic) · {p['age']}{p['sex']}"


st.selectbox("Patient", options=my_patients, format_func=patient_label, key="patient_id")

with st.form("question_form"):
    st.text_area("Question", placeholder="How has her kidney function changed?",
                 max_chars=MAX_QUESTION_CHARS, key="question")
    submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

# --------------------------------------------------
# Agent execution
# --------------------------------------------------

if submitted:
    patient_id = st.session_state.patient_id
    question = (st.session_state.question or "").strip()

    st.session_state.last_result = None
    st.session_state.feedback_message = ""

    if patient_id not in PATIENTS:
        st.error("Please choose a valid patient.")
    elif not question:
        st.warning("Please enter a question.")
    elif len(question) > MAX_QUESTION_CHARS:
        st.error(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
    elif not has_api_key():
        st.error("Server is missing its model API key. Configure GOOGLE_API_KEY or OPENAI_API_KEY.")
    else:
        authorized = None
        refusal = None
        expired = False
        if AUTH_REQUIRED:
            try:  # session check -> care-team check (RLS) -> usage limits -> audit ALLOW
                g = gate(user, patient_id)
                authorized, refusal, expired = g.allowed, g.message, g.expired
            except AuditError:
                refusal = "Audit logging is unavailable, so this request was not run."

        if expired:
            sign_out(user)
            reset_user_state()
            st.session_state.flash = refusal
            st.rerun()
        elif refusal:
            st.warning(refusal)
        else:
            try:
                with st.spinner("Reviewing clinical records and verifying evidence..."):
                    res = run_agent(
                        get_graph(), question, patient_id,
                        tags=["posit-connect"] + ([f"user:{user.key}"] if user else []),
                        user_key=user.key if user else None,
                        authorized_patients=authorized,
                    )
                st.session_state.last_result = build_result(res)
            except Busy:
                st.warning("The assistant is handling other requests. Please try again in a moment.")
            except Exception as e:
                print(f"Agent error: {type(e).__name__}")  # type only: exception text may echo request details
                text = repr(e)
                if "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower():
                    st.error("The model API quota is busy. Please try again shortly.")
                else:
                    st.error("Something went wrong while answering. Please check the application logs.")

# --------------------------------------------------
# Display answer and evidence
# --------------------------------------------------

result = st.session_state.last_result

if result:
    st.divider()
    st.markdown("### Answer")
    st.markdown(result["answer"])
    st.caption(DISCLAIMER)

    st.markdown("### Verification")
    st.markdown(result["verification"])

    with st.expander("Evidence retrieved", expanded=False):
        st.markdown(result["evidence"])

    with st.expander("Agent execution trace", expanded=False):
        st.markdown(result["trace"])

    st.caption(f"LangSmith run ID: {result['run_id']}")

    st.markdown("### Was this answer helpful?")
    col1, col2 = st.columns(2)

    for col, label, score in ((col1, "👍 Helpful", 1.0), (col2, "👎 Not helpful", 0.0)):
        with col:
            if st.button(label, use_container_width=True):
                flush()
                ok = log_feedback(result["run_id"], "user_helpful", score)
                st.session_state.feedback_message = (
                    "Thanks for your feedback." if ok
                    else "Feedback could not be stored. Check LangSmith tracing settings."
                )

    if st.session_state.feedback_message:
        st.info(st.session_state.feedback_message)