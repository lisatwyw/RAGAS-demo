"""Supabase-backed authentication, authorization, usage gate and audit log (same design as v2).

Design rules
- Every function takes a PER-SESSION Supabase client that holds that user's JWT. Row level security (RLS) in
  Postgres then answers "which rows may THIS user see?". Never share such a client between sessions.
- Only the anon/publishable key is used. No service-role key lives in this app.
- Fail closed: an expired session, a failed care_team lookup, a failed usage check, or a failed audit write
  for an allowed request all result in the request NOT running.

Changes vs the earlier v2 file: keeps the explicit access/refresh tokens and refresh-on-expiry logic, re-applies the
user's token before every table call, and shows provider error details only when AUTH_DEBUG=true.
"""
import hashlib
import os
from dataclasses import dataclass

from config import GLOBAL_PER_DAY, PER_USER_PER_HOUR, get_supabase_client, has_supabase


class AuthError(Exception):
    """Sign-in problem; the message is safe to show to the user."""


class AuditError(Exception):
    """The audit trail could not be written, so an otherwise allowed request must not run."""


@dataclass
class AuthedUser:
    client: object        # per-session supabase client carrying this user's JWT
    user_id: str
    email: str
    key: str              # pseudonymous id: safe for logs, tags and traces (the email is not)
    access_token: str
    refresh_token: str


@dataclass
class GateResult:
    allowed: list | None = None    # patients the user may open (None = request refused)
    message: str | None = None     # user-facing reason when refused
    expired: bool = False          # True -> session is gone, show the login page


def user_key(user_id: str) -> str:
    return hashlib.sha256(str(user_id).encode()).hexdigest()[:12]


def _as_user(u: AuthedUser) -> None:
    """Make table/RPC calls run AS this user (so RLS applies), using the latest token."""
    u.client.postgrest.auth(u.access_token)


# ---- authentication -----------------------------------------------------------------------------------
def sign_in(email: str, password: str) -> AuthedUser:
    if not has_supabase():
        raise AuthError("Authentication is not configured on this server.")
    client = get_supabase_client()
    try:
        res = client.auth.sign_in_with_password({"email": (email or "").strip(), "password": password or ""})
        session, user = res.session, res.user
    except Exception as e:
        print(f"sign-in failed: {type(e).__name__}")  # type only: never log credentials or provider details
        if os.getenv("AUTH_DEBUG", "false").lower() == "true":  # for troubleshooting a private deployment only
            raise AuthError(f"Supabase error: {type(e).__name__} - {e}") from None
        raise AuthError("Invalid email or password.") from None
    if session is None or user is None:
        raise AuthError("Invalid email or password.")
    client.postgrest.auth(session.access_token)
    return AuthedUser(client=client, user_id=str(user.id), email=user.email or email, key=user_key(user.id),
                      access_token=session.access_token, refresh_token=session.refresh_token)


def session_valid(u: AuthedUser) -> bool:
    """Re-validate the JWT with Supabase; if it expired, refresh it with the stored refresh token."""
    try:
        res = u.client.auth.get_user(u.access_token)
        if res and getattr(res, "user", None):
            _as_user(u)
            return True
    except Exception as e:
        print(f"get_user failed ({type(e).__name__}), attempting refresh")
    try:
        refreshed = u.client.auth.refresh_session(u.refresh_token)
        if refreshed and refreshed.session:
            u.access_token = refreshed.session.access_token
            u.refresh_token = refreshed.session.refresh_token
            _as_user(u)
            return True
    except Exception as e:
        print(f"session refresh failed: {type(e).__name__}")
    return False


def sign_out(u: AuthedUser | None) -> None:
    if u is None:
        return
    try:
        u.client.auth.sign_out()
    except Exception as e:
        print(f"sign-out failed: {type(e).__name__}")


# ---- authorization (care team) ---------------------------------------------------------------------------
def allowed_patients(u: AuthedUser) -> set[str]:
    """Patients assigned to this user. RLS already restricts care_team to the caller's own rows; the explicit
    .eq() is a second layer in case a policy is ever misconfigured."""
    _as_user(u)
    rows = u.client.table("care_team").select("patient_id").eq("user_id", u.user_id).execute().data or []
    return {r["patient_id"] for r in rows}


# ---- usage gate (atomic, shared across workers) -----------------------------------------------------------
_USAGE_MESSAGES = {
    "user_limit": f"Rate limit reached: maximum {PER_USER_PER_HOUR} questions per hour per user.",
    "global_limit": "Daily demo limit reached. Please try again tomorrow.",
}


def check_usage(u: AuthedUser) -> str | None:
    """Returns None if allowed (and records the use), else a user-facing message. Fails closed."""
    try:
        _as_user(u)
        res = u.client.rpc("check_and_record_usage",
                           {"per_user_hour": PER_USER_PER_HOUR, "global_day": GLOBAL_PER_DAY}).execute()
        status = res.data
    except Exception as e:
        print(f"usage check failed: {type(e).__name__}")
        return "The usage service is unavailable. Please try again shortly."
    if status == "ok":
        return None
    return _USAGE_MESSAGES.get(status, "Request not allowed right now.")


# ---- audit log ----------------------------------------------------------------------------------------------
def audit(u: AuthedUser, patient_id: str, decision: str, run_id: str | None = None,
          action: str = "query", required: bool = False) -> None:
    """Write one audit row (never the question text or any PHI). If `required` and the write fails, raise."""
    try:
        _as_user(u)
        u.client.table("audit_log").insert({
            "user_id": u.user_id, "patient_id": patient_id, "action": action,
            "decision": decision, "run_id": run_id}).execute()
    except Exception as e:
        print(f"audit write failed: {type(e).__name__}")
        if required:
            raise AuditError("audit logging unavailable") from None


# ---- the one call the UI makes before running the agent -------------------------------------------------
def gate(u: AuthedUser, patient_id: str) -> GateResult:
    """Validate session -> check care-team assignment -> usage limits -> audit ALLOW. May raise AuditError."""
    if not session_valid(u):
        return GateResult(message="Your session has expired. Please sign in again.", expired=True)
    try:
        assigned = allowed_patients(u)
    except Exception as e:
        print(f"care_team lookup failed: {type(e).__name__}")
        return GateResult(message="Could not verify your access right now. Please try again.")
    if patient_id not in assigned:
        audit(u, patient_id, "DENY")
        return GateResult(message="You are not authorized to view this patient.")
    limit_msg = check_usage(u)
    if limit_msg:
        audit(u, patient_id, "RATE_LIMITED")
        return GateResult(message=limit_msg)
    audit(u, patient_id, "ALLOW", required=True)
    return GateResult(allowed=sorted(assigned))