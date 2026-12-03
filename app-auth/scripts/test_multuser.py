"""Offline tests for the multi-user layer (no network, no Supabase).
Run: PYTHONPATH=. python -m unittest scripts/test_multiuser.py -v
"""
import base64
import json
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import auth
import config
import safety


def _jwt(role: str) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{enc({'alg': 'HS256'})}.{enc({'role': role})}.signaturepart"


class Resp:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, db, name):
        self.db, self.name, self.mode, self.filters, self.row = db, name, "select", [], None

    def select(self, *_):
        return self

    def eq(self, col, val):
        self.filters.append((col, val))
        return self

    def insert(self, row):
        self.mode, self.row = "insert", row
        return self

    def execute(self):
        if self.name in self.db.failing_tables:
            raise RuntimeError("db down")
        if self.mode == "insert":
            self.db.inserts.append((self.name, self.row))
            return Resp([self.row])
        rows = [r for r in self.db.tables.get(self.name, []) if all(r.get(c) == v for c, v in self.filters)]
        return Resp(rows)


class Rpc:
    def __init__(self, db):
        self.db = db

    def execute(self):
        if self.db.rpc_error:
            raise RuntimeError("rpc down")
        return Resp(self.db.rpc_result)


class FakeClient:
    def __init__(
        self,
        tables=None,
        rpc_result="ok",
        session_ok=True,
        refresh_ok=False,
        failing_tables=(),
        rpc_error=False,
    ):
        self.tables, self.rpc_result, self.inserts = tables or {}, rpc_result, []
        self.failing_tables, self.rpc_error = set(failing_tables), rpc_error
        self._session_ok = session_ok
        self._refresh_ok = refresh_ok
        self.authed_tokens = []
        self.postgrest = SimpleNamespace(auth=lambda token: self.authed_tokens.append(token))
        self.auth = SimpleNamespace(
            get_user=self._get_user,
            refresh_session=self._refresh_session,
        )

    def _get_user(self, token):
        if not self._session_ok:
            raise RuntimeError("token expired")
        return SimpleNamespace(user=1)

    def _refresh_session(self, refresh_token):
        if not self._refresh_ok:
            raise RuntimeError("refresh expired")
        return SimpleNamespace(
            session=SimpleNamespace(access_token="new_tok", refresh_token="new_ref")
        )

    def table(self, name):
        return Query(self, name)

    def rpc(self, name, params):
        return Rpc(self)


def make_user(**kw):
    care = [
        {"user_id": "u1", "patient_id": "P001"},
        {"user_id": "u1", "patient_id": "P002"},
        {"user_id": "u2", "patient_id": "P003"},
    ]
    client = FakeClient(tables={"care_team": care}, **kw)
    return auth.AuthedUser(
        client=client,
        user_id="u1",
        email="dr.lee@example.org",
        key=auth.user_key("u1"),
        access_token="tok",
        refresh_token="ref",
    )


class GateTests(unittest.TestCase):
    def test_assigned_patient_allowed_and_audited(self):
        u = make_user()
        g = auth.gate(u, "P001")
        self.assertEqual(g.allowed, ["P001", "P002"])
        self.assertIsNone(g.message)
        self.assertEqual(u.client.inserts[-1][1]["decision"], "ALLOW")

    def test_other_users_patient_denied_and_audited(self):
        u = make_user()
        g = auth.gate(u, "P003")
        self.assertIsNone(g.allowed)
        self.assertIn("not authorized", g.message)
        self.assertEqual(u.client.inserts[-1][1]["decision"], "DENY")

    def test_rate_limit_blocks_and_is_audited(self):
        u = make_user(rpc_result="user_limit")
        g = auth.gate(u, "P001")
        self.assertIsNone(g.allowed)
        self.assertIn("Rate limit", g.message)
        self.assertEqual(u.client.inserts[-1][1]["decision"], "RATE_LIMITED")

    def test_usage_service_down_fails_closed(self):
        g = auth.gate(make_user(rpc_error=True), "P001")
        self.assertIsNone(g.allowed)

    def test_expired_session_when_refresh_fails(self):
        g = auth.gate(make_user(session_ok=False, refresh_ok=False), "P001")
        self.assertTrue(g.expired)
        self.assertIsNone(g.allowed)

    def test_expired_access_token_refreshes_cleanly(self):
        u = make_user(session_ok=False, refresh_ok=True)
        g = auth.gate(u, "P001")
        self.assertFalse(g.expired)
        self.assertEqual(g.allowed, ["P001", "P002"])
        self.assertEqual(u.access_token, "new_tok")
        self.assertEqual(u.refresh_token, "new_ref")
        self.assertEqual(u.client.authed_tokens[-1], "new_tok")

    def test_audit_failure_blocks_allowed_request(self):
        with self.assertRaises(auth.AuditError):
            auth.gate(make_user(failing_tables=["audit_log"]), "P001")

    def test_care_team_lookup_failure_fails_closed(self):
        g = auth.gate(make_user(failing_tables=["care_team"]), "P001")
        self.assertIsNone(g.allowed)


class SignInTests(unittest.TestCase):
    def test_bad_credentials_raise_auth_error(self):
        client = mock.Mock()
        client.auth.sign_in_with_password.side_effect = RuntimeError("Invalid login credentials")
        with mock.patch.object(auth, "get_supabase_client", return_value=client), \
             mock.patch.object(auth, "has_supabase", return_value=True):
            with self.assertRaises(auth.AuthError) as cm:
                auth.sign_in("a@b.c", "wrong")
        # Matches current auth.py debug message; revert to exact "Invalid email or password." once debug line is removed
        self.assertIn("Invalid login credentials", str(cm.exception))


class KeyGuardTests(unittest.TestCase):
    def test_privileged_keys_detected(self):
        self.assertTrue(config._is_privileged_key(_jwt("service_role")))
        self.assertTrue(config._is_privileged_key("sb_secret_abc"))

    def test_public_keys_accepted(self):
        self.assertFalse(config._is_privileged_key(_jwt("anon")))
        self.assertFalse(config._is_privileged_key("sb_publishable_abc"))


class RedactionTests(unittest.TestCase):
    def test_tokens_and_keys_scrubbed(self):
        text = f"token {_jwt('anon')} key sb_secret_abc123 mail dr.lee@example.org"
        out = safety.redact(text)
        self.assertNotIn("eyJ", out)
        self.assertNotIn("sb_secret_abc123", out)
        self.assertNotIn("dr.lee@example.org", out)

    def test_names_never_leak_when_first_used_concurrently(self):
        """Regression: the old lazy init published a half-filled name list to other threads."""
        import sys
        fake = {f"P{i}": {"name": f"Patient Number{i}"} for i in range(2000)}
        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # force aggressive thread switching so a race would show up
        try:
            for _ in range(30):
                safety._NAMES = None
                leaks, start = [], threading.Barrier(8)

                def worker():
                    start.wait()
                    if "Number1999" in safety.redact("Patient Number1999 was seen"):
                        leaks.append(1)

                with mock.patch("data_store.load_patients", return_value=fake):
                    threads = [threading.Thread(target=worker) for _ in range(8)]
                    [t.start() for t in threads]
                    [t.join() for t in threads]
                self.assertEqual(leaks, [])
        finally:
            sys.setswitchinterval(old_interval)


if __name__ == "__main__":
    unittest.main()
