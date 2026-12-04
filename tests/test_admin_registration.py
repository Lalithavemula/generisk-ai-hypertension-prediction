"""Focused tests for the pending Admin Access registration and approval flow."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as flask_app
import auth


@pytest.fixture()
def isolated_users_file(tmp_path, monkeypatch):
    """Use an isolated temporary users.json so real user data is never touched."""
    temp_users = tmp_path / "users.json"
    monkeypatch.setattr(auth, "USERS_FILE", temp_users)

    ok, msg = auth.register_user(
        email="admin@generisk.edu",
        password="adminpassword",
        name="Existing Admin",
        role="admin",
    )
    assert ok, msg
    return temp_users


def test_request_admin_signup_creates_pending_user_without_admin_privileges(isolated_users_file):
    flask_app.app.config["TESTING"] = True
    client = flask_app.app.test_client()

    resp = client.post(
        "/signup",
        data={
            "name": "Pending Researcher",
            "email": "pending@generisk.edu",
            "password": "secret123",
            "confirm_password": "secret123",
            "request_admin": "1",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 302

    user = auth.get_user_by_email("pending@generisk.edu", sanitized=True)
    assert user is not None
    assert user["role"] == "user"
    assert user["admin_request_status"] == "pending"

    # Pending user must NOT have access to Admin Console (authenticated non-admin -> 403 Forbidden)
    admin_resp = client.get("/admin/users", follow_redirects=False)
    assert admin_resp.status_code == 403


def test_admin_approval_and_denial_with_csrf_and_existing_login(isolated_users_file):
    flask_app.app.config["TESTING"] = True
    client = flask_app.app.test_client()

    # Create two pending admin requests
    ok1, _ = auth.request_admin_user("approve_me@generisk.edu", "pass123", "Approve Me")
    ok2, _ = auth.request_admin_user("deny_me@generisk.edu", "pass123", "Deny Me")
    assert ok1 and ok2

    pending = auth.get_pending_admin_requests()
    assert {u["email"] for u in pending} == {"approve_me@generisk.edu", "deny_me@generisk.edu"}

    # Existing admin logs in
    login_resp = client.post(
        "/login",
        data={"email": "admin@generisk.edu", "password": "adminpassword"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302

    # Fetch CSRF token from session
    with client.session_transaction() as sess:
        sess["_csrf_token"] = "test-csrf-token"

    # Approve first request
    approve_resp = client.post(
        "/admin/users/approve-admin",
        data={"email": "approve_me@generisk.edu", "csrf_token": "test-csrf-token"},
        follow_redirects=False,
    )
    assert approve_resp.status_code == 302
    approved_user = auth.get_user_by_email("approve_me@generisk.edu", sanitized=True)
    assert approved_user["role"] == "admin"
    assert approved_user["admin_request_status"] == "approved"

    # Deny second request
    deny_resp = client.post(
        "/admin/users/deny-admin",
        data={"email": "deny_me@generisk.edu", "csrf_token": "test-csrf-token"},
        follow_redirects=False,
    )
    assert deny_resp.status_code == 302
    denied_user = auth.get_user_by_email("deny_me@generisk.edu", sanitized=True)
    assert denied_user["role"] == "user"
    assert denied_user["admin_request_status"] == "denied"

    # No pending requests remain
    assert auth.get_pending_admin_requests() == []
