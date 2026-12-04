"""
User authentication and account management module for GeneRisk AI.

Features:
- Secure JSON-file user store (data/users.json) with atomic writes.
- Password hashing with werkzeug.security (scrypt / pbkdf2), zero plain-text storage.
- Backward compatibility: automatically normalizes legacy records with default
  role ("user"), active status (True), and creation timestamp.
- Role-based authorization helpers and account state toggles for Admin management.
- Guarantees password hashes are never exposed in user listing functions.
"""

import os
import json
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Tuple, Union
from werkzeug.security import generate_password_hash, check_password_hash

USERS_FILE = Path(__file__).resolve().parent / "data" / "users.json"
LEGACY_DEFAULT_CREATED_AT = "2026-10-11T00:00:00+00:00"


def _normalize_user(user: Dict[str, Any], email_key: str) -> Dict[str, Any]:
    """Ensure user dictionary contains all expected schema fields with safe defaults."""
    clean_email = user.get("email", email_key).strip().lower()
    return {
        "email": clean_email,
        "name": user.get("name", "Researcher").strip(),
        "password_hash": user.get("password_hash", ""),
        "role": user.get("role", "user"),
        "is_active": bool(user.get("is_active", True)),
        "admin_request_status": user.get("admin_request_status", "none"),
        "created_at": user.get("created_at", LEGACY_DEFAULT_CREATED_AT),
    }


def _sanitize_user(user: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of the user dictionary with the password hash strictly removed."""
    sanitized = dict(user)
    sanitized.pop("password_hash", None)
    return sanitized


def _load_users() -> Dict[str, Any]:
    """
    Load users from JSON storage, ensuring backward-compatible field normalization.
    Returns a dict mapping clean lowercase emails to user records.
    """
    if not USERS_FILE.is_file():
        return {}
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            raw_users = json.load(f)
            if not isinstance(raw_users, dict):
                return {}
            normalized = {}
            for email_key, data in raw_users.items():
                if isinstance(data, dict):
                    normalized[email_key.strip().lower()] = _normalize_user(data, email_key)
            return normalized
    except Exception:
        return {}


def _save_users(users: Dict[str, Any]) -> None:
    """
    Safely write users to disk using an atomic replace operation
    to prevent file corruption during writes.
    """
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = USERS_FILE.with_suffix(".tmp")
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_file, USERS_FILE)
    except Exception:
        if temp_file.is_file():
            try:
                temp_file.unlink()
            except OSError:
                pass
        raise


def get_user_by_email(email: str, sanitized: bool = True) -> Optional[Dict[str, Any]]:
    """
    Fetch the latest user record directly from data/users.json by email.
    If sanitized is True (default), password_hash is strictly excluded.
    Used by authorization guards to ensure immediate revocation.
    """
    if not email:
        return None
    email_clean = email.strip().lower()
    users = _load_users()
    user = users.get(email_clean)
    if not user:
        return None
    return _sanitize_user(user) if sanitized else dict(user)


def get_all_users(sanitized: bool = True) -> List[Dict[str, Any]]:
    """
    Return all user records from data/users.json.
    When sanitized is True (default), password_hash is strictly excluded from every record.
    """
    users = _load_users()
    result = []
    for user in users.values():
        result.append(_sanitize_user(user) if sanitized else dict(user))
    # Sort alphabetically by email
    result.sort(key=lambda u: u.get("email", ""))
    return result


def count_users() -> Dict[str, int]:
    """Return summary statistics of registered users."""
    users = _load_users()
    total = len(users)
    active = sum(1 for u in users.values() if u.get("is_active", True))
    disabled = total - active
    admins = sum(1 for u in users.values() if u.get("role") == "admin")
    researchers = total - admins
    return {
        "total": total,
        "active": active,
        "disabled": disabled,
        "admins": admins,
        "researchers": researchers,
    }


def count_active_admins() -> int:
    """Return the total number of currently active administrator accounts."""
    users = _load_users()
    return sum(
        1 for u in users.values()
        if u.get("role") == "admin" and bool(u.get("is_active", True))
    )


def register_user(
    email: str,
    password: str,
    name: str,
    role: str = "user",
) -> Tuple[bool, str]:
    """
    Registers a new user with securely hashed password and normalized schema.
    Public registration strictly defaults role to 'user'.
    """
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        return False, "A valid email address is required."
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters."
    if not name or not name.strip():
        return False, "Name is required."

    target_role = "admin" if role == "admin" else "user"

    users = _load_users()
    if email_clean in users:
        return False, "An account with this email address already exists."

    hashed = generate_password_hash(password)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    users[email_clean] = {
        "email": email_clean,
        "name": name.strip(),
        "password_hash": hashed,
        "role": target_role,
        "is_active": True,
        "created_at": now_iso,
    }
    _save_users(users)
    return True, "Account created successfully."


def authenticate_user(
    email: str,
    password: str,
) -> Tuple[bool, Union[Dict[str, Any], str]]:
    """
    Authenticates user credentials against stored password hash.
    Checks account active status. Returns sanitized user dictionary on success.
    """
    email_clean = email.strip().lower()
    users = _load_users()
    user = users.get(email_clean)
    if not user:
        return False, "Invalid email or password."

    if not user.get("is_active", True):
        return False, "This account has been disabled. Please contact the administrator."

    if not check_password_hash(user["password_hash"], password):
        return False, "Invalid email or password."

    return True, _sanitize_user(user)


def toggle_user_status(email: str, is_active: bool) -> Tuple[bool, str]:
    """Enable or disable a user account by email."""
    email_clean = email.strip().lower()
    users = _load_users()
    if email_clean not in users:
        return False, f"User '{email}' not found."

    users[email_clean]["is_active"] = bool(is_active)
    _save_users(users)
    state = "enabled" if is_active else "disabled"
    return True, f"Account for {email_clean} has been {state}."


def set_user_role(email: str, role: str) -> Tuple[bool, str]:
    """Update user role to either 'admin' or 'user'."""
    email_clean = email.strip().lower()
    if role not in ("admin", "user"):
        return False, "Invalid role. Role must be 'admin' or 'user'."

    users = _load_users()
    if email_clean not in users:
        return False, f"User '{email}' not found."

    users[email_clean]["role"] = role
    _save_users(users)
    return True, f"Role for {email_clean} updated to '{role}'."


def request_admin_user(
    email: str,
    password: str,
    name: str,
) -> Tuple[bool, str]:
    """
    Register a new user with a pending admin access request.
    The account is created with role='user' and admin_request_status='pending'
    until an existing active admin approves it.
    """
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        return False, "A valid email address is required."
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters."
    if not name or not name.strip():
        return False, "Name is required."

    users = _load_users()
    if email_clean in users:
        return False, "An account with this email address already exists."

    hashed = generate_password_hash(password)
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    users[email_clean] = {
        "email": email_clean,
        "name": name.strip(),
        "password_hash": hashed,
        "role": "user",
        "is_active": True,
        "admin_request_status": "pending",
        "created_at": now_iso,
    }
    _save_users(users)
    return True, "Account created with pending admin access request."


def get_pending_admin_requests() -> List[Dict[str, Any]]:
    """Return all sanitized user records with a pending admin access request."""
    users = _load_users()
    pending = [
        _sanitize_user(u)
        for u in users.values()
        if u.get("admin_request_status") == "pending"
    ]
    pending.sort(key=lambda u: u.get("created_at", ""))
    return pending


def approve_admin_request(email: str) -> Tuple[bool, str]:
    """Approve a pending admin access request, granting role='admin'."""
    email_clean = email.strip().lower()
    users = _load_users()
    if email_clean not in users:
        return False, f"User '{email}' not found."

    users[email_clean]["role"] = "admin"
    users[email_clean]["is_active"] = True
    users[email_clean]["admin_request_status"] = "approved"
    _save_users(users)
    return True, f"Admin access approved for {email_clean}."


def deny_admin_request(email: str) -> Tuple[bool, str]:
    """Deny a pending admin access request, keeping role='user'."""
    email_clean = email.strip().lower()
    users = _load_users()
    if email_clean not in users:
        return False, f"User '{email}' not found."

    users[email_clean]["role"] = "user"
    users[email_clean]["admin_request_status"] = "denied"
    _save_users(users)
    return True, f"Admin access request denied for {email_clean}."
