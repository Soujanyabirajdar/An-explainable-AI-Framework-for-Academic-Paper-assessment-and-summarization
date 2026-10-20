"""
auth.py
-------
Lightweight username/password authentication for the Streamlit app, plus a
security-question-based password reset (this is a self-hosted app with no
email server, so a classic "email me a reset link" flow isn't available --
a security question set at signup lets a user reset their own password).

Passwords AND security-question answers are never stored in plain text:
each is hashed with PBKDF2-HMAC-SHA256 (100,000 iterations) using its own
unique random salt.
"""

import hashlib
import secrets

import database as db

SECURITY_QUESTIONS = [
    "What was the name of your first school?",
    "What is your favorite book?",
    "What city were you born in?",
    "What was the name of your first pet?",
    "What is your mother's maiden name?",
]


def _hash_value(value: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", value.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()


def _normalize_answer(answer: str) -> str:
    return answer.strip().lower()


def create_user(username: str, password: str, full_name: str = "", role: str = "user",
                 security_question: str = None, security_answer: str = None) -> tuple:
    """Returns (success: bool, message: str)."""
    username = username.strip().lower()
    if not username or not password:
        return False, "Username and password are required."
    if len(password) < 4:
        return False, "Password must be at least 4 characters."
    if not security_question or not security_answer or not security_answer.strip():
        return False, "Please choose a security question and provide an answer (used for password reset)."
    if db.get_user_by_username(username):
        return False, "That username is already taken."

    salt = secrets.token_hex(16)
    password_hash = _hash_value(password, salt)

    answer_salt = secrets.token_hex(16)
    answer_hash = _hash_value(_normalize_answer(security_answer), answer_salt)

    db.insert_user(username, password_hash, salt, full_name.strip(), role,
                    security_question, answer_hash, answer_salt)
    return True, "Account created."


def verify_login(username: str, password: str):
    """Returns the user row on success, or None on failure."""
    username = username.strip().lower()
    user = db.get_user_by_username(username)
    if not user:
        return None
    expected_hash = _hash_value(password, user["salt"])
    if secrets.compare_digest(expected_hash, user["password_hash"]):
        return user
    return None


def get_security_question(username: str):
    """Returns the user's security question, or None if the user doesn't
    exist or never set one (e.g. an account created before this feature)."""
    user = db.get_user_by_username(username.strip().lower())
    if not user or not user["security_question"]:
        return None
    return user["security_question"]


def verify_security_answer(username: str, answer: str) -> bool:
    username = username.strip().lower()
    user = db.get_user_by_username(username)
    if not user or not user["security_answer_hash"]:
        return False
    expected_hash = _hash_value(_normalize_answer(answer), user["security_answer_salt"])
    return secrets.compare_digest(expected_hash, user["security_answer_hash"])


def reset_password(username: str, new_password: str) -> tuple:
    """Returns (success: bool, message: str). Call only after
    verify_security_answer() has already confirmed the user's identity."""
    username = username.strip().lower()
    if len(new_password) < 4:
        return False, "Password must be at least 4 characters."
    if not db.get_user_by_username(username):
        return False, "User not found."
    new_salt = secrets.token_hex(16)
    new_hash = _hash_value(new_password, new_salt)
    db.update_user_password(username, new_hash, new_salt)
    return True, "Password reset successfully. You can now log in with your new password."
