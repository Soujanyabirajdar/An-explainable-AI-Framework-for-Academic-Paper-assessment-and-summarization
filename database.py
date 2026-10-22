"""
database.py
-----------
SQLite persistence layer for the Explainable AI Paper Assessment framework.

Schema:
    papers        -> one row per uploaded paper (raw text + metadata)
    assessments   -> one row per scoring run (features + scores + SHAP values as JSON)
    summaries     -> one row per generated summary
"""

import sqlite3
import json
import datetime
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "paper_ai.db"


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _migrate_users_table(conn):
    """Adds security-question columns to an existing `users` table if they're
    missing (e.g. the DB was created before password-reset support existed).
    Safe to call every startup -- no-ops once the columns already exist."""
    existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "security_question" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN security_question TEXT")
    if "security_answer_hash" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN security_answer_hash TEXT")
    if "security_answer_salt" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN security_answer_salt TEXT")


def init_db():
    """Create tables if they do not already exist. Safe to call on every app start."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                filename      TEXT NOT NULL,
                title         TEXT,
                upload_time   TEXT NOT NULL,
                raw_text      TEXT NOT NULL,
                word_count    INTEGER
            );

            CREATE TABLE IF NOT EXISTS assessments (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id            INTEGER NOT NULL,
                created_time        TEXT NOT NULL,
                overall_score       REAL NOT NULL,
                clarity_score       REAL,
                structure_score     REAL,
                novelty_score       REAL,
                rigor_score         REAL,
                features_json       TEXT NOT NULL,
                shap_values_json    TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS summaries (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id        INTEGER NOT NULL,
                created_time    TEXT NOT NULL,
                summary_text    TEXT NOT NULL,
                method          TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS subjective_submissions (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name        TEXT,
                question            TEXT NOT NULL,
                model_answer        TEXT,
                student_answer      TEXT NOT NULL,
                overall_score       REAL NOT NULL,
                features_json       TEXT NOT NULL,
                shap_values_json    TEXT NOT NULL,
                keywords_json       TEXT,
                missing_keywords_json TEXT,
                feedback_text       TEXT,
                created_time        TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcq_submissions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name    TEXT,
                exam_title      TEXT,
                total           INTEGER NOT NULL,
                correct         INTEGER NOT NULL,
                incorrect       INTEGER NOT NULL,
                unanswered      INTEGER NOT NULL,
                score_percent   REAL NOT NULL,
                details_json    TEXT NOT NULL,
                feedback_text   TEXT,
                created_time    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                username        TEXT NOT NULL UNIQUE,
                password_hash   TEXT NOT NULL,
                salt            TEXT NOT NULL,
                full_name       TEXT,
                role            TEXT DEFAULT 'user',
                created_time    TEXT NOT NULL
            );
            """
        )
        _migrate_users_table(conn)


def insert_paper(filename: str, title: str, raw_text: str, word_count: int) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO papers (filename, title, upload_time, raw_text, word_count) "
            "VALUES (?, ?, ?, ?, ?)",
            (filename, title, datetime.datetime.now().isoformat(), raw_text, word_count),
        )
        return cur.lastrowid


def insert_assessment(paper_id: int, overall_score: float, sub_scores: dict,
                       features: dict, shap_values: dict) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO assessments
               (paper_id, created_time, overall_score, clarity_score, structure_score,
                novelty_score, rigor_score, features_json, shap_values_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                paper_id,
                datetime.datetime.now().isoformat(),
                overall_score,
                sub_scores.get("clarity"),
                sub_scores.get("structure"),
                sub_scores.get("novelty"),
                sub_scores.get("rigor"),
                json.dumps(features),
                json.dumps(shap_values),
            ),
        )
        return cur.lastrowid


def insert_summary(paper_id: int, summary_text: str, method: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO summaries (paper_id, created_time, summary_text, method) "
            "VALUES (?, ?, ?, ?)",
            (paper_id, datetime.datetime.now().isoformat(), summary_text, method),
        )
        return cur.lastrowid


def get_all_papers():
    with get_connection() as conn:
        return conn.execute(
            "SELECT id, filename, title, upload_time, word_count FROM papers ORDER BY id DESC"
        ).fetchall()


def get_paper(paper_id: int):
    with get_connection() as conn:
        return conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()


def get_assessments_for_paper(paper_id: int):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM assessments WHERE paper_id = ? ORDER BY id DESC", (paper_id,)
        ).fetchall()


def get_summaries_for_paper(paper_id: int):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM summaries WHERE paper_id = ? ORDER BY id DESC", (paper_id,)
        ).fetchall()


def get_leaderboard(limit: int = 50):
    """Latest assessment per paper, ranked by overall score."""
    with get_connection() as conn:
        return conn.execute(
            """
            SELECT p.id, p.filename, p.title, a.overall_score, a.clarity_score,
                   a.structure_score, a.novelty_score, a.rigor_score, a.created_time
            FROM papers p
            JOIN assessments a ON a.paper_id = p.id
            WHERE a.id = (SELECT MAX(id) FROM assessments WHERE paper_id = p.id)
            ORDER BY a.overall_score DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def delete_paper(paper_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))


# --------------------------------------------------------------------------
# Subjective answer grading
# --------------------------------------------------------------------------

def insert_subjective_submission(student_name: str, question: str, model_answer: str,
                                  student_answer: str, overall_score: float, features: dict,
                                  shap_values: dict, keywords: list, missing_keywords: list,
                                  feedback: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO subjective_submissions
               (student_name, question, model_answer, student_answer, overall_score,
                features_json, shap_values_json, keywords_json, missing_keywords_json,
                feedback_text, created_time)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                student_name, question, model_answer, student_answer, overall_score,
                json.dumps(features), json.dumps(shap_values), json.dumps(keywords),
                json.dumps(missing_keywords), feedback, datetime.datetime.now().isoformat(),
            ),
        )
        return cur.lastrowid


def get_all_subjective_submissions():
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM subjective_submissions ORDER BY id DESC"
        ).fetchall()


def get_subjective_submission(submission_id: int):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM subjective_submissions WHERE id = ?", (submission_id,)
        ).fetchone()


def delete_subjective_submission(submission_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM subjective_submissions WHERE id = ?", (submission_id,))


# --------------------------------------------------------------------------
# MCQ grading
# --------------------------------------------------------------------------

def insert_mcq_submission(student_name: str, exam_title: str, result: dict, feedback: str) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO mcq_submissions
               (student_name, exam_title, total, correct, incorrect, unanswered,
                score_percent, details_json, feedback_text, created_time)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                student_name, exam_title, result["total"], result["correct"],
                result["incorrect"], result["unanswered"], result["score_percent"],
                json.dumps(result["details"]), feedback, datetime.datetime.now().isoformat(),
            ),
        )
        return cur.lastrowid


def get_all_mcq_submissions():
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM mcq_submissions ORDER BY id DESC"
        ).fetchall()


def get_mcq_submission(submission_id: int):
    with get_connection() as conn:
        return conn.execute(
            "SELECT * FROM mcq_submissions WHERE id = ?", (submission_id,)
        ).fetchone()


def delete_mcq_submission(submission_id: int):
    with get_connection() as conn:
        conn.execute("DELETE FROM mcq_submissions WHERE id = ?", (submission_id,))


# --------------------------------------------------------------------------
# Users / authentication
# --------------------------------------------------------------------------

def insert_user(username: str, password_hash: str, salt: str, full_name: str, role: str,
                 security_question: str = None, security_answer_hash: str = None,
                 security_answer_salt: str = None) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash, salt, full_name, role, created_time, "
            "security_question, security_answer_hash, security_answer_salt) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (username, password_hash, salt, full_name, role, datetime.datetime.now().isoformat(),
             security_question, security_answer_hash, security_answer_salt),
        )
        return cur.lastrowid


def get_user_by_username(username: str):
    with get_connection() as conn:
        return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def update_user_password(username: str, new_password_hash: str, new_salt: str):
    with get_connection() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, salt = ? WHERE username = ?",
            (new_password_hash, new_salt, username),
        )


def get_user_count() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
