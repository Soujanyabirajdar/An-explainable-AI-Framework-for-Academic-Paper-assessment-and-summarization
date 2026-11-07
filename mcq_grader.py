"""
mcq_grader.py
-------------
Objective grading for multiple-choice answer sheets. Unlike research-paper
and subjective-answer grading, MCQ correctness is unambiguous, so no ML
model is used here -- this module is the "ground truth" arm of the
framework and simply compares student responses to an answer key.

Accepted input format for both the answer key and student responses
(one entry per line), flexible about separators:
    1. A
    2: C
    3,B
    4 - D
"""

import re

_LINE_PATTERN = re.compile(r"^\s*(\d+)\s*[\.\):,\-]?\s*([A-Za-z0-9]+)\s*$")


def parse_answers(raw_text: str) -> dict:
    """Parses freeform 'question -> answer' text into {question_number: answer}."""
    answers = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = _LINE_PATTERN.match(line)
        if match:
            q_num = int(match.group(1))
            ans = match.group(2).strip().upper()
            answers[q_num] = ans
    return answers


def grade_mcq(answer_key: dict, student_answers: dict) -> dict:
    """
    Compares student_answers to answer_key question-by-question.

    Returns:
        {
          "total": int, "correct": int, "incorrect": int, "unanswered": int,
          "score_percent": float,
          "details": [{"question": int, "correct_answer": str,
                        "student_answer": str or None, "is_correct": bool}, ...]
        }
    """
    details = []
    correct_count = 0
    unanswered_count = 0

    for q_num in sorted(answer_key.keys()):
        correct_ans = answer_key[q_num]
        student_ans = student_answers.get(q_num)
        if student_ans is None:
            unanswered_count += 1
            is_correct = False
        else:
            is_correct = student_ans.strip().upper() == correct_ans.strip().upper()
            if is_correct:
                correct_count += 1
        details.append({
            "question": q_num,
            "correct_answer": correct_ans,
            "student_answer": student_ans,
            "is_correct": is_correct,
        })

    total = len(answer_key)
    incorrect = total - correct_count - unanswered_count
    score_percent = (correct_count / total * 100) if total else 0.0

    return {
        "total": total,
        "correct": correct_count,
        "incorrect": incorrect,
        "unanswered": unanswered_count,
        "score_percent": round(score_percent, 2),
        "details": details,
    }


def generate_mcq_feedback(result: dict) -> str:
    pct = result["score_percent"]
    parts = []
    if pct >= 90:
        parts.append("Outstanding performance!")
    elif pct >= 75:
        parts.append("Strong performance overall.")
    elif pct >= 50:
        parts.append("Moderate performance — review the missed topics below.")
    else:
        parts.append("This score indicates significant gaps in understanding.")

    parts.append(f"{result['correct']} of {result['total']} correct ({pct:.1f}%).")

    if result["unanswered"]:
        parts.append(f"{result['unanswered']} question(s) were left unanswered.")

    wrong_qs = [d["question"] for d in result["details"] if not d["is_correct"] and d["student_answer"]]
    if wrong_qs:
        wrong_list = ", ".join(str(q) for q in wrong_qs[:15])
        parts.append(f"Incorrect on question(s): {wrong_list}.")

    return " ".join(parts)
