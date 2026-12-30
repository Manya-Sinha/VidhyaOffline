"""Offline student learning progress & weak-topic analytics from SQLite history."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter
from sqlmodel import select

from ..db import FlashcardReview, IndexedDocument, QuizAttempt, SavedMaterial, get_session
from ..srs import compute_srs_stats

router = APIRouter()


def _topic_label_for_question(attempt: QuizAttempt, question: dict[str, Any]) -> tuple[str, str]:
    """Derive a clean topic key and display label from attempt topic or citation."""
    raw_topic = (attempt.topic or "").strip()
    if raw_topic:
        key = re.sub(r"\s+", " ", raw_topic).strip().lower()
        return f"{attempt.filename}::{key}", raw_topic

    src_ref = str(question.get("source_reference") or "").strip()
    if src_ref:
        label = src_ref
    else:
        label = Path_stem(attempt.filename)
    key = re.sub(r"\s+", " ", label).strip().lower()
    return f"{attempt.filename}::{key}", label


def Path_stem(filename: str) -> str:
    name = (filename or "General Quiz").strip()
    return re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE) or "General Quiz"


@router.get("/api/progress")
async def get_learning_progress():
    now = datetime.now(timezone.utc)
    with get_session() as session:
        attempts = session.exec(
            select(QuizAttempt).order_by(QuizAttempt.created_at.asc(), QuizAttempt.id.asc())
        ).all()
        flashcards = session.exec(select(FlashcardReview)).all()
        docs = session.exec(select(IndexedDocument)).all()
        materials = session.exec(select(SavedMaterial)).all()

    srs_stats = compute_srs_stats(flashcards, now=now)

    total_correct = 0
    total_questions = 0
    attempt_scores: list[dict[str, Any]] = []
    topic_buckets: dict[str, dict[str, Any]] = {}
    book_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "filename": "",
            "attempts": 0,
            "correct": 0,
            "totalQuestions": 0,
            "flashcardsTotal": 0,
            "flashcardsMastered": 0,
            "flashcardsDue": 0,
        }
    )

    for doc in docs:
        b = book_stats[doc.filename]
        b["filename"] = doc.filename

    for card in flashcards:
        bname = card.source_book or "General"
        b = book_stats[bname]
        b["filename"] = bname
        b["flashcardsTotal"] += 1
        if card.repetitions >= 3 and card.interval_days >= 6.0:
            b["flashcardsMastered"] += 1
        if not card.due_at or card.due_at <= now.isoformat():
            b["flashcardsDue"] += 1

    for idx, attempt in enumerate(attempts, start=1):
        try:
            answers = json.loads(attempt.answers_json) if attempt.answers_json else {}
        except json.JSONDecodeError:
            answers = {}
        try:
            questions = json.loads(attempt.quiz_json) if attempt.quiz_json else []
        except json.JSONDecodeError:
            questions = []

        if not isinstance(answers, dict):
            answers = {}
        if not isinstance(questions, list):
            questions = []

        score = int(attempt.score or 0)
        total = max(1, int(attempt.total or len(questions) or 1))
        pct = round((score / total) * 100)
        total_correct += score
        total_questions += int(attempt.total or 0)

        b = book_stats[attempt.filename or "Unknown book"]
        b["filename"] = attempt.filename or "Unknown book"
        b["attempts"] += 1
        b["correct"] += score
        b["totalQuestions"] += int(attempt.total or 0)

        attempt_scores.append(
            {
                "id": attempt.id,
                "quizId": attempt.quiz_id,
                "label": (attempt.topic or Path_stem(attempt.filename))[:24],
                "filename": attempt.filename,
                "topic": attempt.topic or "",
                "score": score,
                "total": int(attempt.total or total),
                "pct": pct,
                "createdAt": attempt.created_at,
                "index": idx,
            }
        )

        if questions:
            for q_idx, q in enumerate(questions):
                if not isinstance(q, dict):
                    continue
                bucket_key, label = _topic_label_for_question(attempt, q)
                bucket = topic_buckets.setdefault(
                    bucket_key,
                    {
                        "key": bucket_key,
                        "topic": label,
                        "filename": attempt.filename,
                        "attempts": 0,
                        "correct": 0,
                        "total": 0,
                        "missedExamples": [],
                        "lastPracticedAt": attempt.created_at,
                        "_attempt_ids": set(),
                    },
                )
                if attempt.quiz_id not in bucket["_attempt_ids"]:
                    bucket["_attempt_ids"].add(attempt.quiz_id)
                    bucket["attempts"] += 1
                if attempt.created_at > bucket["lastPracticedAt"]:
                    bucket["lastPracticedAt"] = attempt.created_at

                selected = answers.get(str(q_idx))
                if selected is None:
                    selected = answers.get(q_idx)
                is_correct = selected is not None and int(selected) == int(q.get("answer", -1))
                bucket["total"] += 1
                if is_correct:
                    bucket["correct"] += 1
                else:
                    options = q.get("options") if isinstance(q.get("options"), list) else []
                    ans_idx = int(q.get("answer", 0)) if options else 0
                    correct_opt = str(options[ans_idx]) if 0 <= ans_idx < len(options) else ""
                    if len(bucket["missedExamples"]) < 3:
                        bucket["missedExamples"].append(
                            {
                                "question": str(q.get("question", "")).strip(),
                                "correctAnswer": correct_opt,
                                "sourceReference": str(q.get("source_reference") or "").strip(),
                            }
                        )
        else:
            # Older attempt without stored question details: track at topic/book level.
            label = (attempt.topic or "").strip() or Path_stem(attempt.filename)
            bucket_key = f"{attempt.filename}::{label.lower()}"
            bucket = topic_buckets.setdefault(
                bucket_key,
                {
                    "key": bucket_key,
                    "topic": label,
                    "filename": attempt.filename,
                    "attempts": 0,
                    "correct": 0,
                    "total": 0,
                    "missedExamples": [],
                    "lastPracticedAt": attempt.created_at,
                    "_attempt_ids": set(),
                },
            )
            bucket["attempts"] += 1
            bucket["correct"] += score
            bucket["total"] += int(attempt.total or 0)
            if attempt.created_at > bucket["lastPracticedAt"]:
                bucket["lastPracticedAt"] = attempt.created_at

    topics: list[dict[str, Any]] = []
    for bucket in topic_buckets.values():
        total_cnt = max(1, bucket["total"])
        correct_cnt = bucket["correct"]
        incorrect_cnt = max(0, bucket["total"] - correct_cnt)
        accuracy = round((correct_cnt / total_cnt) * 100)
        status = "weak" if accuracy < 70 or incorrect_cnt >= 2 and accuracy < 80 else ("good" if accuracy < 85 else "strong")
        topics.append(
            {
                "key": bucket["key"],
                "topic": bucket["topic"],
                "filename": bucket["filename"],
                "attempts": bucket["attempts"],
                "correct": correct_cnt,
                "incorrect": incorrect_cnt,
                "total": bucket["total"],
                "accuracy": accuracy,
                "status": status,
                "missedExamples": bucket["missedExamples"],
                "lastPracticedAt": bucket["lastPracticedAt"],
            }
        )

    weak_topics = sorted(
        [t for t in topics if t["incorrect"] > 0 and t["accuracy"] < 80],
        key=lambda t: (t["accuracy"], -t["incorrect"], -t["total"]),
    )
    strong_topics = sorted(
        [t for t in topics if t["accuracy"] >= 80],
        key=lambda t: (-t["accuracy"], -t["total"]),
    )

    book_mastery = []
    for b in book_stats.values():
        avg_pct = round((b["correct"] / b["totalQuestions"]) * 100) if b["totalQuestions"] > 0 else None
        book_mastery.append(
            {
                **b,
                "averageScorePct": avg_pct,
            }
        )
    book_mastery.sort(key=lambda b: (b["averageScorePct"] is None, b["averageScorePct"] or 0, b["filename"]))

    avg_score_pct = round((total_correct / total_questions) * 100) if total_questions > 0 else 0
    best_score_pct = max((a["pct"] for a in attempt_scores), default=0)

    return {
        "quizSummary": {
            "attemptCount": len(attempts),
            "totalQuestions": total_questions,
            "totalCorrect": total_correct,
            "averageScorePct": avg_score_pct,
            "bestScorePct": best_score_pct,
            "recentTrend": attempt_scores[-8:],
        },
        "weakTopics": weak_topics,
        "strongTopics": strong_topics,
        "allTopics": sorted(topics, key=lambda t: (t["accuracy"], -t["incorrect"])),
        "bookMastery": book_mastery,
        "flashcardStats": srs_stats,
        "savedMaterialsCount": len(materials),
    }
