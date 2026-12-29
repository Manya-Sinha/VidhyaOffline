"""Offline SM-2 spaced-repetition scheduler and persistence helpers."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlmodel import select

from .db import FlashcardReview, get_session, utc_now_iso

VALID_RATINGS = ("again", "hard", "good", "easy")


def make_card_key(source_book: str, front: str, back: str) -> str:
    norm = lambda s: re.sub(r"\s+", " ", str(s or "")).strip().lower()
    raw = f"{norm(source_book)}|{norm(front)}|{norm(back)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _parse_iso(ts: str | None, fallback: datetime) -> datetime:
    if not ts:
        return fallback
    try:
        parsed = datetime.fromisoformat(ts)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        return fallback


def format_interval_label(days: float) -> str:
    if days <= 0.01:
        return "10m"
    if days < 1.0:
        hours = max(1, round(days * 24))
        return f"{hours}h"
    rounded = round(days)
    if rounded < 30:
        return f"{rounded}d"
    months = max(1, round(rounded / 30))
    return f"{months}mo"


def compute_sm2_schedule(
    repetitions: int,
    interval_days: float,
    ease_factor: float,
    lapses: int,
    rating: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    if rating not in VALID_RATINGS:
        raise ValueError(f"Unsupported rating '{rating}'. Choose one of: {', '.join(VALID_RATINGS)}.")

    current_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rep = max(0, int(repetitions))
    interval = max(0.0, float(interval_days))
    ef = min(3.0, max(1.3, float(ease_factor or 2.5)))
    lapse_count = max(0, int(lapses))

    if rating == "again":
        rep = 0
        lapse_count += 1
        ef = max(1.3, round(ef - 0.2, 4))
        interval = round(10.0 / (24.0 * 60.0), 5)  # 10 minutes
    elif rating == "hard":
        if rep == 0:
            rep = 1
            interval = 0.5  # 12 hours
        else:
            rep += 1
            interval = max(1.0, min(180.0, round(interval * 1.2, 2)))
        ef = max(1.3, round(ef - 0.15, 4))
    elif rating == "good":
        if rep == 0:
            interval = 1.0
        elif rep == 1:
            interval = 3.0
        else:
            interval = min(180.0, round(max(3.0, interval) * ef, 2))
        rep += 1
    else:  # easy
        if rep == 0:
            interval = 4.0
        elif rep == 1:
            interval = 6.0
        else:
            interval = min(180.0, round(max(4.0, interval) * ef * 1.3, 2))
        rep += 1
        ef = min(3.0, round(ef + 0.15, 4))

    due_dt = current_now + timedelta(days=interval)
    return {
        "repetitions": rep,
        "interval_days": interval,
        "ease_factor": ef,
        "lapses": lapse_count,
        "due_at": due_dt.isoformat(),
        "last_reviewed_at": current_now.isoformat(),
        "last_rating": rating,
    }


def preview_next_intervals(
    repetitions: int = 0,
    interval_days: float = 0.0,
    ease_factor: float = 2.5,
    lapses: int = 0,
) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        r: format_interval_label(
            compute_sm2_schedule(repetitions, interval_days, ease_factor, lapses, r, now=now)["interval_days"]
        )
        for r in VALID_RATINGS
    }


def card_status(row: FlashcardReview) -> str:
    if row.repetitions == 0 and not row.last_reviewed_at:
        return "new"
    if row.repetitions >= 3 and row.interval_days >= 6.0:
        return "mastered"
    return "learning"


def serialize_srs_card(row: FlashcardReview, now: datetime | None = None) -> dict[str, Any]:
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    due_dt = _parse_iso(row.due_at, ref_now)
    is_due = due_dt <= ref_now
    return {
        "cardKey": row.card_key,
        "front": row.front,
        "back": row.back,
        "cardType": row.card_type or "Concept",
        "sourceBook": row.source_book or "",
        "sourceReference": row.source_reference or "",
        "page": int(row.page or 0),
        "repetitions": int(row.repetitions),
        "intervalDays": float(row.interval_days),
        "intervalLabel": format_interval_label(row.interval_days) if row.last_reviewed_at else "New",
        "easeFactor": round(float(row.ease_factor), 2),
        "lapses": int(row.lapses),
        "dueAt": row.due_at,
        "isDue": is_due,
        "status": card_status(row),
        "lastReviewedAt": row.last_reviewed_at,
        "lastRating": row.last_rating,
        "nextIntervals": preview_next_intervals(
            row.repetitions, row.interval_days, row.ease_factor, row.lapses
        ),
    }


def enroll_flashcards(cards: list[dict[str, Any]], source_book: str = "") -> list[dict[str, Any]]:
    """Insert any unseen flashcards into the SQLite SRS table and return serialized states."""
    if not cards:
        return []
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    ordered_keys: list[str] = []

    with get_session() as session:
        for item in cards:
            front = str(item.get("front", "")).strip()
            back = str(item.get("back", "")).strip()
            if not front or not back:
                continue
            book = str(item.get("sourceBook") or item.get("source_book") or source_book or "").strip()
            key = str(item.get("cardKey") or item.get("card_key") or make_card_key(book, front, back))
            ordered_keys.append(key)
            existing = session.get(FlashcardReview, key)
            if existing is None:
                session.add(
                    FlashcardReview(
                        card_key=key,
                        front=front,
                        back=back,
                        card_type=str(item.get("cardType") or item.get("card_type") or "Concept").strip(),
                        source_book=book,
                        source_reference=str(item.get("sourceReference") or item.get("source_reference") or "").strip(),
                        page=int(item.get("page") or 0),
                        due_at=now_iso,
                    )
                )
        session.commit()
        rows = {
            r.card_key: r
            for r in session.exec(select(FlashcardReview).where(FlashcardReview.card_key.in_(ordered_keys))).all()
        }
    return [serialize_srs_card(rows[k], now=now) for k in ordered_keys if k in rows]


def compute_srs_stats(rows: list[FlashcardReview], now: datetime | None = None) -> dict[str, int]:
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today_prefix = ref_now.date().isoformat()
    due_count = 0
    mastered_count = 0
    learning_count = 0
    new_count = 0
    reviewed_today = 0

    for row in rows:
        if _parse_iso(row.due_at, ref_now) <= ref_now:
            due_count += 1
        st = card_status(row)
        if st == "mastered":
            mastered_count += 1
        elif st == "learning":
            learning_count += 1
        else:
            new_count += 1
        if row.last_reviewed_at and row.last_reviewed_at.startswith(today_prefix):
            reviewed_today += 1

    return {
        "totalCards": len(rows),
        "dueCount": due_count,
        "newCount": new_count,
        "learningCount": learning_count,
        "masteredCount": mastered_count,
        "reviewedToday": reviewed_today,
    }
