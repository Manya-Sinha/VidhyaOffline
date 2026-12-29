"""FastAPI routes for offline spaced-repetition (SM-2) flashcard review."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlmodel import delete, select

from ..db import FlashcardReview, get_session
from ..srs import (
    VALID_RATINGS,
    compute_sm2_schedule,
    compute_srs_stats,
    enroll_flashcards,
    make_card_key,
    serialize_srs_card,
)

router = APIRouter()


class SrsEnrollRequest(BaseModel):
    cards: list[dict[str, Any]]
    sourceBook: str = ""


class SrsReviewRequest(BaseModel):
    cardKey: str | None = None
    rating: str
    front: str = ""
    back: str = ""
    cardType: str = "Concept"
    sourceBook: str = ""
    sourceReference: str = ""
    page: int = 0


@router.get("/api/flashcards/srs")
async def list_srs_cards(
    book: str | None = Query(default=None),
    due_only: bool = Query(default=False),
):
    now = datetime.now(timezone.utc)
    with get_session() as session:
        all_rows = session.exec(select(FlashcardReview)).all()

    filtered = [r for r in all_rows if not book or book == "all" or r.source_book == book]
    stats = compute_srs_stats(filtered, now=now)
    serialized = [serialize_srs_card(r, now=now) for r in filtered]
    if due_only:
        serialized = [c for c in serialized if c["isDue"]]
    serialized.sort(key=lambda c: (not c["isDue"], c["dueAt"], c["front"].lower()))
    books = sorted({r.source_book for r in all_rows if r.source_book})
    return {
        "stats": stats,
        "globalDueCount": compute_srs_stats(all_rows, now=now)["dueCount"],
        "books": books,
        "cards": serialized,
    }


@router.post("/api/flashcards/srs/enroll")
async def enroll_srs_cards(req: SrsEnrollRequest):
    enrolled = enroll_flashcards(req.cards, source_book=req.sourceBook)
    now = datetime.now(timezone.utc)
    with get_session() as session:
        all_rows = session.exec(select(FlashcardReview)).all()
    return {
        "enrolled": enrolled,
        "stats": compute_srs_stats(all_rows, now=now),
    }


@router.post("/api/flashcards/srs/review")
async def review_srs_card(req: SrsReviewRequest):
    rating = req.rating.strip().lower()
    if rating not in VALID_RATINGS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid rating '{req.rating}'. Must be one of: {', '.join(VALID_RATINGS)}.",
        )

    now = datetime.now(timezone.utc)
    key = (req.cardKey or "").strip()
    if not key and req.front.strip() and req.back.strip():
        key = make_card_key(req.sourceBook, req.front, req.back)
    if not key:
        raise HTTPException(status_code=400, detail="cardKey (or front and back) is required.")

    with get_session() as session:
        row = session.get(FlashcardReview, key)
        if row is None:
            if not req.front.strip() or not req.back.strip():
                raise HTTPException(status_code=404, detail="Flashcard not found in spaced-repetition deck.")
            row = FlashcardReview(
                card_key=key,
                front=req.front.strip(),
                back=req.back.strip(),
                card_type=req.cardType.strip() or "Concept",
                source_book=req.sourceBook.strip(),
                source_reference=req.sourceReference.strip(),
                page=int(req.page or 0),
                due_at=now.isoformat(),
            )
            session.add(row)

        updated = compute_sm2_schedule(
            repetitions=row.repetitions,
            interval_days=row.interval_days,
            ease_factor=row.ease_factor,
            lapses=row.lapses,
            rating=rating,
            now=now,
        )
        row.repetitions = updated["repetitions"]
        row.interval_days = updated["interval_days"]
        row.ease_factor = updated["ease_factor"]
        row.lapses = updated["lapses"]
        row.due_at = updated["due_at"]
        row.last_reviewed_at = updated["last_reviewed_at"]
        row.last_rating = updated["last_rating"]

        session.commit()
        session.refresh(row)
        card_payload = serialize_srs_card(row, now=now)
        all_rows = session.exec(select(FlashcardReview)).all()

    return {
        "card": card_payload,
        "stats": compute_srs_stats(all_rows, now=now),
    }


@router.delete("/api/flashcards/srs/{card_key}")
async def delete_srs_card(card_key: str):
    with get_session() as session:
        row = session.get(FlashcardReview, card_key)
        if row is None:
            raise HTTPException(status_code=404, detail="Flashcard not found.")
        session.exec(delete(FlashcardReview).where(FlashcardReview.card_key == card_key))
        session.commit()
    return {"ok": True, "deleted": card_key}
