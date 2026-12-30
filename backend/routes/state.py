import json
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from sqlmodel import delete, select

from ..db import FlashcardReview, PersistedState, QuizAttempt, RecentQuizQuestion, get_session, utc_now_iso

router = APIRouter()

ALLOWED_STATE_KEYS = {"summarizer", "quiz", "flashcards", "mindmap", "exam", "tutor", "profile"}


class StatePayload(BaseModel):
    data: Any
    updatedAt: str | None = None


class QuizAttemptCreate(BaseModel):
    quizId: str
    filename: str
    topic: str = ""
    score: int
    total: int
    answers: dict[str, int] = {}
    questions: list[dict[str, Any]] = []
    createdAt: str | None = None


@router.get("/api/state")
async def get_all_state():
    with get_session() as session:
        rows = session.exec(select(PersistedState)).all()
        attempts = session.exec(
            select(QuizAttempt).order_by(QuizAttempt.created_at.desc(), QuizAttempt.id.desc())
        ).all()

    states: dict[str, dict[str, Any]] = {}
    for row in rows:
        try:
            parsed = json.loads(row.payload_json)
        except json.JSONDecodeError:
            parsed = None
        states[row.key] = {
            "data": parsed,
            "updatedAt": row.updated_at,
        }

    quiz_attempts = []
    for attempt in attempts:
        try:
            answers = json.loads(attempt.answers_json)
        except json.JSONDecodeError:
            answers = {}
        try:
            questions = json.loads(attempt.quiz_json) if attempt.quiz_json else []
        except json.JSONDecodeError:
            questions = []
        quiz_attempts.append(
            {
                "id": attempt.id,
                "quizId": attempt.quiz_id,
                "filename": attempt.filename,
                "topic": attempt.topic or "",
                "score": attempt.score,
                "total": attempt.total,
                "answers": answers,
                "questions": questions if isinstance(questions, list) else [],
                "createdAt": attempt.created_at,
            }
        )

    return {"states": states, "quizAttempts": quiz_attempts}


@router.put("/api/state/{key}")
async def put_state(key: str, payload: StatePayload):
    if key not in ALLOWED_STATE_KEYS:
        raise HTTPException(status_code=400, detail="Unsupported state key")

    updated_at = payload.updatedAt or utc_now_iso()
    serialized = json.dumps(payload.data, ensure_ascii=False)

    with get_session() as session:
        existing = session.get(PersistedState, key)
        if existing is None:
            existing = PersistedState(key=key, payload_json=serialized, updated_at=updated_at)
            session.add(existing)
        else:
            existing.payload_json = serialized
            existing.updated_at = updated_at
        session.commit()

    return {"ok": True, "key": key, "updatedAt": updated_at}


@router.post("/api/quiz-attempts")
async def create_quiz_attempt(payload: QuizAttemptCreate):
    created_at = payload.createdAt or utc_now_iso()
    attempt = QuizAttempt(
        quiz_id=payload.quizId,
        filename=payload.filename,
        topic=payload.topic.strip(),
        score=payload.score,
        total=payload.total,
        answers_json=json.dumps(payload.answers, ensure_ascii=False),
        quiz_json=json.dumps(payload.questions, ensure_ascii=False),
        created_at=created_at,
    )
    with get_session() as session:
        session.add(attempt)
        session.commit()
        session.refresh(attempt)

    return {
        "id": attempt.id,
        "quizId": attempt.quiz_id,
        "filename": attempt.filename,
        "topic": attempt.topic,
        "score": attempt.score,
        "total": attempt.total,
        "answers": payload.answers,
        "questions": payload.questions,
        "createdAt": attempt.created_at,
    }


@router.delete("/api/state")
async def delete_state(key: str | None = Query(default=None)):
    with get_session() as session:
        if key is not None:
            if key not in ALLOWED_STATE_KEYS:
                raise HTTPException(status_code=400, detail="Unsupported state key")
            session.exec(delete(PersistedState).where(PersistedState.key == key))
            if key == "quiz":
                session.exec(delete(QuizAttempt))
                session.exec(delete(RecentQuizQuestion))
            elif key == "flashcards":
                session.exec(delete(FlashcardReview))
            session.commit()
            return {"ok": True, "cleared": key}

        session.exec(delete(PersistedState))
        session.exec(delete(QuizAttempt))
        session.exec(delete(RecentQuizQuestion))
        session.exec(delete(FlashcardReview))
        session.commit()
    return {"ok": True, "cleared": "all"}
