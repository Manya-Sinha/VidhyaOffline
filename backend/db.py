import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from sqlmodel import Field, Session, SQLModel, create_engine
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_database_url() -> str:
    raw_url = os.getenv("DB_URL", "sqlite:///./vidhya.db").strip()
    if raw_url.startswith("sqlite:///./"):
        rel_path = raw_url[len("sqlite:///./"):]
        db_path = (PROJECT_ROOT / rel_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return raw_url


DATABASE_URL = _resolve_database_url()
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PersistedState(SQLModel, table=True):
    key: str = Field(primary_key=True)
    payload_json: str
    updated_at: str = Field(default_factory=utc_now_iso)


class QuizAttempt(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    quiz_id: str = Field(index=True)
    filename: str
    topic: str = ""
    score: int
    total: int
    answers_json: str
    quiz_json: str = ""
    created_at: str = Field(default_factory=utc_now_iso)


class IndexedDocument(SQLModel, table=True):
    filename: str = Field(primary_key=True)
    file_hash: str
    page_count: int = 0
    chunk_count: int = 0
    embedding_model: str = ""
    ocr_pages: int = 0
    status: str = "ready"
    error_message: str = ""
    indexed_at: str = Field(default_factory=utc_now_iso)


class SavedMaterial(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    kind: str = Field(index=True)  # "summary", "quiz", "flashcards", "tutor"
    title: str
    source_book: str = ""
    topic: str = ""
    payload_json: str
    created_at: str = Field(default_factory=utc_now_iso)


class RecentQuizQuestion(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    filename: str = Field(index=True)
    topic_key: str = Field(index=True)
    question_text: str
    created_at: str = Field(default_factory=utc_now_iso)


class FlashcardReview(SQLModel, table=True):
    card_key: str = Field(primary_key=True)
    front: str
    back: str
    card_type: str = ""
    source_book: str = Field(default="", index=True)
    source_reference: str = ""
    page: int = 0
    repetitions: int = 0
    interval_days: float = 0.0
    ease_factor: float = 2.5
    lapses: int = 0
    due_at: str = Field(default_factory=utc_now_iso, index=True)
    last_reviewed_at: str = ""
    last_rating: str = ""


def init_db() -> None:
    SQLModel.metadata.create_all(engine)
    with engine.begin() as conn:
        qa_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(quizattempt)")).fetchall()}
        if "topic" not in qa_cols:
            conn.execute(text("ALTER TABLE quizattempt ADD COLUMN topic TEXT DEFAULT ''"))
        if "quiz_json" not in qa_cols:
            conn.execute(text("ALTER TABLE quizattempt ADD COLUMN quiz_json TEXT DEFAULT ''"))

        doc_cols = {row[1] for row in conn.execute(text("PRAGMA table_info(indexeddocument)")).fetchall()}
        if "embedding_model" not in doc_cols:
            conn.execute(text("ALTER TABLE indexeddocument ADD COLUMN embedding_model TEXT DEFAULT ''"))
        if "ocr_pages" not in doc_cols:
            conn.execute(text("ALTER TABLE indexeddocument ADD COLUMN ocr_pages INTEGER DEFAULT 0"))


def get_session() -> Session:
    return Session(engine)
