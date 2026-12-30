import json
import random
import re
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlmodel import delete, select

from .db import RecentQuizQuestion, get_session, utc_now_iso
from .ollama_client import call_ollama_chat
from .srs import enroll_flashcards, make_card_key
from .rag import (
    _tokenize_keywords,
    get_book_chunks,
    retrieve_relevant_chunks,
)
from .routes.ai import StudentProfile, _grade_guidance, _grade_short_reminder

router = APIRouter()

_FRONT_MATTER_MARKERS = (
    "textbook committee",
    "chairperson",
    "editorial board",
    "first edition",
    "reprint",
    "all rights reserved",
    "preface",
    "foreword",
    "acknowledgement",
    "printed by",
    "isbn",
    "note to teachers",
    "constitution of india",
    "fundamental duties",
)


class StudyGenerateRequest(BaseModel):
    filename: str = ""
    count: int = Field(default=5, ge=1, le=15)
    topic: str = ""
    summaryType: str = "chapter"  # "chapter" or "key_points"
    excludeQuestions: list[str] = Field(default_factory=list)
    profile: StudentProfile | None = None


class MindMapNodeExplainRequest(BaseModel):
    filename: str = ""
    topic: str = ""
    nodeLabel: str
    parentPath: list[str] = Field(default_factory=list)
    nodeSummary: str = ""
    page: int | None = None
    profile: StudentProfile | None = None


class ExamRevisionRequest(BaseModel):
    filename: str
    topic: str = ""
    count: int = Field(default=5, ge=3, le=10)
    durationMinutes: int = Field(default=10, ge=2, le=45)
    profile: StudentProfile | None = None


def _is_front_matter(text: str) -> bool:
    lower = text.lower()
    hits = sum(1 for marker in _FRONT_MATTER_MARKERS if marker in lower)
    return hits >= 2 or (len(text) < 120 and ("contents" in lower or "syllabus" in lower))


def _select_study_chunks(
    filename: str,
    topic: str = "",
    max_chunks: int = 8,
    max_chars: int = 6800,
    randomize_sampling: bool = False,
) -> list[dict[str, Any]]:
    filename_clean = (filename or "").strip()
    if not filename_clean:
        raise ValueError("Please select an uploaded textbook PDF.")
    topic_clean = (topic or "").strip()
    if topic_clean:
        chunks = retrieve_relevant_chunks(topic_clean, filename=filename_clean, top_k=max_chunks)
    else:
        all_chunks = get_book_chunks(filename_clean)
        content_chunks = [c for c in all_chunks if not _is_front_matter(c["text"])]
        pool = content_chunks if len(content_chunks) >= 2 else all_chunks
        if len(pool) <= max_chunks:
            chunks = list(pool)
        elif randomize_sampling:
            indices = sorted(random.sample(range(len(pool)), max_chunks))
            chunks = [pool[i] for i in indices]
        else:
            step = len(pool) / max_chunks
            chunks = [pool[int(i * step)] for i in range(max_chunks)]

    selected: list[dict[str, Any]] = []
    total_chars = 0
    for chunk in chunks:
        piece_len = len(chunk["text"])
        if selected and total_chars + piece_len > max_chars:
            break
        selected.append(chunk)
        total_chars += piece_len
    return selected


def _format_context(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[Page {c['page_number']}]\n{c['text']}" for c in chunks)


def _match_best_page(text: str, chunks: list[dict[str, Any]], hinted_page: Any = None) -> int:
    valid_pages = {int(c["page_number"]) for c in chunks}
    if isinstance(hinted_page, int) and hinted_page in valid_pages:
        return hinted_page

    tokens = _tokenize_keywords(text)
    best_page = int(chunks[0]["page_number"]) if chunks else 1
    best_overlap = -1
    for chunk in chunks:
        chunk_tokens = _tokenize_keywords(chunk["text"])
        overlap = len(tokens & chunk_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best_page = int(chunk["page_number"])
    return best_page


def _has_devanagari(tokens: set[str]) -> bool:
    return any("\u0900" <= ch <= "\u097f" for tok in tokens for ch in tok)


def _has_latin(tokens: set[str]) -> bool:
    return any("a" <= ch <= "z" for tok in tokens for ch in tok)


def _is_grounded_in_chunks(text: str, chunks: list[dict[str, Any]], min_ratio: float = 0.15) -> bool:
    """Verify generated study items share real vocabulary with retrieved textbook chunks (same script)."""
    item_tokens = _tokenize_keywords(text)
    if not item_tokens or not chunks:
        return True
    corpus_tokens: set[str] = set()
    for c in chunks:
        corpus_tokens.update(_tokenize_keywords(c["text"]))
    if not corpus_tokens:
        return True
    # Cross-lingual generation (e.g. Hindi questions from an English textbook) shares few verbatim tokens.
    if _has_devanagari(item_tokens) and not _has_devanagari(corpus_tokens) and not _has_latin(item_tokens):
        return True
    if _has_latin(item_tokens) and not _has_latin(corpus_tokens) and not _has_devanagari(item_tokens):
        return True
    overlap = len(item_tokens & corpus_tokens)
    return overlap >= 1 and (overlap / max(1, len(item_tokens))) >= min_ratio


def _loads_lenient_json(snippet: str) -> Any:
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        fixed = re.sub(r",\s*([}\]])", r"\1", snippet)
        return json.loads(fixed)


def _parse_json_dict(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = _loads_lenient_json(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_json_list_or_field(raw: str, field_name: str) -> list[Any] | None:
    if not raw:
        return None
    obj = _parse_json_dict(raw)
    if obj is not None and isinstance(obj.get(field_name), list):
        return obj[field_name]
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        parsed = _loads_lenient_json(cleaned[start : end + 1])
        return parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        return None


def _is_bad_flashcard_text(front: str, back: str) -> bool:
    if len(front) < 8 or len(back) < 6:
        return True
    combined = f"{front} {back}".lower()
    if "_____" in combined or "complete the sentence" in combined or "fill in the blank" in combined:
        return True
    if front.endswith((",", ";", ":")):
        return True
    return False


_SECTION_HEADING_RE = re.compile(
    r"^(?:chapter|unit|lesson|topic|section|अध्याय|पाठ|इकाई)\b[\s:.-]*\S+",
    re.IGNORECASE,
)


def _extract_book_sections(chunks: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    seen_pages: set[int] = set()

    for chunk in chunks:
        text = chunk.get("text") or ""
        if _is_front_matter(text):
            continue
        page_num = int(chunk.get("page_number") or 1)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
        candidate = ""
        for ln in lines[:4]:
            if _SECTION_HEADING_RE.match(ln):
                candidate = ln
                break
        if not candidate and lines and page_num not in seen_pages:
            first = lines[0]
            if 6 <= len(first) <= 68 and not first.endswith("."):
                candidate = first
        if not candidate:
            continue
        if len(candidate) > 64:
            candidate = candidate[:61].rstrip(" ,;:-") + "…"
        key = candidate.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)
        seen_pages.add(page_num)
        sections.append({"title": candidate, "page": page_num})
        if len(sections) >= limit:
            break
    return sections


@router.get("/api/study/sections")
async def get_book_sections(filename: str = Query(...)):
    try:
        chunks = get_book_chunks(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    pages = sorted({int(c["page_number"]) for c in chunks})
    sections = _extract_book_sections(chunks)
    return {
        "filename": filename,
        "totalPages": len(pages),
        "chunkCount": len(chunks),
        "sections": sections,
    }


@router.post("/api/study/flashcards")
async def generate_flashcards(req: StudyGenerateRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=req.topic,
            max_chunks=min(8, max(5, req.count)),
            max_chars=6000,
            randomize_sampling=not bool(req.topic.strip()),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found for flashcards.")

    context_text = _format_context(chunks)
    system_prompt = "\n".join(
        [
            "You are an expert school teacher creating high-quality revision flashcards from textbook content.",
            _grade_guidance(prof.grade),
            f"Write all flashcards in {language}.",
            "STRICT QUALITY RULES:",
            "- Use ONLY facts, definitions, concepts, and relationships explained in the textbook (never copy unanswered textbook exercises).",
            "- 'front' must be a clear, specific question or concept prompt (never fill-in-the-blank '_____').",
            "- 'back' must be a complete, educational explanatory answer (2-3 clear sentences giving the definition/fact plus why it matters or a brief example from the text).",
            "- Vary card_type across Definition, Concept, Fact, and Relationship.",
            "- Include the integer page_number from the [Page N] marker. Return ONLY valid JSON.",
        ]
    )

    seen_fronts: set[str] = set()
    seen_token_sets: list[set[str]] = []
    cards: list[dict[str, Any]] = []

    for attempt in range(3):
        needed = req.count - len(cards)
        if needed <= 0:
            break
        ask_count = needed if attempt == 0 else min(needed + 2, 12)
        schema = {
            "type": "object",
            "properties": {
                "cards": {
                    "type": "array",
                    "minItems": ask_count,
                    "items": {
                        "type": "object",
                        "properties": {
                            "front": {"type": "string"},
                            "back": {"type": "string"},
                            "card_type": {"type": "string"},
                            "page_number": {"type": "integer"},
                        },
                        "required": ["front", "back", "card_type", "page_number"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["cards"],
            "additionalProperties": False,
        }
        avoid_block = ""
        if cards:
            avoid_lines = "\n".join(f"- {c['front']}" for c in cards)
            avoid_block = f"\nDo NOT repeat these cards:\n{avoid_lines}\n"

        retry_hint = " CRITICAL: Previous output was invalid or ungrounded; emit strict JSON only and ground every card in the text." if attempt > 0 else ""
        user_prompt = (
            f"Create exactly {ask_count} distinct revision flashcards from '{req.filename}'"
            + (f" focusing on '{req.topic}'" if req.topic.strip() else "")
            + f". {_grade_short_reminder(prof.grade)}{retry_hint}{avoid_block}\n"
            + 'Return JSON: {"cards":[{"front":"...","back":"...","card_type":"Definition|Concept|Fact|Relationship","page_number":1}]}.\n\n'
            + context_text
        )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format=schema,
                num_predict=min(1800, 350 + ask_count * 240),
                temperature=0.3 if attempt == 0 else 0.5,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            if not cards:
                raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc
            break

        parsed = _extract_json_list_or_field(raw, "cards") or []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            front = re.sub(r"\s+", " ", str(item.get("front", ""))).strip()
            back = re.sub(r"\s+", " ", str(item.get("back", ""))).strip()
            card_type = str(item.get("card_type", "Concept")).strip() or "Concept"
            if _is_bad_flashcard_text(front, back):
                continue
            if language.lower() == "english" and not _is_grounded_in_chunks(f"{front} {back}", chunks, min_ratio=0.14):
                continue
            front_key = re.sub(r"[^a-z0-9\u0900-\u0dff]+", "", front.lower())
            if not front_key or front_key in seen_fronts:
                continue
            front_tokens = _tokenize_keywords(front)
            if _is_too_similar(front_tokens, seen_token_sets, threshold=0.72):
                continue
            seen_fronts.add(front_key)
            seen_token_sets.append(front_tokens)
            page_num = _match_best_page(f"{front} {back}", chunks, item.get("page_number"))
            cards.append(
                {
                    "cardKey": make_card_key(req.filename, front, back),
                    "front": front,
                    "back": back,
                    "card_type": card_type,
                    "page": page_num,
                    "sourceBook": req.filename,
                    "source_reference": f"{req.filename}, Page {page_num}",
                }
            )
            if len(cards) >= req.count:
                break

    if not cards:
        raise HTTPException(
            status_code=502,
            detail="Could not generate valid flashcards from this section. Try specifying a topic or generating again.",
        )

    enroll_flashcards(cards, source_book=req.filename)
    pages_used = sorted({c["page"] for c in cards})
    return {
        "cards": cards,
        "notice": f"Generated {len(cards)} textbook-grounded flashcards from pages {', '.join(map(str, pages_used))}.",
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }


def _clean_option(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:[A-Da-d]|[1-4])\s*[\).:-]\s*", "", str(text or "")).strip()
    return re.sub(r"\s+", " ", cleaned)


def _is_too_similar(tokens_a: set[str], existing_sets: list[set[str]], threshold: float = 0.65) -> bool:
    if not tokens_a:
        return False
    for tokens_b in existing_sets:
        union = tokens_a | tokens_b
        if union and (len(tokens_a & tokens_b) / len(union)) >= threshold:
            return True
    return False


def _load_recent_quiz_questions(filename: str) -> list[str]:
    with get_session() as session:
        rows = session.exec(
            select(RecentQuizQuestion)
            .where(RecentQuizQuestion.filename == filename)
            .order_by(RecentQuizQuestion.id.desc())
            .limit(15)
        ).all()
    return [r.question_text for r in rows]


def _save_recent_quiz_questions(filename: str, topic: str, questions: list[str]) -> None:
    if not questions:
        return
    topic_key = (topic or "").strip().lower()
    now = utc_now_iso()
    with get_session() as session:
        for q in questions:
            session.add(
                RecentQuizQuestion(
                    filename=filename,
                    topic_key=topic_key,
                    question_text=q,
                    created_at=now,
                )
            )
        session.commit()
        all_rows = session.exec(
            select(RecentQuizQuestion)
            .where(RecentQuizQuestion.filename == filename)
            .order_by(RecentQuizQuestion.id.desc())
        ).all()
        if len(all_rows) > 40:
            stale_ids = [r.id for r in all_rows[40:] if r.id is not None]
            if stale_ids:
                session.exec(
                    delete(RecentQuizQuestion).where(RecentQuizQuestion.id.in_(stale_ids))
                )
                session.commit()


def _parse_quiz_candidates(
    raw: str,
    filename: str,
    chunks: list[dict[str, Any]],
    seen_token_sets: list[set[str]],
    excluded_token_sets: list[set[str]],
    max_needed: int,
    existing_count: int,
    check_grounding: bool = True,
) -> list[dict[str, Any]]:
    parsed = _extract_json_list_or_field(raw, "questions") or []
    accepted: list[dict[str, Any]] = []

    for item in parsed:
        if not isinstance(item, dict):
            continue
        q_text = re.sub(r"\s+", " ", str(item.get("question", ""))).strip()
        correct_answer = _clean_option(item.get("correct_answer", ""))
        raw_wrong = item.get("wrong_options")
        explanation = re.sub(r"\s+", " ", str(item.get("explanation", ""))).strip()

        if len(q_text) < 10 or "_____" in q_text or "complete the sentence" in q_text.lower():
            continue
        if not correct_answer or not isinstance(raw_wrong, list) or len(raw_wrong) != 3:
            continue
        wrong_options = [_clean_option(opt) for opt in raw_wrong]
        if any(not opt for opt in wrong_options):
            continue
        if len(correct_answer) >= 10 and correct_answer.lower() in q_text.lower():
            continue

        all_lower = {correct_answer.lower(), *(w.lower() for w in wrong_options)}
        if ("true" in all_lower and "false" in all_lower) or ("yes" in all_lower and "no" in all_lower):
            continue
        if q_text.lower().startswith(("does ", "is ", "are ", "can ", "do ")) and any(
            opt.lower().startswith(("yes", "no", "true", "false")) for opt in all_lower
        ):
            continue
        if len(all_lower) != 4:
            continue

        if check_grounding and not _is_grounded_in_chunks(f"{q_text} {correct_answer} {explanation}", chunks, min_ratio=0.14):
            continue

        q_tokens = _tokenize_keywords(q_text)
        if _is_too_similar(q_tokens, excluded_token_sets, threshold=0.72):
            continue
        if _is_too_similar(q_tokens, seen_token_sets, threshold=0.70):
            continue
        seen_token_sets.append(q_tokens)

        answer_index = (existing_count + len(accepted) + sum(ord(ch) for ch in q_text[:12])) % 4
        options = list(wrong_options)
        options.insert(answer_index, correct_answer)

        page_num = _match_best_page(
            f"{q_text} {correct_answer} {explanation}",
            chunks,
            item.get("page_number"),
        )
        accepted.append(
            {
                "question": q_text,
                "options": options,
                "answer": answer_index,
                "explanation": explanation or f"Supported by {filename}, Page {page_num}.",
                "page": page_num,
                "source_reference": f"{filename}, Page {page_num}",
            }
        )
        if len(accepted) >= max_needed:
            break
    return accepted


@router.post("/api/study/quiz")
async def generate_quiz(req: StudyGenerateRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    topic_clean = (req.topic or "").strip()

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=topic_clean,
            max_chunks=max(8, req.count + 3),
            max_chars=6500,
            randomize_sampling=not bool(topic_clean),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found for quiz generation.")

    recent_saved = _load_recent_quiz_questions(req.filename)
    combined_excluded = []
    seen_excl = set()
    for q in [*(req.excludeQuestions or []), *recent_saved]:
        cleaned = re.sub(r"\s+", " ", str(q or "")).strip()
        if cleaned and cleaned.lower() not in seen_excl:
            seen_excl.add(cleaned.lower())
            combined_excluded.append(cleaned)
    excluded_prompt_list = combined_excluded[:12]
    excluded_token_sets = [_tokenize_keywords(q) for q in combined_excluded]

    context_text = _format_context(chunks)
    difficulty_note = (
        "Keep questions concrete, straightforward, and easy to understand for primary students."
        if prof.grade <= 5
        else "Test conceptual understanding, reasoning, and application appropriate for the student's class."
    )
    system_prompt = "\n".join(
        [
            "You are an experienced school teacher designing textbook multiple-choice quizzes.",
            _grade_guidance(prof.grade),
            difficulty_note,
            f"Write all questions, options, and explanations in {language}.",
            "STRICT QUIZ QUALITY RULES:",
            "- Base every question strictly on concepts explained in the TEXTBOOK CONTENT.",
            "- Ask varied, meaningful Wh-/How/What/Why questions (never True/False, Yes/No, or fill-in-the-blank).",
            "- Never give away the answer in the question wording.",
            "- Give 1 clearly correct_answer, 3 plausible distinct wrong_options, a helpful 2-sentence educational explanation, and integer page_number.",
            "- Return ONLY valid JSON.",
        ]
    )

    questions: list[dict[str, Any]] = []
    seen_token_sets: list[set[str]] = []

    for attempt in range(3):
        needed = req.count - len(questions)
        if needed <= 0:
            break

        avoid_items = excluded_prompt_list + [q["question"] for q in questions]
        avoid_block = ""
        if avoid_items:
            avoid_lines = "\n".join(f"- {q}" for q in avoid_items[:12])
            avoid_block = f"\nAvoid repeating:\n{avoid_lines}\n"

        topic_instruction = f" specifically on '{topic_clean}'" if topic_clean else ""
        request_count = min(needed + 2, 12)
        schema = {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "minItems": request_count,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "correct_answer": {"type": "string"},
                            "wrong_options": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 3,
                                "maxItems": 3,
                            },
                            "explanation": {"type": "string"},
                            "page_number": {"type": "integer"},
                        },
                        "required": ["question", "correct_answer", "wrong_options", "explanation", "page_number"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["questions"],
            "additionalProperties": False,
        }
        retry_hint = " CRITICAL: Ensure strict valid JSON matching the schema and avoid any previously rejected questions." if attempt > 0 else ""
        user_prompt = (
            f"Create exactly {request_count} fresh MCQs from '{req.filename}'{topic_instruction}. "
            f"{_grade_short_reminder(prof.grade)}{retry_hint}{avoid_block}"
            + '\nReturn JSON: {"questions":[{"question":"...","correct_answer":"...","wrong_options":["...","...","..."],"explanation":"...","page_number":1}]}.\n\n'
            + context_text
        )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format=schema,
                num_predict=min(1900, 300 + request_count * 220),
                temperature=0.45 if attempt == 0 else 0.65,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            if not questions:
                raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc
            break

        batch = _parse_quiz_candidates(
            raw=raw,
            filename=req.filename,
            chunks=chunks,
            seen_token_sets=seen_token_sets,
            excluded_token_sets=excluded_token_sets,
            max_needed=needed,
            existing_count=len(questions),
            check_grounding=(language.lower() == "english"),
        )
        questions.extend(batch)

    if not questions:
        raise HTTPException(
            status_code=502,
            detail="Could not generate fresh quiz questions from this section. Try another topic or generate again.",
        )

    _save_recent_quiz_questions(req.filename, topic_clean, [q["question"] for q in questions])

    pages_used = sorted({q["page"] for q in questions})
    return {
        "questions": questions,
        "topic": topic_clean,
        "notice": f"Generated {len(questions)} fresh textbook-grounded quiz questions from pages {', '.join(map(str, pages_used))}.",
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }


@router.post("/api/study/summary")
async def generate_summary(req: StudyGenerateRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    summary_type = "key_points" if req.summaryType == "key_points" else "chapter"

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=req.topic,
            max_chunks=9,
            max_chars=7400,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found to summarize.")

    context_text = _format_context(chunks)
    mode_instruction = (
        "Create comprehensive KEY-POINT STUDY NOTES covering every important topic, rule, definition, and syntax/example in the excerpts."
        if summary_type == "key_points"
        else "Create comprehensive, structured CHAPTER STUDY NOTES with an overview, detailed topic-by-topic sections (including explanations, examples, and exact SQL/code syntax or formulas where present in the text), key points, and important definitions."
    )

    system_prompt = "\n".join(
        [
            "You are an expert school teacher creating comprehensive, high-value study notes from textbook content.",
            _grade_guidance(prof.grade),
            f"Write the entire summary in {language}.",
            mode_instruction,
            "STRICT SUMMARY RULES:",
            "- Cover ALL major concepts, subtopics, rules, examples, and SQL syntax/commands/formulas present in the textbook excerpts (do NOT give a tiny shallow summary).",
            "- Use ONLY information grounded in the textbook excerpts. Never invent unrelated facts.",
            "- Cite the integer page_number from the [Page N] marker on every section, key point, and definition.",
            "- Return ONLY valid JSON matching the schema.",
        ]
    )

    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "overview": {"type": "string"},
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "heading": {"type": "string"},
                        "explanation": {"type": "string"},
                        "example_or_syntax": {"type": "string"},
                        "page_number": {"type": "integer"},
                    },
                    "required": ["heading", "explanation", "example_or_syntax", "page_number"],
                    "additionalProperties": False,
                },
            },
            "key_points": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "point": {"type": "string"},
                        "page_number": {"type": "integer"},
                    },
                    "required": ["point", "page_number"],
                    "additionalProperties": False,
                },
            },
            "definitions_and_examples": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "term": {"type": "string"},
                        "explanation": {"type": "string"},
                        "page_number": {"type": "integer"},
                    },
                    "required": ["term", "explanation", "page_number"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["title", "overview", "sections", "key_points", "definitions_and_examples"],
        "additionalProperties": False,
    }

    title = req.topic.strip() or req.filename
    overview = ""
    sections: list[dict[str, Any]] = []
    key_points: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []

    for attempt in range(2):
        retry_hint = " CRITICAL: Return valid JSON matching every required schema field." if attempt > 0 else ""
        user_prompt = (
            f"Create detailed study notes summarizing '{req.filename}'"
            + (f" focusing on '{req.topic}'" if req.topic.strip() else "")
            + f". {_grade_short_reminder(prof.grade)}{retry_hint}\n"
            + 'Schema: {"title":"...","overview":"...","sections":[{"heading":"...","explanation":"...","example_or_syntax":"...","page_number":1}],"key_points":[{"point":"...","page_number":1}],"definitions_and_examples":[{"term":"...","explanation":"...","page_number":1}]}.\n'
            + "Include 4-5 rich sections (preserving exact SQL syntax, commands, or concrete examples in example_or_syntax when present in the text), 5-6 key_points, and 4-6 definitions_and_examples.\n\n"
            + context_text
        )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format=schema,
                num_predict=1350,
                temperature=0.25 if attempt == 0 else 0.4,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc

        parsed = _parse_json_dict(raw)
        if not parsed:
            continue

        title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or (req.topic.strip() or req.filename)
        overview = re.sub(r"\s+", " ", str(parsed.get("overview", ""))).strip()

        sections = []
        seen_headings: set[str] = set()
        for item in parsed.get("sections") or []:
            if not isinstance(item, dict):
                continue
            heading = re.sub(r"\s+", " ", str(item.get("heading", ""))).strip()
            explanation = re.sub(r"\s+", " ", str(item.get("explanation", ""))).strip()
            example_or_syntax = str(item.get("example_or_syntax", "")).strip()
            if not heading or not explanation or heading.lower() in seen_headings:
                continue
            seen_headings.add(heading.lower())
            page_num = _match_best_page(
                f"{heading} {explanation} {example_or_syntax}",
                chunks,
                item.get("page_number"),
            )
            sections.append(
                {
                    "heading": heading,
                    "explanation": explanation,
                    "example_or_syntax": example_or_syntax,
                    "page": page_num,
                }
            )

        key_points = []
        seen_kps: set[str] = set()
        for item in parsed.get("key_points") or []:
            if not isinstance(item, dict):
                continue
            point_text = re.sub(r"\s+", " ", str(item.get("point", ""))).strip()
            if not point_text or point_text.lower() in seen_kps:
                continue
            seen_kps.add(point_text.lower())
            page_num = _match_best_page(point_text, chunks, item.get("page_number"))
            key_points.append({"point": point_text, "page": page_num})

        definitions = []
        seen_defs: set[str] = set()
        for item in parsed.get("definitions_and_examples") or []:
            if not isinstance(item, dict):
                continue
            term = re.sub(r"\s+", " ", str(item.get("term", ""))).strip()
            explanation = re.sub(r"\s+", " ", str(item.get("explanation", ""))).strip()
            if not term or not explanation or term.lower() in seen_defs:
                continue
            seen_defs.add(term.lower())
            page_num = _match_best_page(f"{term} {explanation}", chunks, item.get("page_number"))
            definitions.append({"term": term, "explanation": explanation, "page": page_num})

        if overview or key_points or sections:
            break

    if not overview and not key_points and not sections:
        raise HTTPException(
            status_code=502,
            detail="Could not generate a valid summary from this section. Try specifying a chapter or topic.",
        )

    pages_used = sorted(
        {
            *(sec["page"] for sec in sections),
            *(kp["page"] for kp in key_points),
            *(d["page"] for d in definitions),
            *(int(c["page_number"]) for c in chunks[:2]),
        }
    )
    return {
        "title": title,
        "summaryType": summary_type,
        "overview": overview,
        "sections": sections,
        "key_points": key_points,
        "definitions_and_examples": definitions,
        "pages": pages_used,
        "source_reference": f"{req.filename} (Pages {', '.join(map(str, pages_used))})",
        "notice": f"Generated {summary_type.replace('_', ' ')} grounded in pages {', '.join(map(str, pages_used))}.",
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }


def _normalize_mindmap_node(
    raw_node: Any,
    *,
    node_id: str,
    depth: int,
    filename: str,
    chunks: list[dict[str, Any]],
    fallback_page: int | None = None,
) -> dict[str, Any] | None:
    if not isinstance(raw_node, dict):
        return None
    label = re.sub(r"\s+", " ", str(raw_node.get("label") or raw_node.get("title") or "")).strip()
    if not label:
        return None
    if len(label) > 72:
        label = label[:69].rstrip(" ,;:-") + "…"

    summary = re.sub(r"\s+", " ", str(raw_node.get("summary") or raw_node.get("description") or "")).strip()
    raw_children = raw_node.get("children") or raw_node.get("subtopics") or raw_node.get("branches") or []

    page_num: int | None = None
    if chunks:
        hint = raw_node.get("page_number") or raw_node.get("page") or fallback_page
        page_num = _match_best_page(f"{label} {summary}", chunks, hint)

    children: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    if depth < 3 and isinstance(raw_children, list):
        for child in raw_children:
            if not isinstance(child, dict):
                continue
            raw_child_label = re.sub(
                r"\s+", " ", str(child.get("label") or child.get("title") or "")
            ).strip()
            if not raw_child_label or raw_child_label.lower() in seen_labels:
                continue
            seen_labels.add(raw_child_label.lower())
            normalized_child = _normalize_mindmap_node(
                child,
                node_id=f"{node_id}-{len(children)}",
                depth=depth + 1,
                filename=filename,
                chunks=chunks,
                fallback_page=page_num,
            )
            if normalized_child is not None:
                children.append(normalized_child)
            if len(children) >= (6 if depth == 0 else 4):
                break

    node: dict[str, Any] = {
        "id": node_id,
        "label": label,
        "summary": summary or f"Key concept connected to {label}.",
        "children": children,
    }
    if page_num is not None:
        node["page"] = page_num
        if filename:
            node["source_reference"] = f"{filename}, Page {page_num}"
    return node


def _collect_mindmap_pages(node: dict[str, Any] | None, out: set[int]) -> None:
    if not isinstance(node, dict):
        return
    if isinstance(node.get("page"), int) and node["page"] > 0:
        out.add(node["page"])
    for child in node.get("children") or []:
        _collect_mindmap_pages(child, out)


@router.post("/api/study/mindmap")
async def generate_mindmap(req: StudyGenerateRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    filename_clean = (req.filename or "").strip()
    topic_clean = (req.topic or "").strip()

    if not filename_clean and not topic_clean:
        raise HTTPException(
            status_code=422,
            detail="Select an uploaded book or enter a topic to generate a mind map.",
        )

    chunks: list[dict[str, Any]] = []
    if filename_clean:
        try:
            chunks = _select_study_chunks(
                filename_clean,
                topic=topic_clean,
                max_chunks=9,
                max_chars=7000,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not chunks:
            raise HTTPException(status_code=422, detail="No readable textbook content found for a mind map.")

    map_subject = topic_clean or (filename_clean.rsplit(".", 1)[0] if filename_clean else "Study Topic")
    context_text = _format_context(chunks) if chunks else ""

    source_rule = (
        "- Use ONLY concepts, facts, and terms grounded in the TEXTBOOK EXCERPTS. Set integer page_number from [Page N].\n"
        if chunks
        else "- Cover the essential concepts accurately for this student's class level. Set page_number to 0.\n"
    )
    system_prompt = "\n".join(
        [
            "You are an expert school teacher creating a structured, student-friendly concept mind map.",
            _grade_guidance(prof.grade),
            f"CRITICAL LANGUAGE RULE: Write ALL titles, node labels, and summaries strictly in clear, natural {language}.",
            "MIND MAP STRUCTURE RULES:",
            "- Create 1 central root node, 4 concise main branches covering distinct big ideas, and 2 to 3 sub-nodes under each branch.",
            "- Keep each label short and scannable (2 to 5 words) so nodes fit neatly on an interactive diagram.",
            "- Give every node a concise 1-sentence summary adapted to the student's Class.",
            source_rule.rstrip(),
            "- Return ONLY valid JSON matching the schema.",
        ]
    )

    leaf_schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "summary": {"type": "string"},
            "page_number": {"type": "integer"},
        },
        "required": ["label", "summary", "page_number"],
        "additionalProperties": False,
    }
    branch_schema = {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "summary": {"type": "string"},
            "page_number": {"type": "integer"},
            "children": {"type": "array", "items": leaf_schema},
        },
        "required": ["label", "summary", "page_number", "children"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "root": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "summary": {"type": "string"},
                    "page_number": {"type": "integer"},
                    "children": {"type": "array", "items": branch_schema},
                },
                "required": ["label", "summary", "page_number", "children"],
                "additionalProperties": False,
            },
        },
        "required": ["title", "root"],
        "additionalProperties": False,
    }

    normalized_root: dict[str, Any] | None = None
    map_title = map_subject

    for attempt in range(2):
        retry_hint = " CRITICAL: Return strict valid JSON matching the exact schema with non-empty branches." if attempt > 0 else ""
        if chunks:
            user_prompt = (
                f"Create an interactive study mind map from '{filename_clean}'"
                + (f" on chapter/topic '{topic_clean}'" if topic_clean else "")
                + f". {_grade_short_reminder(prof.grade)}{retry_hint}\n"
                + 'Schema: {"title":"...","root":{"label":"...","summary":"...","page_number":1,"children":[{"label":"...","summary":"...","page_number":1,"children":[{"label":"...","summary":"...","page_number":1}]}]}}.\n\n'
                + context_text
            )
        else:
            user_prompt = (
                f"Create a clear interactive study mind map for school students on the topic: '{topic_clean}'. "
                f"{_grade_short_reminder(prof.grade)}{retry_hint}\n"
                + 'Schema: {"title":"...","root":{"label":"...","summary":"...","page_number":0,"children":[{"label":"...","summary":"...","page_number":0,"children":[{"label":"...","summary":"...","page_number":0}]}]}}.'
            )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format=schema,
                num_predict=1400,
                temperature=0.3 if attempt == 0 else 0.45,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc

        parsed = _parse_json_dict(raw)
        if not parsed:
            continue

        raw_root = parsed.get("root")
        candidate_root = _normalize_mindmap_node(
            raw_root,
            node_id="root",
            depth=0,
            filename=filename_clean,
            chunks=chunks,
        )
        if candidate_root and len(candidate_root.get("children") or []) >= 2:
            normalized_root = candidate_root
            map_title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or candidate_root["label"]
            break

    if not normalized_root:
        raise HTTPException(
            status_code=502,
            detail="Could not generate a structured mind map from this input. Try specifying a clear topic or chapter.",
        )

    pages_set: set[int] = set()
    _collect_mindmap_pages(normalized_root, pages_set)
    pages_used = sorted(pages_set)
    source_ref = (
        f"{filename_clean} (Pages {', '.join(map(str, pages_used))})"
        if filename_clean and pages_used
        else (filename_clean or f"Topic: {topic_clean}")
    )
    notice = (
        f"Generated interactive mind map grounded in pages {', '.join(map(str, pages_used))}."
        if filename_clean and pages_used
        else f"Generated interactive mind map for '{topic_clean or map_title}'."
    )

    return {
        "title": map_title,
        "topic": topic_clean,
        "root": normalized_root,
        "pages": pages_used,
        "source_reference": source_ref,
        "notice": notice,
        "sources": [{"filename": filename_clean, "pages": pages_used}] if filename_clean else [],
    }


@router.post("/api/study/mindmap/explain")
async def explain_mindmap_node(req: MindMapNodeExplainRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    node_label = re.sub(r"\s+", " ", (req.nodeLabel or "")).strip()
    if not node_label:
        raise HTTPException(status_code=422, detail="A concept label is required.")

    filename_clean = (req.filename or "").strip()
    topic_clean = (req.topic or "").strip()
    path_str = " -> ".join(p.strip() for p in (req.parentPath or []) if p and p.strip())
    query_text = " ".join(part for part in (topic_clean, path_str, node_label) if part).strip()

    chunks: list[dict[str, Any]] = []
    if filename_clean:
        try:
            chunks = retrieve_relevant_chunks(query_text, filename=filename_clean, top_k=4)
        except Exception:
            chunks = []

    page_num: int | None = None
    if chunks:
        page_num = _match_best_page(f"{node_label} {req.nodeSummary}", chunks, req.page)

    system_prompt = "\n".join(
        [
            "You are Vidhya, a warm and clear school tutor explaining one node of a study mind map.",
            _grade_guidance(prof.grade),
            f"Write your entire explanation and example strictly in natural, clear {language}.",
            (
                "Explain strictly from the TEXTBOOK EXCERPTS without inventing outside facts."
                if chunks
                else "Give a clear, accurate school-level explanation adapted to the student's Class."
            ),
            "Return ONLY valid JSON: {\"explanation\":\"...\",\"example\":\"...\"}.",
        ]
    )

    schema = {
        "type": "object",
        "properties": {
            "explanation": {"type": "string"},
            "example": {"type": "string"},
        },
        "required": ["explanation", "example"],
        "additionalProperties": False,
    }

    user_parts = [
        f"Concept to explain: {node_label}",
        f"Mind map path: {path_str or node_label}",
    ]
    if req.nodeSummary:
        user_parts.append(f"Brief node note: {req.nodeSummary}")
    user_parts.append(
        f"Give a helpful 3-4 sentence explanation plus 1 concrete relatable example. {_grade_short_reminder(prof.grade)}"
    )
    if chunks:
        user_parts.append("\nTEXTBOOK EXCERPTS:\n" + _format_context(chunks))

    explanation = ""
    example = ""
    for attempt in range(2):
        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "\n".join(user_parts)}],
                model=prof.model,
                response_format=schema if attempt == 0 else None,
                num_predict=450,
                temperature=0.3 if attempt == 0 else 0.4,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc

        parsed = _parse_json_dict(raw)
        if parsed and str(parsed.get("explanation", "")).strip():
            explanation = re.sub(r"\s+", " ", str(parsed["explanation"])).strip()
            example = re.sub(r"\s+", " ", str(parsed.get("example", ""))).strip()
            break
        if attempt == 1 and raw.strip():
            explanation = raw.strip()
            break

    if not explanation:
        explanation = req.nodeSummary or f"{node_label} is an important part of {topic_clean or 'this topic'}."

    return {
        "nodeLabel": node_label,
        "explanation": explanation,
        "example": example,
        "page": page_num,
        "source_reference": f"{filename_clean}, Page {page_num}" if filename_clean and page_num else "",
    }


@router.post("/api/study/exam-revision")
async def generate_exam_revision(req: ExamRevisionRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    topic_clean = (req.topic or "").strip()

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=topic_clean,
            max_chunks=max(9, req.count + 3),
            max_chars=6600,
            randomize_sampling=not bool(topic_clean),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found for exam revision.")

    context_text = _format_context(chunks)

    # Pass 1: Exam Key Points + Likely Subjective Questions (short/long answer with marks & model answers).
    pack_system = "\n".join(
        [
            "You are an experienced school board teacher preparing a focused Exam Revision Pack.",
            _grade_guidance(prof.grade),
            f"CRITICAL LANGUAGE RULE: Write ALL key points, exam questions, and model answers strictly in natural, clear {language}.",
            "STRICT RULES:",
            "- Use ONLY facts and concepts from the provided TEXTBOOK EXCERPTS.",
            "- For every key_point and likely_question, provide the exact integer page_number from [Page N].",
            "- Create 5-6 high-yield key_points for last-minute revision.",
            "- Create 4-5 likely_questions that teachers commonly ask in school exams (mix of 2-mark Short Answer, 3-mark Conceptual, and 5-mark Long Answer) with crisp, full-mark model_answer text.",
            "- Return ONLY valid JSON matching the schema.",
        ]
    )
    pack_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "key_points": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "point": {"type": "string"},
                        "page_number": {"type": "integer"},
                    },
                    "required": ["point", "page_number"],
                    "additionalProperties": False,
                },
            },
            "likely_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "marks": {"type": "integer"},
                        "question_type": {"type": "string"},
                        "model_answer": {"type": "string"},
                        "page_number": {"type": "integer"},
                    },
                    "required": ["question", "marks", "question_type", "model_answer", "page_number"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["title", "key_points", "likely_questions"],
        "additionalProperties": False,
    }

    pack_title = topic_clean or req.filename
    key_points: list[dict[str, Any]] = []
    likely_questions: list[dict[str, Any]] = []

    for attempt in range(2):
        retry_hint = " CRITICAL: Return valid JSON matching every schema key." if attempt > 0 else ""
        pack_prompt = (
            f"Create an Exam Revision Pack for '{req.filename}'"
            + (f" focusing on '{topic_clean}'" if topic_clean else "")
            + f". {_grade_short_reminder(prof.grade)}{retry_hint}\n"
            + 'Schema: {"title":"...","key_points":[{"point":"...","page_number":1}],"likely_questions":[{"question":"...","marks":2,"question_type":"Short Answer|Long Answer|Application","model_answer":"...","page_number":1}]}.\n\n'
            + context_text
        )
        try:
            raw_pack = await call_ollama_chat(
                [{"role": "system", "content": pack_system}, {"role": "user", "content": pack_prompt}],
                model=prof.model,
                response_format=pack_schema,
                num_predict=1300,
                temperature=0.25 if attempt == 0 else 0.4,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc

        parsed = _parse_json_dict(raw_pack)
        if not parsed:
            continue

        pack_title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or pack_title
        key_points = []
        seen_kp: set[str] = set()
        for item in parsed.get("key_points") or []:
            if not isinstance(item, dict):
                continue
            pt = re.sub(r"\s+", " ", str(item.get("point", ""))).strip()
            if not pt or pt.lower() in seen_kp:
                continue
            seen_kp.add(pt.lower())
            pg = _match_best_page(pt, chunks, item.get("page_number"))
            key_points.append(
                {
                    "point": pt,
                    "page": pg,
                    "source_reference": f"{req.filename}, Page {pg}",
                }
            )

        likely_questions = []
        seen_lq: set[str] = set()
        for item in parsed.get("likely_questions") or []:
            if not isinstance(item, dict):
                continue
            q_txt = re.sub(r"\s+", " ", str(item.get("question", ""))).strip()
            ans_txt = re.sub(r"\s+", " ", str(item.get("model_answer", ""))).strip()
            if not q_txt or not ans_txt or q_txt.lower() in seen_lq:
                continue
            seen_lq.add(q_txt.lower())
            raw_marks = item.get("marks")
            marks = int(raw_marks) if isinstance(raw_marks, (int, float)) and 1 <= int(raw_marks) <= 10 else 2
            q_type = re.sub(r"\s+", " ", str(item.get("question_type") or "Short Answer")).strip()
            pg = _match_best_page(f"{q_txt} {ans_txt}", chunks, item.get("page_number"))
            likely_questions.append(
                {
                    "question": q_txt,
                    "marks": marks,
                    "question_type": q_type,
                    "model_answer": ans_txt,
                    "page": pg,
                    "source_reference": f"{req.filename}, Page {pg}",
                }
            )

        if key_points and likely_questions:
            break

    # Pass 2: Timed MCQ Test reusing strict MCQ validation/dedup helpers.
    mcq_system = "\n".join(
        [
            "You are an experienced school exam setter creating a timed multiple-choice revision test.",
            _grade_guidance(prof.grade),
            f"Write all questions, options, and explanations in {language}.",
            "- Base every MCQ strictly on the TEXTBOOK EXCERPTS.",
            "- Ask clear exam-worthy Wh-/How/What/Why questions (no True/False or Yes/No).",
            "- Provide 1 correct_answer, 3 distinct plausible wrong_options, a concise explanation, and integer page_number.",
            "- Return ONLY valid JSON.",
        ]
    )
    timed_test: list[dict[str, Any]] = []
    seen_mcq_tokens: list[set[str]] = []
    for attempt in range(3):
        needed = req.count - len(timed_test)
        if needed <= 0:
            break
        ask_cnt = min(needed + 2, 10)
        mcq_schema = {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "minItems": ask_cnt,
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "correct_answer": {"type": "string"},
                            "wrong_options": {
                                "type": "array",
                                "minItems": 3,
                                "maxItems": 3,
                                "items": {"type": "string"},
                            },
                            "explanation": {"type": "string"},
                            "page_number": {"type": "integer"},
                        },
                        "required": ["question", "correct_answer", "wrong_options", "explanation", "page_number"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["questions"],
            "additionalProperties": False,
        }
        avoid = "\n".join(f"- {q['question']}" for q in timed_test)
        avoid_block = f"\nDo NOT repeat:\n{avoid}\n" if avoid else ""
        mcq_prompt = (
            f"Create {ask_cnt} distinct timed-test MCQs from '{req.filename}'"
            + (f" on '{topic_clean}'" if topic_clean else "")
            + f". {_grade_short_reminder(prof.grade)}{avoid_block}\n"
            + 'Return JSON: {"questions":[{"question":"...","correct_answer":"...","wrong_options":["...","...","..."],"explanation":"...","page_number":1}]}.\n\n'
            + context_text
        )
        try:
            raw_mcq = await call_ollama_chat(
                [{"role": "system", "content": mcq_system}, {"role": "user", "content": mcq_prompt}],
                model=prof.model,
                response_format=mcq_schema if attempt < 2 else None,
                num_predict=min(1600, 320 + ask_cnt * 240),
                temperature=0.25 if attempt == 0 else 0.45,
                repeat_penalty=1.12,
                num_ctx=4096,
            )
        except Exception as exc:
            if not timed_test:
                raise HTTPException(status_code=503, detail=f"Local AI service error: {exc}") from exc
            break

        batch = _parse_quiz_candidates(
            raw_mcq,
            req.filename,
            chunks,
            seen_mcq_tokens,
            [],
            max_needed=needed,
            existing_count=len(timed_test),
            check_grounding=(attempt < 2 and language.lower() == "english"),
        )
        timed_test.extend(batch)

    if not key_points and not likely_questions and not timed_test:
        raise HTTPException(
            status_code=502,
            detail="Could not generate a complete exam revision pack from this section. Try specifying a chapter or topic.",
        )

    pages_used = sorted(
        {
            *(k["page"] for k in key_points),
            *(q["page"] for q in likely_questions),
            *(m["page"] for m in timed_test),
            *(int(c["page_number"]) for c in chunks[:2]),
        }
    )
    return {
        "title": pack_title,
        "topic": topic_clean,
        "durationMinutes": req.durationMinutes,
        "key_points": key_points,
        "likely_questions": likely_questions,
        "timed_test": timed_test,
        "pages": pages_used,
        "source_reference": f"{req.filename} (Pages {', '.join(map(str, pages_used))})",
        "notice": (
            f"Generated exam revision pack ({len(key_points)} key points, {len(likely_questions)} likely questions, "
            f"{len(timed_test)} timed MCQs · {req.durationMinutes} min) from pages {', '.join(map(str, pages_used))}."
        ),
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }
