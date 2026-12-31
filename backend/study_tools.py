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
from .translator import (
    LANGUAGE_META,
    has_target_script,
    is_nllb_available,
    localize_study_result,
)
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


def _is_digit_table_chunk(text: str) -> bool:
    """Detect dense standalone digit/table-grid chunks that inflate tokens without prose context."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False
    short_or_num = sum(
        1
        for ln in lines
        if len(ln) <= 4 or all(ch.isdigit() or ch in ",.-+*/=<>| " for ch in ln)
    )
    return (short_or_num / len(lines)) >= 0.55


def _study_error_detail(exc: Exception) -> str:
    msg = str(exc).strip()
    if msg:
        return f"Local AI service error: {msg}"
    return f"Local AI service error ({type(exc).__name__}): local model request timed out or failed."


def _resolve_study_prompt_language(language: str, context_text: str) -> tuple[str, bool]:
    """Return (prompt_language_label, should_post_localize).

    When the student chooses an Indian language and NLLB-200 is available offline, generate
    accurate grounded content in English first for non-native textbooks, then translate locally
    so small 2B-3B models do not hallucinate facts or lose schema fidelity.
    """
    clean_lang = (language or "English").strip() or "English"
    meta = LANGUAGE_META.get(clean_lang)
    if not meta:
        return clean_lang, False
    nllb_ready = is_nllb_available()
    if context_text and has_target_script(context_text, clean_lang, min_chars=25):
        return meta["native_label"], nllb_ready
    if nllb_ready:
        return "English", True
    return meta["native_label"], False


def _clean_example_or_syntax(raw_val: str, context_text: str) -> str:
    val = str(raw_val or "").strip()
    if not val or val.lower() in {"none", "n/a", "null"}:
        return ""
    lower_val = val.lower()
    lower_ctx = context_text.lower()
    if ("select " in lower_val and " from " in lower_val and "select " not in lower_ctx) or (
        "print(" in lower_val and "print(" not in lower_ctx
    ):
        return ""
    return val


_CONCEPT_SIGNAL_WORDS = (
    "stands for",
    "is called",
    "means ",
    "defined as",
    "definition",
    "for example",
    "place value",
    "indian place",
    "ten thousand",
    "thousand",
    "hundred",
    "nearest",
    "round",
    "compare",
    "ascending",
    "descending",
    "expanded",
    "pattern",
    "sequence",
    "formula",
    "theorem",
    "equation",
    "rule",
    "method",
    "strategy",
    "difference",
    "unit",
    "kilometre",
    "metre",
    "km",
    "process",
    "property",
    "properties",
    "classification",
    "types of",
    "syntax",
)

_WARMUP_STORY_PHRASES = (
    "when was the last time",
    "ask the elders",
    "to pass time",
    "fearing punishment",
    "thief stole",
    "your majesty",
    "human beings have always been",
    "far fewer vehicles",
    "play with your friends",
    "share your thoughts in class",
    "circle the numbers",
    "write 5 numbers",
    "fill in the blanks",
)

_MINDMAP_PLACEHOLDER_RE = re.compile(
    r"^(?:\.{2,}|branch\s*\d*|sub-?(?:concept|node|topic)\s*\d*[a-z]?|topic\s*\d*|placeholder|concept branch|key subconcept)$",
    re.IGNORECASE,
)


def _extract_raw_mindmap_root(parsed: dict[str, Any], default_title: str) -> dict[str, Any] | None:
    """Support nested {'root': {...}}, sibling {'root': {...}, 'children': [...]}, and flat {'branches': [...]} outputs."""
    if not isinstance(parsed, dict):
        return None
    raw_branches = parsed.get("children") or parsed.get("branches") or parsed.get("subtopics")
    raw_root_obj = parsed.get("root")
    if isinstance(raw_root_obj, dict):
        root_copy = dict(raw_root_obj)
        if not (root_copy.get("children") or root_copy.get("subtopics") or root_copy.get("branches")) and isinstance(
            raw_branches, list
        ):
            root_copy["children"] = raw_branches
        return root_copy
    if isinstance(raw_branches, list) and raw_branches:
        title_txt = re.sub(r"\s+", " ", str(parsed.get("title") or parsed.get("root_label") or default_title)).strip()
        summary_txt = re.sub(r"\s+", " ", str(parsed.get("root_summary") or parsed.get("overview") or "")).strip()
        return {
            "label": title_txt or default_title,
            "summary": summary_txt,
            "page_number": parsed.get("page_number"),
            "children": raw_branches,
        }
    if "children" in parsed or "subtopics" in parsed:
        return parsed
    return None


def _compact_chunk_text(text: str, max_len: int = 380) -> str:
    """Merge multi-line PDF table cells into compact lines while preserving instructional text."""
    lines = [re.sub(r"_{3,}", "___", ln).strip() for ln in (text or "").splitlines() if ln.strip()]
    merged: list[str] = []
    short_buf: list[str] = []
    for ln in lines:
        is_short_cell = len(ln) <= 14 or bool(re.fullmatch(r"[\d,.\-+*/=<>₹()%:\s]+", ln))
        if is_short_cell:
            short_buf.append(ln)
            if len(" ".join(short_buf)) >= 72:
                merged.append(" ".join(short_buf))
                short_buf = []
        else:
            if short_buf:
                merged.append(" ".join(short_buf))
                short_buf = []
            merged.append(ln)
    if short_buf:
        merged.append(" ".join(short_buf))
    out = re.sub(r"\s+", " ", " | ".join(merged)).strip()
    if len(out) > max_len:
        cut = out[:max_len].rsplit(" ", 1)[0].strip()
        out = cut or out[:max_len]
    return out


def _concept_density_score(text: str, chunk_idx: int) -> float:
    """Score a textbook chunk by instructional/conceptual density vs warm-up stories or bare drills."""
    lower = text.lower()
    words = re.findall(r"[A-Za-z\u0900-\u0dff]{2,}", text)
    if len(words) < 12:
        return -10.0
    pos = sum(2.5 for kw in _CONCEPT_SIGNAL_WORDS if kw in lower)
    neg = sum(3.0 for kw in _WARMUP_STORY_PHRASES if kw in lower)
    if "=" in text or "×" in text or "+" in text:
        pos += 2.0
    if "you?" in lower or "where did you" in lower or "how did you" in lower:
        neg += 4.0
    if chunk_idx == 0 and "?" in text[:220]:
        neg += 4.0
    alpha_ratio = min(1.0, len(words) / 45.0)
    return pos + alpha_ratio * 2.0 - neg


def _select_study_chunks(
    filename: str,
    topic: str = "",
    max_chunks: int = 6,
    max_chars: int = 3400,
    randomize_sampling: bool = False,
    prefer_concepts: bool = False,
) -> list[dict[str, Any]]:
    filename_clean = (filename or "").strip()
    if not filename_clean:
        raise ValueError("Please select an uploaded textbook PDF.")
    topic_clean = (topic or "").strip()
    if topic_clean:
        raw_chunks = retrieve_relevant_chunks(topic_clean, filename=filename_clean, top_k=max(max_chunks, 8))
        prose_chunks = [c for c in raw_chunks if not _is_digit_table_chunk(c["text"])]
        if len(prose_chunks) >= max(2, max_chunks // 2):
            chunks = prose_chunks[:max_chunks]
        else:
            seen_ids = {id(c) for c in prose_chunks}
            chunks = [*prose_chunks, *(c for c in raw_chunks if id(c) not in seen_ids)][:max_chunks]
    else:
        all_chunks = get_book_chunks(filename_clean)
        content_chunks = [c for c in all_chunks if not _is_front_matter(c["text"])]
        pool = content_chunks if len(content_chunks) >= 2 else all_chunks
        if len(pool) <= max_chunks:
            chunks = list(pool)
        elif prefer_concepts:
            scored: list[tuple[int, float, dict[str, Any]]] = []
            for idx, ch in enumerate(pool):
                comp = _compact_chunk_text(ch["text"], max_len=380)
                sc = _concept_density_score(comp, idx)
                scored.append((idx, sc, {**ch, "text": comp}))
            valid = [item for item in scored if item[1] > -5.0] or scored
            if len(valid) <= max_chunks:
                chunks = [item[2] for item in valid]
            else:
                picked: list[tuple[int, float, dict[str, Any]]] = []
                used_indices: set[int] = set()
                used_pages: set[int] = set()
                spans = min(3, max_chunks)
                for sp in range(spans):
                    lo = int(sp * len(valid) / spans)
                    hi = max(lo + 1, int((sp + 1) * len(valid) / spans))
                    span_cands = sorted(valid[lo:hi], key=lambda x: (-x[1], x[0]))
                    chosen = next(
                        (cand for cand in span_cands if cand[2]["page_number"] not in used_pages),
                        span_cands[0],
                    )
                    picked.append(chosen)
                    used_indices.add(chosen[0])
                    used_pages.add(chosen[2]["page_number"])
                remaining_cands = sorted(
                    (cand for cand in valid if cand[0] not in used_indices),
                    key=lambda x: (-x[1], x[0]),
                )
                for cand in remaining_cands:
                    if len(picked) >= max_chunks:
                        break
                    if cand[2]["page_number"] not in used_pages:
                        picked.append(cand)
                        used_indices.add(cand[0])
                        used_pages.add(cand[2]["page_number"])
                for cand in remaining_cands:
                    if len(picked) >= max_chunks:
                        break
                    if cand[0] not in used_indices:
                        picked.append(cand)
                        used_indices.add(cand[0])
                picked.sort(key=lambda x: x[0])
                chunks = [item[2] for item in picked]
        else:
            prose_pool = [c for c in pool if not _is_digit_table_chunk(c["text"])]
            if len(prose_pool) >= max(2, min(max_chunks, len(pool) // 2)):
                pool = prose_pool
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
            continue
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


_META_NON_ANSWER_MARKERS = (
    "not answered in the text",
    "not mentioned in the text",
    "not provided in the text",
    "not given in the text",
    "cannot be determined",
    "does not specify",
    "does not mention",
    "not stated in the text",
)


def _has_meta_non_answer(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _META_NON_ANSWER_MARKERS)


def _is_bad_flashcard_text(front: str, back: str) -> bool:
    if len(front) < 8 or len(back) < 6:
        return True
    combined = f"{front} {back}".lower()
    if "_____" in combined or "complete the sentence" in combined or "fill in the blank" in combined:
        return True
    if _has_meta_non_answer(combined):
        return True
    if front.endswith((",", ";", ":")):
        return True
    if front.rstrip("?.! ").lower() == back.rstrip("?.! ").lower():
        return True
    nums = [n.replace(",", "") for n in re.findall(r"\d[\d,]*", back)]
    if len(nums) >= 2 and len(set(nums)) == 1 and "equal" in back.lower() and len(back.split()) <= 8:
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
            max_chunks=min(5, max(4, req.count)),
            max_chars=2400,
            randomize_sampling=not bool(req.topic.strip()),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found for flashcards.")

    context_text = _format_context(chunks)
    prompt_lang, should_localize = _resolve_study_prompt_language(language, context_text)
    system_prompt = "\n".join(
        [
            "You are an expert school teacher creating high-quality revision flashcards from textbook content.",
            _grade_guidance(prof.grade),
            f"Write all flashcards in {prompt_lang}.",
            "STRICT QUALITY RULES:",
            "- Use ONLY facts, concepts, definitions, or solved examples that HAVE a definite answer in the textbook (NEVER copy unanswered classroom discussion/homework prompts or write 'not answered in the text').",
            "- 'front' must be a clear, specific question or concept prompt (never fill-in-the-blank '_____').",
            "- 'back' must be a complete, concise 1-2 sentence answer stating the actual fact/value/explanation from the text (no trivial equalities like '10,000 is equal to 10,000').",
            "- Verify every number, digit, and place value carefully against the text.",
            "- Vary card_type across Definition, Concept, Fact, and Relationship.",
            "- Include the integer page_number from the [Page N] marker. Return ONLY valid JSON.",
        ]
    )

    seen_fronts: set[str] = set()
    seen_token_sets: list[set[str]] = []
    cards: list[dict[str, Any]] = []

    for attempt in range(2):
        needed = req.count - len(cards)
        if needed <= 0:
            break
        ask_count = min(needed + 1, 8)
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
                response_format="json",
                num_predict=min(1000, 180 + ask_count * 145),
                temperature=0.2 if attempt == 0 else 0.4,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            if not cards:
                raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc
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
            if attempt == 0 and prompt_lang.lower() == "english" and not _is_grounded_in_chunks(f"{front} {back}", chunks, min_ratio=0.14):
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

    pages_used = sorted({c["page"] for c in cards})
    result: dict[str, Any] = {
        "cards": cards,
        "notice": f"Generated {len(cards)} textbook-grounded flashcards from pages {', '.join(map(str, pages_used))}.",
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }
    if should_localize:
        result = await localize_study_result(result, language)
        for card in result["cards"]:
            card["cardKey"] = make_card_key(req.filename, card["front"], card["back"])

    enroll_flashcards(result["cards"], source_book=req.filename)
    return result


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
        if _has_meta_non_answer(f"{q_text} {correct_answer} {' '.join(wrong_options)} {explanation}"):
            continue
        if len(correct_answer) >= 10 and correct_answer.lower() in q_text.lower():
            continue

        all_lower = {correct_answer.lower(), *(w.lower() for w in wrong_options)}
        norm_opts = [
            re.sub(r"(?<=\d),(?=\d)", "", opt.lower()).rstrip(".,;: ").strip()
            for opt in (correct_answer, *wrong_options)
        ]
        if ("true" in all_lower and "false" in all_lower) or ("yes" in all_lower and "no" in all_lower):
            continue
        if q_text.lower().startswith(("does ", "is ", "are ", "can ", "do ")) and any(
            opt.lower().startswith(("yes", "no", "true", "false")) for opt in all_lower
        ):
            continue
        if len(set(norm_opts)) != 4:
            continue
        pure_nums = {o for o in norm_opts if o.replace(".", "", 1).isdigit()}
        if any(
            any(other != num and (other.startswith(f"{num} ") or other.endswith(f" {num}")) for other in norm_opts)
            for num in pure_nums
        ):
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
            max_chunks=max(4, min(5, req.count + 1)),
            max_chars=2500,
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
    prompt_lang, should_localize = _resolve_study_prompt_language(language, context_text)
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
            f"Write all questions, options, and explanations in {prompt_lang}.",
            "STRICT QUIZ QUALITY RULES:",
            "- Base every question strictly on facts, rules, or solved examples whose answer IS clearly given in TEXTBOOK CONTENT (NEVER ask unanswered classroom prompts or write 'not answered in the text').",
            "- Double-check all numbers, arithmetic, and place values against the text so there is only 1 right option (never repeat the same number with/without a unit).",
            "- Ask varied, meaningful Wh-/How/What/Why questions (never True/False, Yes/No, or fill-in-the-blank).",
            "- Never give away the answer in the question wording.",
            "- Give 1 clearly correct_answer, 3 distinct plausible wrong_options, a crisp 1-sentence explanation, and integer page_number.",
            "- Return ONLY valid JSON.",
        ]
    )

    questions: list[dict[str, Any]] = []
    seen_token_sets: list[set[str]] = []

    for attempt in range(2):
        needed = req.count - len(questions)
        if needed <= 0:
            break

        avoid_items = excluded_prompt_list + [q["question"] for q in questions]
        avoid_block = ""
        if avoid_items:
            avoid_lines = "\n".join(f"- {q}" for q in avoid_items[:12])
            avoid_block = f"\nAvoid repeating:\n{avoid_lines}\n"

        topic_instruction = f" specifically on '{topic_clean}'" if topic_clean else ""
        request_count = min(needed + 1, 8)
        retry_hint = " CRITICAL: Emit strict valid JSON and avoid any previously rejected questions." if attempt > 0 else ""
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
                response_format="json",
                num_predict=min(1150, 200 + request_count * 155),
                temperature=0.2 if attempt == 0 else 0.45,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            if not questions:
                raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc
            break

        batch = _parse_quiz_candidates(
            raw=raw,
            filename=req.filename,
            chunks=chunks,
            seen_token_sets=seen_token_sets,
            excluded_token_sets=excluded_token_sets,
            max_needed=needed,
            existing_count=len(questions),
            check_grounding=(attempt == 0 and prompt_lang.lower() == "english"),
        )
        questions.extend(batch)

    if not questions:
        raise HTTPException(
            status_code=502,
            detail="Could not generate fresh quiz questions from this section. Try another topic or generate again.",
        )

    pages_used = sorted({q["page"] for q in questions})
    result: dict[str, Any] = {
        "questions": questions,
        "topic": topic_clean,
        "notice": f"Generated {len(questions)} fresh textbook-grounded quiz questions from pages {', '.join(map(str, pages_used))}.",
        "sources": [{"filename": req.filename, "pages": pages_used}],
    }
    if should_localize:
        result = await localize_study_result(result, language)

    _save_recent_quiz_questions(req.filename, topic_clean, [q["question"] for q in result["questions"]])
    return result


@router.post("/api/study/summary")
async def generate_summary(req: StudyGenerateRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    summary_type = "key_points" if req.summaryType == "key_points" else "chapter"

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=req.topic,
            max_chunks=6,
            max_chars=2600,
            prefer_concepts=True,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found to summarize.")

    context_text = _format_context(chunks)
    prompt_lang, should_localize = _resolve_study_prompt_language(language, context_text)
    mode_instruction = (
        "Create concise KEY-POINT STUDY NOTES covering every important topic, rule, definition, and concrete example in the excerpts."
        if summary_type == "key_points"
        else "Create concise, structured CHAPTER STUDY NOTES with an overview, topic-by-topic sections (including explanations and a concrete example or formula only when shown in the text), key points, and important definitions."
    )

    system_prompt = "\n".join(
        [
            "You are an expert school teacher creating comprehensive, high-value study notes from textbook content.",
            _grade_guidance(prof.grade),
            f"Write the entire summary in {prompt_lang}.",
            "STRICT SUMMARY RULES:",
            mode_instruction,
            "- Cover the core academic concepts, rules, definitions, methods, and worked examples present in the excerpts (ignore story warm-up questions or introductory trivia unless no other content exists).",
            "- Never invent unrelated code or outside facts.",
            "- Cite the integer page_number from the [Page N] marker on every section, key point, and definition.",
            "- Return ONLY valid JSON.",
        ]
    )

    title = req.topic.strip() or req.filename
    overview = ""
    sections: list[dict[str, Any]] = []
    key_points: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []

    for attempt in range(2):
        retry_hint = " CRITICAL: Return valid JSON matching every required key." if attempt > 0 else ""
        user_prompt = (
            f"Create concise study notes summarizing '{req.filename}'"
            + (f" focusing on '{req.topic}'" if req.topic.strip() else "")
            + f". {_grade_short_reminder(prof.grade)}{retry_hint}\n"
            + 'Schema: {"title":"...","overview":"...","sections":[{"heading":"...","explanation":"...","example_or_syntax":"...","page_number":1}],"key_points":[{"point":"...","page_number":1}],"definitions_and_examples":[{"term":"...","explanation":"...","page_number":1}]}.\n'
            + "Include 2-3 concise sections (give a concrete textbook example or formula in example_or_syntax ONLY if explicitly shown in the excerpts, otherwise \"\"), 3-4 crisp key_points, and 2-3 definitions_and_examples.\n\n"
            + context_text
        )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format="json",
                num_predict=900,
                temperature=0.2 if attempt == 0 else 0.35,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc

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
            example_or_syntax = _clean_example_or_syntax(item.get("example_or_syntax", ""), context_text)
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
    result: dict[str, Any] = {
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
    if should_localize:
        result = await localize_study_result(result, language)
    return result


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
    if not label or _MINDMAP_PLACEHOLDER_RE.match(label):
        return None
    if len(label) > 72:
        label = label[:69].rstrip(" ,;:-") + "…"

    summary = re.sub(r"\s+", " ", str(raw_node.get("summary") or raw_node.get("description") or "")).strip()
    if _MINDMAP_PLACEHOLDER_RE.match(summary):
        summary = ""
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
                max_chunks=6,
                max_chars=2600,
                prefer_concepts=True,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not chunks:
            raise HTTPException(status_code=422, detail="No readable textbook content found for a mind map.")

    map_subject = topic_clean or (filename_clean.rsplit(".", 1)[0] if filename_clean else "Study Topic")
    context_text = _format_context(chunks) if chunks else ""
    prompt_lang, should_localize = _resolve_study_prompt_language(language, context_text or topic_clean)

    source_rule = (
        "- Use ONLY academic concepts, rules, formulas, definitions, methods, and skills taught in the TEXTBOOK EXCERPTS. Set integer page_number from [Page N].\n"
        if chunks
        else "- Cover the essential subject concepts accurately for this student's class level. Set page_number to 0.\n"
    )
    system_prompt = "\n".join(
        [
            "You are an expert subject teacher creating a concept-focused study mind map.",
            _grade_guidance(prof.grade),
            f"CRITICAL LANGUAGE RULE: Write ALL titles, node labels, and summaries strictly in clear, natural {prompt_lang}.",
            "STRICT CONCEPT EXTRACTION RULES:",
            "- Extract ONLY the actual academic subject concepts, definitions, rules, methods, and problem-solving skills taught across ALL pages shown (e.g., for Maths: Place Value, Ten Thousands, Comparing Numbers, Rounding Off Numbers, Expanded Form, Distance Units; for Science/History: core concepts, processes, laws, events).",
            "- IGNORE chapter story hooks, introductory warm-up questions, characters, or vague chapter-title phrasing (NEVER create vague nodes like 'Why do we travel?', 'How much do we travel?', 'What is travel?', or 'Story introduction').",
            "- Create 1 central subject root node naming the main topic taught, 3 to 4 distinct concept branches drawn across the different [Page N] excerpts, and 2 concise sub-nodes under each branch.",
            "- Keep each label short and scannable (2 to 5 words) using real textbook concept names (never placeholders).",
            "- Give every node a concise 1-sentence concept summary adapted to the student's Class.",
            source_rule.rstrip(),
            "- Return ONLY valid JSON.",
        ]
    )

    normalized_root: dict[str, Any] | None = None
    fallback_root: dict[str, Any] | None = None
    map_title = map_subject
    fallback_title = map_subject

    for attempt in range(2):
        retry_hint = (
            " CRITICAL: Include at least 3 distinct academic concept branches across multiple pages (with 2 sub-nodes per branch), ignoring story/warm-up text."
            if attempt > 0
            else ""
        )
        if chunks:
            user_prompt = (
                f"Create a 3-level concept mind map covering the key subject concepts taught across all excerpts of '{filename_clean}'"
                + (f" on '{topic_clean}'" if topic_clean else "")
                + f". {_grade_short_reminder(prof.grade)}{retry_hint}\n"
                + 'Include 3-4 concept branches (each with 2 subtopics). Return JSON: {"title":"...","root_summary":"...","branches":[{"label":"...","summary":"...","page_number":1,"subtopics":[{"label":"...","summary":"...","page_number":1}]}]}.\n\n'
                + context_text
            )
        else:
            user_prompt = (
                f"Create a clear interactive 3-level concept mind map for school students on the topic: '{topic_clean}'. "
                f"{_grade_short_reminder(prof.grade)}{retry_hint}\n"
                + 'Include 3-4 concept branches (each with 2 subtopics). Return JSON: {"title":"...","root_summary":"...","branches":[{"label":"...","summary":"...","page_number":0,"subtopics":[{"label":"...","summary":"...","page_number":0}]}]}.'
            )

        try:
            raw = await call_ollama_chat(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                model=prof.model,
                response_format="json",
                num_predict=1050,
                temperature=0.2 if attempt == 0 else 0.4,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc

        parsed = _parse_json_dict(raw)
        if not parsed:
            continue

        raw_root = _extract_raw_mindmap_root(parsed, map_subject)
        candidate_root = _normalize_mindmap_node(
            raw_root,
            node_id="root",
            depth=0,
            filename=filename_clean,
            chunks=chunks,
        )
        branch_list = candidate_root.get("children") or [] if candidate_root else []
        subnode_branches = sum(1 for br in branch_list if br.get("children"))
        if candidate_root and len(branch_list) >= 3 and subnode_branches >= 2:
            normalized_root = candidate_root
            map_title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or candidate_root["label"]
            break
        if candidate_root and len(branch_list) >= 2 and (
            fallback_root is None
            or len(branch_list) + subnode_branches
            > len(fallback_root.get("children") or []) + sum(1 for br in (fallback_root.get("children") or []) if br.get("children"))
        ):
            fallback_root = candidate_root
            fallback_title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or candidate_root["label"]
        elif candidate_root and len(branch_list) >= 1 and fallback_root is None:
            fallback_root = candidate_root
            fallback_title = re.sub(r"\s+", " ", str(parsed.get("title", ""))).strip() or candidate_root["label"]

    if not normalized_root and fallback_root:
        normalized_root = fallback_root
        map_title = fallback_title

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

    result: dict[str, Any] = {
        "title": map_title,
        "topic": topic_clean,
        "root": normalized_root,
        "pages": pages_used,
        "source_reference": source_ref,
        "notice": notice,
        "sources": [{"filename": filename_clean, "pages": pages_used}] if filename_clean else [],
    }
    if should_localize:
        result = await localize_study_result(result, language)
    return result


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

    node_context = _format_context(chunks) if chunks else f"{node_label} {req.nodeSummary}"
    prompt_lang, should_localize = _resolve_study_prompt_language(language, node_context)
    system_prompt = "\n".join(
        [
            "You are Vidhya, a warm and clear school tutor explaining one node of a study mind map.",
            _grade_guidance(prof.grade),
            f"Write your entire explanation and example strictly in natural, clear {prompt_lang}.",
            (
                "Explain strictly from the TEXTBOOK EXCERPTS without inventing outside facts."
                if chunks
                else "Give a clear, accurate school-level explanation adapted to the student's Class."
            ),
            "Return ONLY valid JSON: {\"explanation\":\"...\",\"example\":\"...\"}.",
        ]
    )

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
                response_format="json" if attempt == 0 else None,
                num_predict=450,
                temperature=0.2 if attempt == 0 else 0.35,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc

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

    result: dict[str, Any] = {
        "nodeLabel": node_label,
        "explanation": explanation,
        "example": example,
        "page": page_num,
        "source_reference": f"{filename_clean}, Page {page_num}" if filename_clean and page_num else "",
    }
    if should_localize:
        result = await localize_study_result(result, language)
    return result


@router.post("/api/study/exam-revision")
async def generate_exam_revision(req: ExamRevisionRequest):
    prof = req.profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    topic_clean = (req.topic or "").strip()

    try:
        chunks = _select_study_chunks(
            req.filename,
            topic=topic_clean,
            max_chunks=5,
            max_chars=2500,
            randomize_sampling=not bool(topic_clean),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not chunks:
        raise HTTPException(status_code=422, detail="No readable textbook content found for exam revision.")

    context_text = _format_context(chunks)
    prompt_lang, should_localize = _resolve_study_prompt_language(language, context_text)

    # Pass 1: Exam Key Points + Likely Subjective Questions (short/long answer with marks & model answers).
    pack_system = "\n".join(
        [
            "You are an experienced school board teacher preparing a focused Exam Revision Pack.",
            _grade_guidance(prof.grade),
            f"CRITICAL LANGUAGE RULE: Write ALL key points, exam questions, and model answers strictly in natural, clear {prompt_lang}.",
            "STRICT RULES:",
            "- Use ONLY facts and concepts with definite answers in TEXTBOOK EXCERPTS (no unanswered student discussion prompts).",
            "- For every key_point and likely_question, provide the exact integer page_number from [Page N].",
            "- Create 3-4 high-yield key_points for last-minute revision.",
            "- Create 2-3 likely_questions that teachers commonly ask in school exams (Short Answer / Conceptual / Long Answer) with crisp, full-mark model_answer text.",
            "- Return ONLY valid JSON.",
        ]
    )

    pack_title = topic_clean or req.filename
    key_points: list[dict[str, Any]] = []
    likely_questions: list[dict[str, Any]] = []

    for attempt in range(2):
        retry_hint = " CRITICAL: Return valid JSON matching every required key." if attempt > 0 else ""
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
                response_format="json",
                num_predict=800,
                temperature=0.2 if attempt == 0 else 0.35,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc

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
            f"Write all questions, options, and explanations in {prompt_lang}.",
            "- Base every MCQ strictly on facts/rules whose answer IS given in TEXTBOOK EXCERPTS (never ask unanswered prompts or write 'not answered in the text').",
            "- Ask clear exam-worthy Wh-/How/What/Why questions (no True/False or Yes/No).",
            "- Provide 1 correct_answer, 3 distinct plausible wrong_options, a concise explanation, and integer page_number.",
            "- Return ONLY valid JSON.",
        ]
    )
    timed_test: list[dict[str, Any]] = []
    seen_mcq_tokens: list[set[str]] = []
    for attempt in range(2):
        needed = req.count - len(timed_test)
        if needed <= 0:
            break
        ask_cnt = min(needed + 1, 8)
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
                response_format="json",
                num_predict=min(1050, 180 + ask_cnt * 155),
                temperature=0.2 if attempt == 0 else 0.45,
                repeat_penalty=1.08,
                num_ctx=3072,
            )
        except Exception as exc:
            if not timed_test:
                raise HTTPException(status_code=503, detail=_study_error_detail(exc)) from exc
            break

        batch = _parse_quiz_candidates(
            raw_mcq,
            req.filename,
            chunks,
            seen_mcq_tokens,
            [],
            max_needed=needed,
            existing_count=len(timed_test),
            check_grounding=(attempt == 0 and prompt_lang.lower() == "english"),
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
    result: dict[str, Any] = {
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
    if should_localize:
        result = await localize_study_result(result, language)
    return result
