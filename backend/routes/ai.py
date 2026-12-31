import json
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..bilingual_glossary import detect_query_script, find_curriculum_hints
from ..ollama_client import (
    call_ollama_chat,
    list_local_ollama_models,
    stream_ollama_chat,
)
from ..rag import retrieve_relevant_chunks
from ..translator import LANGUAGE_META, is_nllb_available, localize_markdown_answer

router = APIRouter()


class StudentProfile(BaseModel):
    grade: int = Field(default=5, ge=1, le=12)
    language: str = "English"
    learningStyle: str = "balanced"
    customPreferences: str = ""
    model: str = ""


class ChatRequest(BaseModel):
    mode: str  # "general", "textbook", "quiz", "flashcards", "summary"
    message: str
    filename: str | None = None
    context: list[dict[str, Any]] = []
    profile: StudentProfile | None = None
    action: str = ""  # "", "simpler", "example"
    retrievalQuery: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: list = []


def _grade_guidance(grade: int) -> str:
    if grade <= 3:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (early primary, ages 6-9).\n"
            "- Use VERY simple everyday words and short, friendly sentences.\n"
            "- Use familiar examples from daily life.\n"
            "- STRICTLY AVOID unexplained technical jargon or formal named laws.\n"
            "- If the student's question uses a big word, explain it right away in plain, kid-friendly words."
        )
    if grade <= 5:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (upper primary, ages 9-11).\n"
            "- Use simple, clear explanations with short paragraphs and concrete everyday examples.\n"
            "- Introduce basic subject terms gently with plain, easy meanings right beside them."
        )
    if grade <= 7:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (middle school, ages 11-13).\n"
            "- Define key textbook concepts clearly in accessible middle-school terms.\n"
            "- Explain cause and effect step by step using an everyday or textbook example.\n"
            "- Keep explanations clear and approachable without heavy advanced laws or equations."
        )
    if grade <= 8:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (upper middle school, ages 13-14).\n"
            "- Provide solid subject detail using proper school terminology and named principles when supported by the text.\n"
            "- Give a clear definition, explain the reasoning step by step, and include a textbook example."
        )
    if grade <= 10:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (secondary school, ages 14-16).\n"
            "- Provide detailed academic explanations with accurate technical terminology, scientific definitions, and underlying principles or laws.\n"
            "- Structure the explanation clearly with logical reasoning and examples."
        )
    return (
        f"TARGET STUDENT LEVEL: Class {grade} (senior secondary, ages 16-18).\n"
        "- Provide an advanced, rigorous academic explanation using formal subject terminology, equations/formulas or derivations where supported, and real-world or analytical applications."
    )


def _grade_short_reminder(grade: int) -> str:
    if grade <= 3:
        return (
            f"Adapt strictly for a Class {grade} child: use short sentences, very simple everyday words, "
            "a familiar example, and avoid advanced technical jargon."
        )
    if grade <= 5:
        return (
            f"Adapt strictly for a Class {grade} student: use clear, simple words, basic terms explained simply, "
            "and a relatable everyday example."
        )
    if grade <= 7:
        return (
            f"Adapt strictly for a Class {grade} student: define key concepts clearly in plain middle-school words, "
            "explain how and why step by step, and include an example."
        )
    if grade <= 8:
        return (
            f"Adapt strictly for a Class {grade} student: include clear definitions, proper textbook terminology "
            "and named principles when supported, step-by-step reasoning, and an example."
        )
    if grade <= 10:
        return (
            f"Adapt strictly for a Class {grade} student: give a detailed academic explanation with precise technical terms, "
            "relevant principles/laws, and clear step-by-step reasoning."
        )
    return (
        f"Adapt strictly for a Class {grade} student: provide an advanced academic explanation with precise terminology, "
        "equations/principles where supported, and analytical depth."
    )


def _style_guidance(style: str, custom_preferences: str) -> str:
    mapping = {
        "balanced": "Give a clear, thorough, well-structured educational explanation with definition, reasoning, and an example.",
        "simple_examples": "Prioritize simple, approachable words and concrete everyday examples.",
        "step_by_step": "Organize the explanation in clear numbered or bulleted step-by-step points.",
        "exam_focused": "Highlight key definitions, important facts, principles, and exam-relevant takeaways.",
    }
    parts = [mapping.get(style, mapping["balanced"])]
    if custom_preferences and custom_preferences.strip():
        parts.append(f"Additional student preference: {custom_preferences.strip()}")
    return " ".join(parts)


_RELIABLE_ENGLISH_ONLY_NOTE = {
    "Kannada",
    "Tamil",
    "Telugu",
    "Malayalam",
}


def _resolve_response_language(pref_language: str, message: str) -> str:
    pref = (pref_language or "English").strip() or "English"
    detected = detect_query_script(message)
    if pref == "English" and detected == "Hindi":
        return "Hindi"
    if pref == "English" and detected in _RELIABLE_ENGLISH_ONLY_NOTE:
        return "English"
    return pref


def _should_localize_tutor_reply(response_language: str) -> bool:
    """Translate accurate English LLM output locally when student explicitly selected a South Indian language."""
    return (
        response_language in _RELIABLE_ENGLISH_ONLY_NOTE
        and response_language in LANGUAGE_META
        and is_nllb_available()
    )


def build_system_prompt(mode: str, profile: StudentProfile | None, response_language: str | None = None) -> str:
    prof = profile or StudentProfile()
    language = (response_language or prof.language or "English").strip() or "English"
    lines = [
        "You are Vidhya, a knowledgeable, careful, and encouraging offline AI tutor for school students.",
        _grade_guidance(prof.grade),
        "CRITICAL RULE: Always adapt your explanation to the student's selected Class/Grade above, regardless of the grade level of the textbook.",
        _style_guidance(prof.learningStyle, prof.customPreferences),
        "FACTUAL ACCURACY RULES (STRICT):",
        "- Never invent, guess, or fabricate scientific names, definitions, formulas, or numbers.",
        "- Verify every math statement and list carefully before writing: 1 is NOT a prime number (the smallest prime is 2), and primality is about exact division/factors — never confuse addition with factors.",
        "- When a student asks to list numbers or items in a range (such as prime numbers from 1 to 100), always give the COMPLETE accurate list for the full range before adding a brief explanation.",
        "- Do not repeat the same label or sentence multiple times.",
    ]
    if _should_localize_tutor_reply(language) and mode in {"general", "textbook"}:
        lines.append(
            "LANGUAGE CLARITY RULE: Write accurate explanations in simple, clear English prose (do NOT sprinkle non-English parenthetical words; the response will be translated accurately after generation)."
        )
    elif language in _RELIABLE_ENGLISH_ONLY_NOTE and mode in {"general", "textbook"}:
        lines.append(
            f"LANGUAGE CLARITY RULE: Write accurate explanations primarily in simple, clear English with standard subject terms (small offline models lose factual accuracy when translating technical topics purely into {language}); only add a short {language} word or phrase in parentheses if clearly known."
        )
    else:
        lines.append(f"Always write your entire response in natural, clear {language}.")
    if mode == "textbook":
        lines.extend(
            [
                "TEXTBOOK MODE RULES (STRICT):",
                "1. Ground every fact strictly in the provided TEXTBOOK EXCERPTS. Never invent outside facts or equations not supported by the excerpts.",
                "2. Cite the exact book name and page number from the excerpt header in your explanation, e.g., (Book: <filename>, Page <number>).",
                "3. Give a complete, helpful explanation (definition, why/how it happens step by step, and an example from the text) adapted to the student's Class.",
                "4. If the excerpts do not contain the answer, clearly say that the answer was not found in the selected textbook without guessing.",
            ]
        )
    elif mode in {"quiz", "flashcards"}:
        lines.append(
            "Return ONLY valid JSON matching the requested schema, with all text in the student's preferred language and grade level."
        )
    return "\n".join(lines)


def _format_chunks_for_prompt(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[Book: {chunk['filename']}, Page {chunk['page_number']}]\n{chunk['text']}"
        for chunk in chunks
    )


def _has_sufficient_evidence(chunks: list[dict]) -> bool:
    if not chunks:
        return False
    best = chunks[0]
    cosine_sim = float(best.get("cosine_similarity", 0.0))
    kw_overlap = int(best.get("keyword_overlap", 0))
    # Support both MiniLM (~0.28+) and multilingual-e5 (~0.70+ cross-lingual / ~0.76+ monolingual)
    model_id = str(best.get("embedding_model", "")).lower()
    if "e5" in model_id:
        return cosine_sim >= 0.72 or (kw_overlap >= 1 and cosine_sim >= 0.65)
    return cosine_sim >= 0.28 or (kw_overlap >= 1 and cosine_sim >= 0.20)


def _select_diverse_chunks(chunks: list[dict], limit: int = 4) -> list[dict]:
    """Keep top relevant chunks without dropping consecutive explanatory chunks on the same page."""
    if not chunks:
        return []
    best_score = chunks[0]["score"]
    min_keep_score = max(0.45, best_score * 0.62)

    relevant = [c for c in chunks if c["score"] >= min_keep_score]
    if not relevant:
        relevant = chunks[:limit]

    selected: list[dict] = []
    page_counts: dict[tuple[str, int], int] = {}
    for chunk in relevant:
        key = (chunk["filename"], chunk["page_number"])
        if page_counts.get(key, 0) >= 3 and len(relevant) > limit:
            continue
        selected.append(chunk)
        page_counts[key] = page_counts.get(key, 0) + 1
        if len(selected) >= limit:
            break
    return selected or chunks[:limit]


def _build_history_messages(context: list[dict[str, Any]], max_turns: int = 6) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for item in (context or [])[-max_turns:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content[:1200]})
    return history


def _format_source_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "filename": chunk["filename"],
            "page": int(chunk["page_number"]),
            "score": chunk["score"],
            "snippet": chunk["text"][:280],
        }
        for chunk in chunks
    ]


def _action_guidance(action: str, grade: int, language: str) -> str:
    act = (action or "").strip().lower()
    if act == "simpler":
        return (
            f"\nACTION REQUESTED: EXPLAIN SIMPLER.\n"
            f"- Rewrite the previous explanation in MUCH simpler everyday words suitable for a Class {grade} student.\n"
            "- Use short, friendly sentences and clear bullet points.\n"
            "- Explain or replace any technical words in plain language.\n"
            f"- Keep the reply in {language}."
        )
    if act == "example":
        return (
            f"\nACTION REQUESTED: GIVE AN EXAMPLE.\n"
            f"- Give 1 or 2 concrete, easy-to-picture real-life or textbook-grounded examples for a Class {grade} student.\n"
            "- Walk through the example step by step so the idea clicks right away.\n"
            f"- Keep the reply in {language}."
        )
    return ""


def _resolve_retrieval_query(req: ChatRequest) -> str:
    explicit = (req.retrievalQuery or "").strip()
    if explicit:
        return explicit
    msg = (req.message or "").strip()
    if (req.action or "").strip():
        prior_users = [
            str(m.get("content") or "").strip()
            for m in (req.context or [])
            if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content") or "").strip()
        ]
        if prior_users:
            return f"{prior_users[-1]} {msg}".strip()
    return msg


def _prepare_chat_turn(req: ChatRequest) -> tuple[list[dict[str, str]], list[dict[str, Any]], str | None]:
    prof = req.profile or StudentProfile()
    response_language = _resolve_response_language(prof.language, f"{req.message} {req.retrievalQuery}")
    system_prompt = build_system_prompt(req.mode, prof, response_language=response_language)
    user_content = req.message
    sources: list[dict[str, Any]] = []
    action_note = _action_guidance(req.action, prof.grade, response_language)
    concept_hints = find_curriculum_hints(f"{req.message} {req.retrievalQuery}")
    hint_block = (
        "\n\nCURRICULUM CONCEPT REFERENCE (use verbatim facts accurately):\n- " + "\n- ".join(concept_hints)
        if concept_hints
        else ""
    )

    if req.mode == "general":
        user_content = (
            f"STUDENT QUESTION: {req.message}{hint_block}\n\n"
            f"{_grade_short_reminder(prof.grade)} "
            + (
                action_note
                if action_note
                else (
                    f"Directly answer the student's full question accurately in {response_language} (include the complete list or exact answer if requested, plus a brief accurate explanation)."
                )
            )
        )
    elif req.mode == "textbook":
        target_file = req.filename if req.filename and req.filename != "all" else None
        retrieval_q = _resolve_retrieval_query(req)
        try:
            raw_chunks = retrieve_relevant_chunks(retrieval_q, filename=target_file, top_k=6)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not _has_sufficient_evidence(raw_chunks):
            book_label = target_file or "the uploaded textbooks"
            not_found = (
                f"I could not find information about that in {book_label}. "
                "Please ask about a topic covered in the textbook, or switch to General Tutor mode."
            )
            return [], [], not_found

        chunks = _select_diverse_chunks(raw_chunks, limit=4)
        context_block = _format_chunks_for_prompt(chunks)
        user_content = (
            f"TEXTBOOK EXCERPTS:\n{context_block}{hint_block}\n\n"
            f"STUDENT QUESTION: {req.message}\n\n"
            f"{_grade_short_reminder(prof.grade)} "
            + (
                action_note
                if action_note
                else "Answer thoroughly using ONLY facts from the TEXTBOOK EXCERPTS above, explaining the concept clearly with step-by-step reasoning and citing the exact book name and page number(s)."
            )
        )
        if action_note:
            user_content += " Use facts from TEXTBOOK EXCERPTS above and keep book and page citations."
        sources = _format_source_citations(chunks)

    history = _build_history_messages(req.context)
    messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": user_content}]
    return messages, sources, None


def _append_missing_citation_line(answer: str, sources: list[dict[str, Any]]) -> str:
    if not answer or not sources:
        return answer
    # Ensure textbook replies always show at least one explicit book + page citation in text too.
    has_page_mention = any(f"page {s['page']}" in answer.lower() or f"पृष्ठ {s['page']}" in answer for s in sources)
    if has_page_mention:
        return answer
    refs = "; ".join(
        f"{s['filename']}, Page {s['page']}"
        for s in sources[:3]
    )
    return f"{answer.rstrip()}\n\nSources: {refs}"


@router.get("/api/ai/models")
async def list_ai_models():
    return await list_local_ollama_models()


@router.post("/api/ai/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    prof = req.profile or StudentProfile()
    response_language = _resolve_response_language(prof.language, f"{req.message} {req.retrievalQuery}")
    localize_reply = _should_localize_tutor_reply(response_language)
    messages, sources, short_circuit = _prepare_chat_turn(req)
    if short_circuit is not None:
        final_short = await localize_markdown_answer(short_circuit, response_language) if localize_reply else short_circuit
        return ChatResponse(answer=final_short, sources=[])

    try:
        answer = await call_ollama_chat(
            messages,
            model=prof.model,
            num_predict=700 if req.mode in {"general", "textbook"} else 900,
            temperature=0.15 if req.mode == "textbook" else 0.2,
            repeat_penalty=1.08,
            num_ctx=4096,
        )
        if not answer:
            answer = "[No response]"
        if req.mode == "textbook":
            answer = _append_missing_citation_line(answer, sources)
        if localize_reply and answer != "[No response]":
            answer = await localize_markdown_answer(answer, response_language)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Local AI model error: {exc}. Ensure Ollama is running locally.",
        ) from exc

    return ChatResponse(answer=answer, sources=sources)


@router.post("/api/ai/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    prof = req.profile or StudentProfile()
    response_language = _resolve_response_language(prof.language, f"{req.message} {req.retrievalQuery}")
    localize_reply = _should_localize_tutor_reply(response_language)
    messages, sources, short_circuit = _prepare_chat_turn(req)

    async def event_stream():
        if short_circuit is not None:
            final_short = await localize_markdown_answer(short_circuit, response_language) if localize_reply else short_circuit
            yield json.dumps({"type": "sources", "sources": []}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "delta", "delta": final_short}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "answer": final_short, "sources": []}, ensure_ascii=False) + "\n"
            return

        yield json.dumps({"type": "sources", "sources": sources}, ensure_ascii=False) + "\n"
        chunks: list[str] = []
        try:
            async for delta in stream_ollama_chat(
                messages,
                model=prof.model,
                num_predict=700 if req.mode in {"general", "textbook"} else 900,
                temperature=0.15 if req.mode == "textbook" else 0.2,
                repeat_penalty=1.08,
                num_ctx=4096,
            ):
                chunks.append(delta)
                if not localize_reply:
                    yield json.dumps({"type": "delta", "delta": delta}, ensure_ascii=False) + "\n"

            full_answer = "".join(chunks).strip()
            if req.mode == "textbook" and full_answer:
                final_with_cite = _append_missing_citation_line(full_answer, sources)
                if not localize_reply and len(final_with_cite) > len(full_answer):
                    extra = final_with_cite[len(full_answer) :]
                    yield json.dumps({"type": "delta", "delta": extra}, ensure_ascii=False) + "\n"
                full_answer = final_with_cite
            if localize_reply and full_answer:
                full_answer = await localize_markdown_answer(full_answer, response_language)
                yield json.dumps({"type": "delta", "delta": full_answer}, ensure_ascii=False) + "\n"
            yield json.dumps(
                {"type": "done", "answer": full_answer or "[No response]", "sources": sources},
                ensure_ascii=False,
            ) + "\n"
        except Exception as exc:
            yield json.dumps(
                {"type": "error", "detail": f"Local AI model error: {exc}. Ensure Ollama is running locally."},
                ensure_ascii=False,
            ) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
