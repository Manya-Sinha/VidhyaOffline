from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..ollama_client import call_ollama_chat
from ..rag import retrieve_relevant_chunks

router = APIRouter()


class StudentProfile(BaseModel):
    grade: int = Field(default=5, ge=1, le=12)
    language: str = "English"
    learningStyle: str = "balanced"
    customPreferences: str = ""


class ChatRequest(BaseModel):
    mode: str  # "general", "textbook", "quiz", "flashcards", "summary"
    message: str
    filename: str | None = None
    context: list = []
    profile: StudentProfile | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list = []


def _grade_guidance(grade: int) -> str:
    if grade <= 3:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (early primary, ages 6-9).\n"
            "- Use VERY simple everyday words and short, friendly sentences.\n"
            "- Use familiar examples from daily life (like a toy, ball, or plastic bottle in a bucket of water).\n"
            "- STRICTLY AVOID unexplained technical jargon (do NOT use terms like 'Archimedes Principle', 'immersed', 'displaced', 'upthrust', 'density', or 'gravitational force' for Class 1-3; instead say 'push from the water', 'pull of the Earth', or 'weight').\n"
            "- If the student's question uses a big word, explain it right away in plain, kid-friendly words."
        )
    if grade <= 5:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (upper primary, ages 9-11).\n"
            "- Use simple, clear explanations with short paragraphs and concrete everyday examples.\n"
            "- Introduce basic terms (like 'upward push' or 'gravity') with plain, easy meanings."
        )
    if grade <= 7:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (middle school, ages 11-13).\n"
            "- Define 'upthrust' / 'buoyant force' and 'gravitational force' clearly in plain middle-school terms.\n"
            "- Explain step by step why the upward push vs downward pull makes an object rise or sink, using an everyday example.\n"
            "- Do NOT bring in formal named laws like Archimedes' Principle (save that for Class 8+); keep the explanation accessible for Class 6-7."
        )
    if grade <= 8:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (upper middle school, ages 13-14).\n"
            "- Provide solid scientific detail using proper school terminology ('upthrust', 'buoyant force', 'gravitational force', 'displaced liquid', and 'Archimedes' Principle' when supported by the text).\n"
            "- Give a clear definition, explain the physical reasoning step by step, and include a textbook example."
        )
    if grade <= 10:
        return (
            f"TARGET STUDENT LEVEL: Class {grade} (secondary school, ages 14-16).\n"
            "- Provide detailed academic explanations with accurate technical terminology, scientific definitions, and underlying principles or laws (such as Archimedes' Principle, fluid displacement, density, and net force).\n"
            "- Structure the explanation clearly with logical reasoning and examples."
        )
    return (
        f"TARGET STUDENT LEVEL: Class {grade} (senior secondary, ages 16-18).\n"
        "- Provide an advanced, rigorous academic explanation using formal scientific terminology, equations/formulas or derivations where supported, and real-world or analytical applications."
    )


def _grade_short_reminder(grade: int) -> str:
    if grade <= 3:
        return (
            f"Adapt strictly for a Class {grade} child: use short sentences, very simple everyday words, "
            "a familiar example, and NO advanced jargon like Archimedes' Principle, density, or displaced."
        )
    if grade <= 5:
        return (
            f"Adapt strictly for a Class {grade} student: use clear, simple words, basic terms explained simply, "
            "and a relatable everyday example."
        )
    if grade <= 7:
        return (
            f"Adapt strictly for a Class {grade} student: define upthrust/buoyant force clearly, "
            "compare upward push vs downward gravity in simple steps without mentioning Archimedes' Principle, and include an example."
        )
    if grade <= 8:
        return (
            f"Adapt strictly for a Class {grade} student: include clear definitions, proper science terms "
            "(including upthrust/buoyant force and Archimedes' Principle if in the excerpts), step-by-step reasoning, and an example."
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


def build_system_prompt(mode: str, profile: StudentProfile | None) -> str:
    prof = profile or StudentProfile()
    language = (prof.language or "English").strip() or "English"
    lines = [
        "You are Vidhya, a knowledgeable and encouraging offline AI tutor for school students.",
        _grade_guidance(prof.grade),
        "CRITICAL RULE: Always adapt your explanation to the student's selected Class/Grade above, regardless of the grade level of the textbook.",
        _style_guidance(prof.learningStyle, prof.customPreferences),
        f"Always write your entire response in {language}.",
    ]
    if mode == "textbook":
        lines.extend(
            [
                "TEXTBOOK MODE RULES (STRICT):",
                "1. Ground every fact strictly in the provided TEXTBOOK EXCERPTS. Never invent outside facts or equations not supported by the excerpts.",
                "2. Cite the exact book name and page number from the excerpt header, e.g., (Book: <filename>, Page <number>).",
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
    return best["cosine_similarity"] >= 0.28 or (
        best["keyword_overlap"] >= 1 and best["cosine_similarity"] >= 0.20
    )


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


@router.post("/api/ai/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    prof = req.profile or StudentProfile()
    system_prompt = build_system_prompt(req.mode, prof)
    user_content = req.message
    sources: list[dict] = list(req.context) if req.context else []

    if req.mode == "general":
        user_content = (
            f"STUDENT QUESTION: {req.message}\n\n"
            f"{_grade_short_reminder(prof.grade)} "
            "Provide a clear, thorough, and helpful explanation with an example."
        )
    elif req.mode == "textbook":
        target_file = req.filename if req.filename and req.filename != "all" else None
        try:
            raw_chunks = retrieve_relevant_chunks(req.message, filename=target_file, top_k=6)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not _has_sufficient_evidence(raw_chunks):
            book_label = target_file or "the uploaded textbooks"
            return ChatResponse(
                answer=(
                    f"I could not find information about that in {book_label}. "
                    "Please ask about a topic covered in the textbook, or switch to General Tutor mode."
                ),
                sources=[],
            )

        chunks = _select_diverse_chunks(raw_chunks, limit=4)
        context_block = _format_chunks_for_prompt(chunks)
        user_content = (
            f"TEXTBOOK EXCERPTS:\n{context_block}\n\n"
            f"STUDENT QUESTION: {req.message}\n\n"
            f"{_grade_short_reminder(prof.grade)} "
            "Answer thoroughly using ONLY facts from the TEXTBOOK EXCERPTS above, explaining the concept clearly "
            "with step-by-step reasoning and citing the exact book name and page number(s)."
        )
        sources = [
            {
                "filename": chunk["filename"],
                "page": chunk["page_number"],
                "score": chunk["score"],
                "snippet": chunk["text"][:220],
            }
            for chunk in chunks
        ]

    try:
        answer = await call_ollama_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            num_predict=820 if req.mode in {"general", "textbook"} else 900,
            temperature=0.3 if req.mode == "textbook" else 0.45,
            repeat_penalty=1.15,
            num_ctx=4096,
        )
        if not answer:
            answer = "[No response]"
    except Exception as e:
        print(f"Ollama request failed: {type(e).__name__}: {e}")
        answer = "[Local LLM error. Check the backend terminal for details.]"

    return ChatResponse(answer=answer, sources=sources)
