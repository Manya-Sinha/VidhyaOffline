import html
import io
import json
import re
from typing import Any

import pymupdf as fitz
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sqlmodel import delete, select

from ..db import SavedMaterial, get_session, utc_now_iso

router = APIRouter()

ALLOWED_KINDS = {"summary", "quiz", "flashcards", "tutor", "mindmap", "exam"}


class SaveMaterialRequest(BaseModel):
    kind: str
    title: str
    sourceBook: str = ""
    topic: str = ""
    data: Any


class ExportPdfRequest(BaseModel):
    kind: str
    title: str = "Study Material"
    sourceBook: str = ""
    topic: str = ""
    data: Any
    includeAnswers: bool = True


def _esc(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._")
    return (cleaned or "vidhya_study_material")[:80]


def _render_summary_html(data: Any) -> str:
    if isinstance(data, str):
        return f"<p class='body-text'>{_esc(data).replace(chr(10), '<br/>')}</p>"
    if not isinstance(data, dict):
        return "<p>No summary content.</p>"

    parts: list[str] = []
    if data.get("overview"):
        parts.append(f"<h2>Overview</h2><p class='body-text'>{_esc(data['overview'])}</p>")

    sections = data.get("sections") or []
    if sections:
        parts.append("<h2>Detailed Topic Notes</h2>")
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            page = f" <span class='badge'>(Page {_esc(sec.get('page'))})</span>" if sec.get("page") else ""
            parts.append(f"<div class='card'><p class='q-title'>{_esc(sec.get('heading', ''))}{page}</p>")
            parts.append(f"<p class='body-text'>{_esc(sec.get('explanation', ''))}</p>")
            if sec.get("example_or_syntax"):
                parts.append(
                    f"<pre style='background:#eef5f0;padding:6px;border-radius:4px;font-size:9pt;white-space:pre-wrap;'>{_esc(sec['example_or_syntax'])}</pre>"
                )
            parts.append("</div>")

    key_points = data.get("key_points") or []
    if key_points:
        parts.append("<h2>Key Points</h2><ul>")
        for kp in key_points:
            if isinstance(kp, dict):
                page = f" <span class='badge'>(Page {_esc(kp.get('page'))})</span>" if kp.get("page") else ""
                parts.append(f"<li>{_esc(kp.get('point', ''))}{page}</li>")
            else:
                parts.append(f"<li>{_esc(kp)}</li>")
        parts.append("</ul>")

    defs = data.get("definitions_and_examples") or []
    if defs:
        parts.append("<h2>Important Terms &amp; Examples</h2><ul>")
        for item in defs:
            if isinstance(item, dict):
                page = f" <span class='badge'>(Page {_esc(item.get('page'))})</span>" if item.get("page") else ""
                parts.append(
                    f"<li><strong>{_esc(item.get('term', ''))}:</strong> {_esc(item.get('explanation', ''))}{page}</li>"
                )
        parts.append("</ul>")

    if data.get("source_reference"):
        parts.append(f"<p class='meta-note'><strong>Source:</strong> {_esc(data['source_reference'])}</p>")
    return "".join(parts)


def _render_quiz_html(data: Any, include_answers: bool) -> str:
    questions = data.get("questions", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not questions:
        return "<p>No quiz questions found.</p>"

    letters = ["A", "B", "C", "D"]
    parts: list[str] = ["<h2>Questions</h2>"]
    for idx, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            continue
        parts.append(f"<div class='card'><p class='q-title'>{idx}. {_esc(q.get('question', ''))}</p><ol type='A'>")
        for opt_idx, opt in enumerate(q.get("options") or []):
            label = letters[opt_idx] if opt_idx < len(letters) else str(opt_idx + 1)
            parts.append(f"<li><strong>{label}.</strong> {_esc(opt)}</li>")
        parts.append("</ol>")
        if include_answers:
            ans_idx = q.get("answer")
            ans_letter = letters[ans_idx] if isinstance(ans_idx, int) and 0 <= ans_idx < len(letters) else ""
            ans_text = (q.get("options") or [])[ans_idx] if isinstance(ans_idx, int) and 0 <= ans_idx < len(q.get("options") or []) else ""
            parts.append(f"<p class='answer-box'><strong>Correct Answer:</strong> {ans_letter}. {_esc(ans_text)}</p>")
            if q.get("explanation"):
                parts.append(f"<p class='meta-note'><strong>Explanation:</strong> {_esc(q['explanation'])}</p>")
            if q.get("source_reference"):
                parts.append(f"<p class='meta-note'><strong>Source:</strong> {_esc(q['source_reference'])}</p>")
        parts.append("</div>")

    return "".join(parts)


def _render_flashcards_html(data: Any) -> str:
    cards = data.get("cards", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not cards:
        return "<p>No flashcards found.</p>"

    parts: list[str] = ["<h2>Flashcard Deck</h2>"]
    for idx, card in enumerate(cards, start=1):
        if not isinstance(card, dict):
            continue
        ctype = f" [{_esc(card.get('card_type'))}]" if card.get("card_type") else ""
        src = f" &mdash; {_esc(card.get('source_reference'))}" if card.get("source_reference") else ""
        parts.append(
            "<div class='card'>"
            f"<p class='meta-note'>Card {idx}{ctype}{src}</p>"
            f"<p class='q-title'>Q: {_esc(card.get('front', ''))}</p>"
            f"<p class='answer-box'>A: {_esc(card.get('back', ''))}</p>"
            "</div>"
        )
    return "".join(parts)


def _render_tutor_html(data: Any) -> str:
    messages = data.get("messages", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not messages:
        return "<p>No conversation messages.</p>"

    parts: list[str] = ["<h2>AI Tutor Conversation</h2>"]
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        speaker = "Student" if msg.get("role") == "user" else "Vidhya Tutor"
        mode_tag = f" ({_esc(msg.get('mode'))} mode)" if msg.get("mode") else ""
        content_html = _esc(msg.get("content", "")).replace("\n", "<br/>")
        parts.append(
            "<div class='card'>"
            f"<p class='q-title'>{speaker}{mode_tag}</p>"
            f"<p class='body-text'>{content_html}</p>"
        )
        sources = msg.get("sources") or []
        if sources and msg.get("role") == "assistant":
            refs = ", ".join(
                f"{_esc(s.get('filename', ''))} (Page {_esc(s.get('page', ''))})"
                for s in sources
                if isinstance(s, dict) and s.get("filename")
            )
            if refs:
                parts.append(f"<p class='meta-note'><strong>References:</strong> {refs}</p>")
        parts.append("</div>")
    return "".join(parts)


def _render_mindmap_html(data: Any) -> str:
    if not isinstance(data, dict) or not isinstance(data.get("root"), dict):
        return "<p>No mind map content.</p>"

    root = data["root"]
    palette = ["#147253", "#0f766e", "#1d4ed8", "#b45309", "#7e22ce", "#be123c"]

    def _render_subnodes(children: list[Any], depth: int = 1) -> str:
        if not children:
            return ""
        items_html: list[str] = ["<ul style='margin:4px 0 6px 18px;padding:0;'>"]
        for child in children:
            if not isinstance(child, dict):
                continue
            page = f" <span class='badge'>(Page {_esc(child.get('page'))})</span>" if child.get("page") else ""
            summary = f" — {_esc(child.get('summary'))}" if child.get("summary") else ""
            deep = (
                f"<div class='meta-note'><strong>Detailed explanation:</strong> {_esc(child.get('detailedExplanation'))}"
                + (f" <em>Example: {_esc(child.get('detailedExample'))}</em>" if child.get("detailedExample") else "")
                + "</div>"
                if child.get("detailedExplanation")
                else ""
            )
            sub_html = _render_subnodes(child.get("children") or [], depth + 1) if depth < 3 else ""
            items_html.append(
                f"<li><strong>{_esc(child.get('label', ''))}</strong>{page}{summary}{deep}{sub_html}</li>"
            )
        items_html.append("</ul>")
        return "".join(items_html)

    root_page = f" <span class='badge'>(Page {_esc(root.get('page'))})</span>" if root.get("page") else ""
    parts: list[str] = [
        f"<div class='card' style='border-left:4px solid #147253;'>"
        f"<p class='q-title'>Central Topic: {_esc(root.get('label', ''))}{root_page}</p>"
        f"<p class='body-text'>{_esc(root.get('summary', ''))}</p>"
        + (
            f"<p class='meta-note'><strong>Detailed explanation:</strong> {_esc(root.get('detailedExplanation'))}</p>"
            if root.get("detailedExplanation")
            else ""
        )
        + "</div>",
        "<h2>Concept Branches</h2>",
    ]

    branches = root.get("children") or []
    for idx, branch in enumerate(branches):
        if not isinstance(branch, dict):
            continue
        color = palette[idx % len(palette)]
        b_page = f" <span class='badge'>(Page {_esc(branch.get('page'))})</span>" if branch.get("page") else ""
        b_deep = (
            f"<p class='meta-note'><strong>Detailed explanation:</strong> {_esc(branch.get('detailedExplanation'))}"
            + (f" <em>Example: {_esc(branch.get('detailedExample'))}</em>" if branch.get("detailedExample") else "")
            + "</p>"
            if branch.get("detailedExplanation")
            else ""
        )
        parts.append(
            f"<div class='card' style='border-left:4px solid {color};'>"
            f"<p class='q-title' style='color:{color};'>{idx + 1}. {_esc(branch.get('label', ''))}{b_page}</p>"
            f"<p class='body-text'>{_esc(branch.get('summary', ''))}</p>"
            f"{b_deep}"
            f"{_render_subnodes(branch.get('children') or [])}"
            "</div>"
        )

    if data.get("source_reference"):
        parts.append(f"<p class='meta-note'><strong>Source:</strong> {_esc(data['source_reference'])}</p>")
    return "".join(parts)


def _render_exam_html(data: Any, include_answers: bool) -> str:
    if not isinstance(data, dict):
        return "<p>No exam revision content.</p>"

    parts: list[str] = []
    key_points = data.get("key_points") or []
    if key_points:
        parts.append("<h2>High-Yield Key Points</h2><ul>")
        for kp in key_points:
            if not isinstance(kp, dict):
                continue
            page = f" <span class='badge'>(Page {_esc(kp.get('page'))})</span>" if kp.get("page") else ""
            parts.append(f"<li>{_esc(kp.get('point', ''))}{page}</li>")
        parts.append("</ul>")

    likely = data.get("likely_questions") or []
    if likely:
        parts.append("<h2>Likely Exam Questions</h2>")
        for idx, q in enumerate(likely, start=1):
            if not isinstance(q, dict):
                continue
            marks = q.get("marks")
            marks_tag = f" [{_esc(marks)} Marks]" if marks else ""
            qtype = f" ({_esc(q.get('question_type'))})" if q.get("question_type") else ""
            page = f" <span class='badge'>(Page {_esc(q.get('page'))})</span>" if q.get("page") else ""
            parts.append(
                "<div class='card'>"
                f"<p class='q-title'>{idx}. {_esc(q.get('question', ''))}{marks_tag}{qtype}{page}</p>"
            )
            if include_answers and q.get("model_answer"):
                parts.append(f"<p class='answer-box'><strong>Model Answer:</strong> {_esc(q['model_answer'])}</p>")
            parts.append("</div>")

    timed_test = data.get("timed_test") or []
    if timed_test:
        dur = data.get("durationMinutes", 10)
        parts.append(f"<h2>Timed Practice Test ({_esc(dur)} minutes)</h2>")
        parts.append(_render_quiz_html({"questions": timed_test}, include_answers))

    if data.get("source_reference"):
        parts.append(f"<p class='meta-note'><strong>Source:</strong> {_esc(data['source_reference'])}</p>")
    return "".join(parts)


def build_material_pdf(req: ExportPdfRequest) -> bytes:
    kind = req.kind if req.kind in ALLOWED_KINDS else "summary"
    kind_labels = {
        "summary": "Study Summary",
        "quiz": "Practice Quiz" + (" (With Answers)" if req.includeAnswers else " (Question Paper)"),
        "flashcards": "Flashcards",
        "tutor": "AI Tutor Conversation",
        "mindmap": "Study Mind Map",
        "exam": "Exam Revision Pack" + (" (With Answers)" if req.includeAnswers else " (Practice Sheet)"),
    }

    if kind == "summary":
        body_html = _render_summary_html(req.data)
    elif kind == "quiz":
        body_html = _render_quiz_html(req.data, req.includeAnswers)
    elif kind == "flashcards":
        body_html = _render_flashcards_html(req.data)
    elif kind == "mindmap":
        body_html = _render_mindmap_html(req.data)
    elif kind == "exam":
        body_html = _render_exam_html(req.data, req.includeAnswers)
    else:
        body_html = _render_tutor_html(req.data)

    meta_bits = [f"Type: {kind_labels[kind]}"]
    if req.sourceBook:
        meta_bits.append(f"Book: {_esc(req.sourceBook)}")
    if req.topic:
        meta_bits.append(f"Topic: {_esc(req.topic)}")

    full_html = f"""
    <html>
      <head>
        <style>
          body {{ font-family: sans-serif; color: #18342a; font-size: 10.5pt; line-height: 1.45; }}
          .header {{ border-bottom: 2px solid #147253; padding-bottom: 8px; margin-bottom: 14px; }}
          .kicker {{ font-size: 8.5pt; color: #147253; font-weight: bold; letter-spacing: 1px; text-transform: uppercase; margin: 0 0 4px 0; }}
          h1 {{ font-size: 16pt; margin: 0 0 4px 0; color: #0e563e; }}
          h2 {{ font-size: 12pt; margin: 14px 0 6px 0; color: #147253; }}
          .meta {{ font-size: 9pt; color: #55665e; margin: 0; }}
          .body-text {{ margin: 4px 0 8px 0; }}
          ul {{ margin: 4px 0 10px 16px; padding: 0; }}
          ol {{ margin: 4px 0 8px 18px; padding: 0; list-style-type: none; }}
          li {{ margin-bottom: 4px; }}
          .card {{ border: 1px solid #cfe0d6; border-radius: 6px; padding: 8px 10px; margin-bottom: 10px; background-color: #f9fcfa; }}
          .q-title {{ font-weight: bold; margin: 0 0 4px 0; }}
          .answer-box {{ margin: 4px 0; color: #0e563e; }}
          .meta-note {{ font-size: 9pt; color: #55665e; margin: 3px 0 0 0; }}
          .badge {{ font-size: 8.5pt; color: #0e563e; }}
        </style>
      </head>
      <body>
        <div class="header">
          <p class="kicker">VIDHYA OFFLINE</p>
          <h1>{_esc(req.title)}</h1>
          <p class="meta">{" &nbsp;|&nbsp; ".join(meta_bits)}</p>
        </div>
        {body_html}
      </body>
    </html>
    """

    buf = io.BytesIO()
    story = fitz.Story(html=full_html)
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (42, 42, -42, -42)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    return buf.getvalue()


@router.get("/api/materials")
async def list_materials():
    with get_session() as session:
        rows = session.exec(
            select(SavedMaterial).order_by(SavedMaterial.created_at.desc(), SavedMaterial.id.desc())
        ).all()

    items = []
    for row in rows:
        try:
            data = json.loads(row.payload_json)
        except json.JSONDecodeError:
            data = None
        items.append(
            {
                "id": row.id,
                "kind": row.kind,
                "title": row.title,
                "sourceBook": row.source_book,
                "topic": row.topic,
                "createdAt": row.created_at,
                "data": data,
            }
        )
    return {"materials": items}


@router.post("/api/materials")
async def save_material(req: SaveMaterialRequest):
    if req.kind not in ALLOWED_KINDS:
        raise HTTPException(status_code=400, detail="Unsupported material type")

    created_at = utc_now_iso()
    record = SavedMaterial(
        kind=req.kind,
        title=req.title.strip() or f"Saved {req.kind}",
        source_book=req.sourceBook.strip(),
        topic=req.topic.strip(),
        payload_json=json.dumps(req.data, ensure_ascii=False),
        created_at=created_at,
    )
    with get_session() as session:
        session.add(record)
        session.commit()
        session.refresh(record)

    return {
        "id": record.id,
        "kind": record.kind,
        "title": record.title,
        "sourceBook": record.source_book,
        "topic": record.topic,
        "createdAt": record.created_at,
        "data": req.data,
    }


@router.delete("/api/materials/{material_id}")
async def delete_material(material_id: int):
    with get_session() as session:
        row = session.get(SavedMaterial, material_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Saved material not found")
        session.delete(row)
        session.commit()
    return {"ok": True, "deletedId": material_id}


@router.delete("/api/materials")
async def clear_all_materials():
    with get_session() as session:
        session.exec(delete(SavedMaterial))
        session.commit()
    return {"ok": True}


@router.post("/api/export/pdf")
async def export_material_pdf(req: ExportPdfRequest):
    if req.kind not in ALLOWED_KINDS:
        raise HTTPException(status_code=400, detail="Unsupported export type")

    pdf_bytes = build_material_pdf(req)
    suffix = ""
    if req.kind == "quiz":
        suffix = "_with_answers" if req.includeAnswers else "_questions_only"
    filename = f"{_safe_filename(req.title)}{suffix}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
