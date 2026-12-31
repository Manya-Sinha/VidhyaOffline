"""Comprehensive offline test suite for Vidhya Offline backend routes.

Uses isolated temporary SQLite DB, uploads directory, and LanceDB storage so running
tests never modifies user data. Run with:
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pymupdf as fitz

# Configure isolated test paths BEFORE importing backend modules.
_TEMP_ROOT = Path(tempfile.mkdtemp(prefix="vidhya_test_suite_"))
_TEST_DB = _TEMP_ROOT / "test_vidhya.db"
os.environ["DB_URL"] = f"sqlite:///{_TEST_DB.as_posix()}"

from fastapi.testclient import TestClient  # noqa: E402

from backend import db as db_mod  # noqa: E402
from backend import main as main_mod  # noqa: E402
from backend import rag as rag_mod  # noqa: E402
from backend.routes import documents as docs_route  # noqa: E402
from backend.routes import materials as materials_route  # noqa: E402
from backend.routes import ai as ai_route  # noqa: E402
from backend import study_tools as study_route  # noqa: E402

# Redirect filesystem storage dirs to isolated temp folders
_TEST_UPLOADS = _TEMP_ROOT / "uploads"
_TEST_LANCE = _TEMP_ROOT / "lancedb"
_TEST_UPLOADS.mkdir(parents=True, exist_ok=True)
_TEST_LANCE.mkdir(parents=True, exist_ok=True)
rag_mod.UPLOAD_DIR = _TEST_UPLOADS
docs_route.UPLOAD_DIR = _TEST_UPLOADS
rag_mod.LANCEDB_DIR = _TEST_LANCE
rag_mod._lancedb_table = None
db_mod.init_db()


def _make_sample_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 70), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_scanned_english_pdf_bytes() -> bytes:
    """Create a pure image-only PDF with zero selectable text to verify OCR indexing."""
    img_doc = fitz.open()
    p = img_doc.new_page(width=560, height=220)
    p.insert_htmlbox(
        fitz.Rect(24, 24, 536, 196),
        "<div style='font-family: Arial, sans-serif; font-size: 16pt;'>"
        "<h3>Chapter 2: Photosynthesis</h3>"
        "<p>Green plants absorb sunlight using chlorophyll in leaves and produce glucose.</p>"
        "</div>",
    )
    pix = p.get_pixmap(dpi=160)
    jpg_bytes = pix.tobytes("jpeg", jpg_quality=85)
    img_doc.close()

    scanned = fitz.open()
    sp = scanned.new_page(width=560, height=220)
    sp.insert_image(sp.rect, stream=jpg_bytes)
    raw = scanned.tobytes()
    scanned.close()
    return raw


def _make_wav_bytes(samples: np.ndarray, sr: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class VidhyaBackendRoutesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(main_mod.app)

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.client.close()
        finally:
            shutil.rmtree(_TEMP_ROOT, ignore_errors=True)

    def test_01_health_and_frontend_shell(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json().get("status"), "ok")

        # Unknown /api path must 404 rather than falling back to index.html
        resp_404 = self.client.get("/api/nonexistent_endpoint")
        self.assertEqual(resp_404.status_code, 404)

    def test_02_state_and_quiz_attempts_lifecycle(self) -> None:
        r_bad = self.client.put("/api/state/bad_key", json={"data": {}})
        self.assertEqual(r_bad.status_code, 400)

        r_put = self.client.put(
            "/api/state/profile",
            json={"data": {"grade": 7, "language": "Hindi"}, "updatedAt": "2026-12-30T10:00:00Z"},
        )
        self.assertEqual(r_put.status_code, 200)
        self.assertTrue(r_put.json()["ok"])

        r_attempt = self.client.post(
            "/api/quiz-attempts",
            json={
                "quizId": "q-route-1",
                "filename": "biology.pdf",
                "topic": "Cell Structure",
                "score": 1,
                "total": 2,
                "answers": {"0": 0, "1": 1},
                "questions": [
                    {
                        "question": "What controls the cell?",
                        "options": ["Nucleus", "Ribosome", "Wall", "Vacuole"],
                        "answer": 0,
                        "source_reference": "biology.pdf, Page 1",
                    },
                    {
                        "question": "Where is ATP made?",
                        "options": ["Mitochondria", "Nucleus", "Cytoplasm", "Membrane"],
                        "answer": 0,
                        "source_reference": "biology.pdf, Page 2",
                    },
                ],
            },
        )
        self.assertEqual(r_attempt.status_code, 200)

        r_get = self.client.get("/api/state")
        self.assertEqual(r_get.status_code, 200)
        payload = r_get.json()
        self.assertEqual(payload["states"]["profile"]["data"]["grade"], 7)
        self.assertTrue(any(a["quizId"] == "q-route-1" for a in payload["quizAttempts"]))

        r_prog = self.client.get("/api/progress")
        self.assertEqual(r_prog.status_code, 200)
        prog = r_prog.json()
        weak = [t for t in prog["weakTopics"] if t["topic"] == "Cell Structure"]
        self.assertEqual(len(weak), 1)
        self.assertEqual(weak[0]["accuracy"], 50)

        r_del = self.client.delete("/api/state?key=quiz")
        self.assertEqual(r_del.status_code, 200)

    def test_03_documents_upload_ocr_and_rag(self) -> None:
        # Reject invalid extension
        r_bad_ext = self.client.post(
            "/api/documents/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_bad_ext.status_code, 400)

        # Reject path traversal
        r_bad_name = self.client.get("/api/documents/text?filename=../secret.pdf")
        self.assertEqual(r_bad_name.status_code, 400)

        pdf_bytes = _make_sample_pdf_bytes(
            "Photosynthesis is the process by which green plants convert sunlight into chemical energy. "
            "Chlorophyll pigments in chloroplasts absorb red and blue light, releasing oxygen as a byproduct."
        )
        r_up = self.client.post(
            "/api/documents/upload",
            files={"file": ("plants_unit1.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(r_up.status_code, 200, r_up.text)
        up_json = r_up.json()
        self.assertTrue(up_json["indexed"])
        self.assertEqual(up_json["pageCount"], 1)

        r_list = self.client.get("/api/documents")
        self.assertEqual(r_list.status_code, 200)
        docs = r_list.json().get("documents", [])
        self.assertTrue(any(d["filename"] == "plants_unit1.pdf" for d in docs))

        r_txt = self.client.get("/api/documents/text?filename=plants_unit1.pdf")
        self.assertEqual(r_txt.status_code, 200)
        self.assertIn("Photosynthesis", r_txt.json()["text"])

        r_sec = self.client.get("/api/study/sections?filename=plants_unit1.pdf")
        self.assertEqual(r_sec.status_code, 200)
        self.assertGreaterEqual(r_sec.json()["totalPages"], 1)
        self.assertGreaterEqual(r_sec.json()["chunkCount"], 1)

        # Also test scanned image-only PDF upload -> automatic offline OCR indexing
        scanned_bytes = _make_scanned_english_pdf_bytes()
        r_scan = self.client.post(
            "/api/documents/upload",
            files={"file": ("scanned_plants.pdf", scanned_bytes, "application/pdf")},
        )
        self.assertEqual(r_scan.status_code, 200, r_scan.text)
        self.assertEqual(r_scan.json()["ocrPages"], 1)

    def test_04_materials_crud_and_pdf_export(self) -> None:
        r_bad_kind = self.client.post(
            "/api/materials",
            json={"kind": "unknown", "title": "x", "data": {}},
        )
        self.assertEqual(r_bad_kind.status_code, 400)

        exam_data = {
            "title": "Exam Prep",
            "durationMinutes": 10,
            "key_points": [{"point": "Chlorophyll traps light energy.", "page": 1}],
            "likely_questions": [
                {"question": "Define photosynthesis.", "marks": 2, "question_type": "Short Answer", "model_answer": "Conversion of light to chemical energy.", "page": 1}
            ],
            "timed_test": [
                {"question": "Which organelle performs photosynthesis?", "options": ["Chloroplast", "Nucleus", "Golgi", "Lysosome"], "answer": 0, "explanation": "Chloroplasts contain chlorophyll.", "page": 1}
            ],
        }
        r_save = self.client.post(
            "/api/materials",
            json={"kind": "exam", "title": "Chapter 1 Exam Pack", "sourceBook": "plants_unit1.pdf", "data": exam_data},
        )
        self.assertEqual(r_save.status_code, 200)
        mat_id = r_save.json()["id"]

        r_list = self.client.get("/api/materials")
        self.assertEqual(r_list.status_code, 200)
        mats = r_list.json().get("materials", [])
        self.assertTrue(any(item["id"] == mat_id for item in mats))

        r_pdf = self.client.post(
            "/api/export/pdf",
            json={"kind": "exam", "title": "Chapter 1 Exam Pack", "sourceBook": "plants_unit1.pdf", "data": exam_data, "includeAnswers": True},
        )
        self.assertEqual(r_pdf.status_code, 200)
        self.assertTrue(r_pdf.content.startswith(b"%PDF"))

        r_del = self.client.delete(f"/api/materials/{mat_id}")
        self.assertEqual(r_del.status_code, 200)

    def test_05_srs_flashcard_routes(self) -> None:
        cards = [
            {"front": "What is chlorophyll?", "back": "Green pigment in leaves.", "card_type": "Definition", "page": 1}
        ]
        r_enr = self.client.post("/api/flashcards/srs/enroll", json={"cards": cards, "sourceBook": "plants_unit1.pdf"})
        self.assertEqual(r_enr.status_code, 200)
        key = r_enr.json()["enrolled"][0]["cardKey"]

        r_rev = self.client.post("/api/flashcards/srs/review", json={"cardKey": key, "rating": "good"})
        self.assertEqual(r_rev.status_code, 200)
        self.assertEqual(r_rev.json()["card"]["intervalLabel"], "1d")

        r_bad = self.client.post("/api/flashcards/srs/review", json={"cardKey": key, "rating": "bogus"})
        self.assertEqual(r_bad.status_code, 400)

        r_due = self.client.get("/api/flashcards/srs?due_only=true")
        self.assertEqual(r_due.status_code, 200)

        r_del = self.client.delete(f"/api/flashcards/srs/{key}")
        self.assertEqual(r_del.status_code, 200)

    def test_06_study_and_ai_routes_with_mocked_llm(self) -> None:
        docs = self.client.get("/api/documents").json().get("documents", [])
        if not any(d["filename"] == "plants_unit1.pdf" for d in docs):
            pdf_bytes = _make_sample_pdf_bytes(
                "Photosynthesis is the process by which green plants convert sunlight into chemical energy. "
                "Chlorophyll pigments in chloroplasts absorb red and blue light, releasing oxygen as a byproduct."
            )
            self.client.post(
                "/api/documents/upload",
                files={"file": ("plants_unit1.pdf", pdf_bytes, "application/pdf")},
            )
        mock_flashcards = json.dumps({
            "cards": [
                {"front": "What converts sunlight into chemical energy?", "back": "Photosynthesis in green plants converts sunlight into chemical energy.", "card_type": "Concept", "page_number": 1}
            ]
        })
        mock_quiz = json.dumps({
            "questions": [
                {
                    "question": "Which pigment in green plants absorbs light during photosynthesis?",
                    "correct_answer": "Chlorophyll pigments in chloroplasts",
                    "wrong_options": ["Hemoglobin in blood", "Melanin in skin", "Keratin in hair"],
                    "explanation": "Chlorophyll in chloroplasts absorbs light for photosynthesis.",
                    "page_number": 1,
                }
            ]
        })
        mock_summary = json.dumps({
            "title": "Photosynthesis Notes",
            "overview": "Plants convert sunlight into chemical energy.",
            "sections": [{"heading": "Light Absorption", "explanation": "Chlorophyll pigments absorb red and blue light.", "example_or_syntax": "6CO2 + 6H2O -> C6H12O6 + 6O2", "page_number": 1}],
            "key_points": [{"point": "Oxygen is released as a byproduct.", "page_number": 1}],
            "definitions_and_examples": [{"term": "Chlorophyll", "explanation": "Green pigment in chloroplasts.", "page_number": 1}],
        })
        mock_mindmap = json.dumps({
            "title": "Photosynthesis Map",
            "root": {
                "label": "Photosynthesis",
                "summary": "Plants make food using sunlight.",
                "page_number": 1,
                "children": [
                    {"label": "Chlorophyll", "summary": "Pigment in chloroplasts.", "page_number": 1, "children": [{"label": "Red and Blue Light", "summary": "Absorbed wavelengths.", "page_number": 1}]},
                    {"label": "Byproduct", "summary": "Oxygen released.", "page_number": 1, "children": [{"label": "Clean Air", "summary": "Supports respiration.", "page_number": 1}]},
                ],
            },
        })
        mock_exam_pack = json.dumps({
            "title": "Unit 1 Exam Pack",
            "key_points": [{"point": "Green plants use chlorophyll to convert sunlight.", "page_number": 1}],
            "likely_questions": [{"question": "Explain the role of chlorophyll in photosynthesis.", "marks": 2, "question_type": "Short Answer", "model_answer": "Chlorophyll in chloroplasts absorbs light energy.", "page_number": 1}],
        })

        with patch.object(study_route, "call_ollama_chat", new_callable=AsyncMock) as mock_study_llm:
            mock_study_llm.return_value = mock_flashcards
            rf = self.client.post("/api/study/flashcards", json={"filename": "plants_unit1.pdf", "count": 1})
            self.assertEqual(rf.status_code, 200, rf.text)
            self.assertEqual(len(rf.json()["cards"]), 1)

            mock_study_llm.return_value = mock_quiz
            rq = self.client.post("/api/study/quiz", json={"filename": "plants_unit1.pdf", "count": 1})
            self.assertEqual(rq.status_code, 200, rq.text)
            self.assertEqual(len(rq.json()["questions"]), 1)

            mock_study_llm.return_value = mock_summary
            rs = self.client.post("/api/study/summary", json={"filename": "plants_unit1.pdf"})
            self.assertEqual(rs.status_code, 200, rs.text)
            self.assertEqual(rs.json()["title"], "Photosynthesis Notes")

            mock_study_llm.return_value = mock_mindmap
            rm = self.client.post("/api/study/mindmap", json={"filename": "plants_unit1.pdf"})
            self.assertEqual(rm.status_code, 200, rm.text)
            self.assertEqual(rm.json()["root"]["label"], "Photosynthesis")

            mock_study_llm.side_effect = [mock_exam_pack, mock_quiz]
            re_res = self.client.post("/api/study/exam-revision", json={"filename": "plants_unit1.pdf", "count": 3, "durationMinutes": 5})
            self.assertEqual(re_res.status_code, 200, re_res.text)
            self.assertEqual(len(re_res.json()["key_points"]), 1)
            self.assertEqual(len(re_res.json()["likely_questions"]), 1)

        with patch.object(ai_route, "call_ollama_chat", new_callable=AsyncMock) as mock_ai:
            mock_ai.return_value = "Plants absorb sunlight with chlorophyll to make energy."
            rc = self.client.post(
                "/api/ai/chat",
                json={"mode": "textbook", "message": "How do plants make food with chlorophyll?", "filename": "plants_unit1.pdf", "action": "simpler"},
            )
            self.assertEqual(rc.status_code, 200, rc.text)
            self.assertGreater(len(rc.json()["sources"]), 0)
            self.assertIn("Page 1", rc.json()["answer"])

        # Verify bilingual curriculum anchors & script resolution on Hindi and Kannada queries
        kn_msgs, _, _ = ai_route._prepare_chat_turn(
            ai_route.ChatRequest(mode="general", message="ಒಂದು ಇಂದ ನೂರ ತನಕ ಪ್ರೈಮ್ ನಂಬರ್ಸ್ ಹೇಳಿ")
        )
        self.assertIn("2, 3, 5", kn_msgs[-1]["content"])
        hi_msgs, _, _ = ai_route._prepare_chat_turn(
            ai_route.ChatRequest(mode="general", message="बल के कितने प्रकार होते हैं")
        )
        self.assertIn("Contact Forces", hi_msgs[-1]["content"])
        self.assertIn("Hindi", hi_msgs[0]["content"])

    def test_07_speech_routes(self) -> None:
        r_caps = self.client.get("/api/speech/capabilities")
        self.assertEqual(r_caps.status_code, 200)
        caps = r_caps.json()
        self.assertIn("English", caps["languages"])
        self.assertIn("Hindi", caps["languages"])
        self.assertIn("Kannada", caps["languages"])

        r_bad_lang = self.client.post(
            "/api/speech/transcribe",
            files={"file": ("a.wav", _make_wav_bytes(np.zeros(8000, np.float32)), "audio/wav")},
            data={"language": "Martian"},
        )
        self.assertEqual(r_bad_lang.status_code, 400)

        # Steady hum should cleanly reject without hallucinations
        hum = (0.01 * np.sin(2 * np.pi * 60 * np.arange(32000) / 16000)).astype(np.float32)
        r_hum = self.client.post(
            "/api/speech/transcribe",
            files={"file": ("hum.wav", _make_wav_bytes(hum), "audio/wav")},
            data={"language": "Hindi"},
        )
        self.assertEqual(r_hum.status_code, 200)
        self.assertEqual(r_hum.json()["text"], "")

        # Optional TTS: English/Hindi produce WAV when installed; Kannada returns graceful 422 text-only notice
        r_tts_kn = self.client.post("/api/speech/tts", json={"text": "ನಮಸ್ಕಾರ", "language": "Kannada"})
        self.assertIn(r_tts_kn.status_code, (200, 422))

        r_del_all = self.client.delete("/api/documents")
        self.assertEqual(r_del_all.status_code, 200)

    def test_08_timeout_formatting_and_chunk_filtering(self) -> None:
        import asyncio
        import httpx
        from backend import ollama_client

        async def _get_timeout_read() -> float:
            client = ollama_client.get_ollama_client()
            return float(client.timeout.read or 0)

        self.assertGreaterEqual(asyncio.run(_get_timeout_read()), 300.0)

        formatted = ollama_client._format_ollama_error(httpx.ReadTimeout(""))
        self.assertIn("timed out", formatted.lower())

        grid_text = "\n".join(["TTh", "Th", "H", "T", "O", "1", "0", "0", "0", "0", "9", "9"])
        prose_text = (
            "Numbers are used in daily life to count distances between towns and compare populations.\n"
            "Ten thousand is written as 10,000 and comes right after 9,999."
        )
        self.assertTrue(study_route._is_digit_table_chunk(grid_text))
        self.assertFalse(study_route._is_digit_table_chunk(prose_text))

        blank_err_detail = study_route._study_error_detail(httpx.ReadTimeout(""))
        self.assertIn("ReadTimeout", blank_err_detail)
        self.assertTrue(blank_err_detail.endswith(".") or "timed out" in blank_err_detail.lower())

        self.assertTrue(
            study_route._is_bad_flashcard_text(
                "What is 10,000 equal to?",
                "10,000 is equal to 10,000.",
            )
        )
        self.assertTrue(
            study_route._is_bad_flashcard_text(
                "How many rooms exist?",
                "This question is not answered in the text.",
            )
        )
        bad_mcq_json = json.dumps({
            "questions": [
                {
                    "question": "How many classrooms are there in the school?",
                    "correct_answer": "This question is not answered in the text.",
                    "wrong_options": ["10", "20", "30"],
                    "explanation": "Not answered in the text.",
                    "page_number": 1,
                },
                {
                    "question": "How many words are in the 200-page book with 50 words per page?",
                    "correct_answer": "10,000",
                    "wrong_options": ["500 words", "1,000 words", "10,000 words"],
                    "explanation": "200 x 50 equals 10,000 words.",
                    "page_number": 1,
                },
            ]
        })
        self.assertEqual(
            study_route._parse_quiz_candidates(
                bad_mcq_json,
                "numbers_unit1.pdf",
                [{"page_number": 1, "text": prose_text}],
                [],
                [],
                max_needed=5,
                existing_count=0,
                check_grounding=False,
            ),
            [],
        )

        pdf_bytes = _make_sample_pdf_bytes(prose_text)
        self.client.post(
            "/api/documents/upload",
            files={"file": ("numbers_unit1.pdf", pdf_bytes, "application/pdf")},
        )
        with patch.object(
            study_route,
            "call_ollama_chat",
            new_callable=AsyncMock,
            side_effect=httpx.ReadTimeout(""),
        ):
            r_err = self.client.post(
                "/api/study/quiz",
                json={"filename": "numbers_unit1.pdf", "count": 3},
            )
            self.assertEqual(r_err.status_code, 503)
            self.assertIn("ReadTimeout", r_err.json()["detail"])

        self.client.delete("/api/documents/numbers_unit1.pdf")

    def test_09_kannada_localization_and_sanitization(self) -> None:
        from backend import translator

        lang_en, loc_en = study_route._resolve_study_prompt_language("English", "Plants use sunlight.")
        self.assertEqual((lang_en, loc_en), ("English", False))

        self.assertEqual(
            study_route._clean_example_or_syntax("SELECT NearestHundreds(2346) FROM Table1;", "Rounding numbers"),
            "",
        )
        self.assertEqual(
            study_route._clean_example_or_syntax("1 km = 1,000 m", "Measuring distances"),
            "1 km = 1,000 m",
        )

        lang_kn, loc_kn = study_route._resolve_study_prompt_language("Kannada", "People walked or used boats.")
        if translator.is_nllb_available():
            self.assertEqual((lang_kn, loc_kn), ("English", True))
        else:
            self.assertIn("ಕನ್ನಡ", lang_kn)

        kn_book_lang, _ = study_route._resolve_study_prompt_language("Kannada", "ಸಂಖ್ಯೆಗಳನ್ನು ಸಮೀಪದ ಹತ್ತಕ್ಕೆ ಸುತ್ತು ಮಾಡುವುದು.")
        self.assertIn("ಕನ್ನಡ", kn_book_lang)

        pdf_bytes = _make_sample_pdf_bytes(
            "About a hundred years ago, there were far fewer vehicles, so people walked or used animals and boats. "
            "Kilometres measure long distances on land."
        )
        self.client.post(
            "/api/documents/upload",
            files={"file": ("travel_kn.pdf", pdf_bytes, "application/pdf")},
        )

        en_summary_payload = json.dumps({
            "title": "Class 5 Study Notes: Travelling and Distances",
            "overview": "This chapter explains how people travelled in the past and how distances are measured.",
            "sections": [
                {
                    "heading": "History of Travel",
                    "explanation": "A hundred years ago, people walked or used animals and boats.",
                    "example_or_syntax": "1 km = 1,000 m",
                    "page_number": 1,
                }
            ],
            "key_points": [{"point": "Kilometres measure long distances on land.", "page_number": 1}],
            "definitions_and_examples": [
                {"term": "Distance", "explanation": "Space between two places.", "page_number": 1}
            ],
        })

        with patch.object(study_route, "call_ollama_chat", new_callable=AsyncMock, return_value=en_summary_payload):
            r_sum = self.client.post(
                "/api/study/summary",
                json={"filename": "travel_kn.pdf", "profile": {"grade": 5, "language": "Kannada"}},
            )
            self.assertEqual(r_sum.status_code, 200, r_sum.text)
            body = r_sum.json()
            if translator.is_nllb_available():
                self.assertTrue(translator.has_target_script(body["title"], "Kannada", min_chars=3), body)
                self.assertTrue(translator.has_target_script(body["overview"], "Kannada", min_chars=6), body)
                self.assertTrue(
                    translator.has_target_script(body["sections"][0]["explanation"], "Kannada", min_chars=6),
                    body,
                )
                self.assertTrue(
                    translator.has_target_script(body["key_points"][0]["point"], "Kannada", min_chars=6),
                    body,
                )

        if translator.is_nllb_available():
            with patch.object(
                ai_route,
                "call_ollama_chat",
                new_callable=AsyncMock,
                return_value="Prime numbers have only two factors.\nPrimes from 1 to 11: 2, 3, 5, 7, 11",
            ):
                r_chat = self.client.post(
                    "/api/ai/chat",
                    json={
                        "mode": "general",
                        "message": "Tell me prime numbers",
                        "profile": {"grade": 5, "language": "Kannada"},
                    },
                )
                self.assertEqual(r_chat.status_code, 200, r_chat.text)
                ans = r_chat.json()["answer"]
                self.assertTrue(translator.has_target_script(ans, "Kannada", min_chars=5), ans)
                self.assertIn("2, 3, 5, 7, 11", ans)

        self.client.delete("/api/documents/travel_kn.pdf")

    def test_10_concept_chunking_and_placeholder_filtering(self) -> None:
        raw_table = "TTh\nTh\nH\nT\nO\n1\n0\n0\n0\n0\nLook at the place value chart."
        compacted = study_route._compact_chunk_text(raw_table)
        self.assertIn("TTh Th H T O", compacted)
        self.assertIn("Look at the place value chart.", compacted)

        story_intro = (
            "We the Travellers I. When was the last time you went on a long trip? "
            "Where did you go? How did you travel? Ask the elders who went with you."
        )
        concept_text = (
            "In the Indian place value chart, TTh stands for Ten Thousand. "
            "10 Hundreds = 1 Thousand = 1,000 and 10 Thousands = 10,000. For example, 2,346 rounds to nearest hundred 2,300."
        )
        self.assertGreater(
            study_route._concept_density_score(concept_text, 1),
            study_route._concept_density_score(story_intro, 0),
        )

        # Placeholder mindmap labels must be rejected instead of rendered
        norm = study_route._normalize_mindmap_node(
            {
                "label": "Place Value",
                "summary": "Core place value system",
                "page_number": 2,
                "children": [
                    {"label": "Branch 1", "summary": "...", "page_number": 2},
                    {"label": "Subconcept 1a", "summary": "valid?", "page_number": 2},
                    {"label": "Indian Place Value", "summary": "Uses TTh, Th, H, T, O.", "page_number": 2},
                ],
            },
            node_id="root",
            depth=0,
            filename="math.pdf",
            chunks=[{"page_number": 2, "text": concept_text}],
        )
        self.assertIsNotNone(norm)
        child_labels = [c["label"] for c in norm["children"]]
        self.assertEqual(child_labels, ["Indian Place Value"])

        # Sibling children and flat branches shapes must also normalize cleanly
        sibling_root = study_route._extract_raw_mindmap_root(
            {
                "title": "Place Value",
                "root": {"label": "Place Value", "summary": "Digits have values by position."},
                "children": [{"label": "TTh", "summary": "Ten Thousands", "page_number": 2}],
            },
            "Fallback",
        )
        self.assertEqual(len(sibling_root["children"]), 1)

        flat_root = study_route._extract_raw_mindmap_root(
            {
                "title": "Place Value",
                "root_summary": "Understanding multi-digit numbers.",
                "branches": [
                    {
                        "label": "Rounding Off",
                        "summary": "Estimate to nearest ten or hundred.",
                        "subtopics": [{"label": "Nearest Hundred", "summary": "Check tens digit."}],
                    }
                ],
            },
            "Fallback",
        )
        self.assertEqual(flat_root["label"], "Place Value")
        self.assertEqual(flat_root["children"][0]["label"], "Rounding Off")


if __name__ == "__main__":
    unittest.main()
