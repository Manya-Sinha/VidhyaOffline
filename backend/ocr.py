"""Lightweight offline Hindi + English OCR module using RapidOCR (ONNX Runtime)."""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf as fitz

from .db import PROJECT_ROOT

OCR_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "ocr"

_ocr_lock = threading.Lock()
_ocr_engines: dict[str, Any] = {}


def is_ocr_available() -> bool:
    det_path = OCR_MODEL_DIR / "det.onnx"
    hi_rec = OCR_MODEL_DIR / "hindi" / "rec.onnx"
    en_rec = OCR_MODEL_DIR / "english" / "rec.onnx"
    return det_path.is_file() and (hi_rec.is_file() or en_rec.is_file())


def available_ocr_languages() -> list[str]:
    langs: list[str] = []
    if (OCR_MODEL_DIR / "hindi" / "rec.onnx").is_file():
        langs.append("Hindi")
    if (OCR_MODEL_DIR / "english" / "rec.onnx").is_file():
        langs.append("English")
    return langs


def _get_ocr_engine(lang: str):
    if lang in _ocr_engines:
        return _ocr_engines[lang]

    det_path = OCR_MODEL_DIR / "det.onnx"
    rec_path = OCR_MODEL_DIR / lang / "rec.onnx"
    dict_path = OCR_MODEL_DIR / lang / "dict.txt"
    if not (det_path.is_file() and rec_path.is_file() and dict_path.is_file()):
        return None

    with _ocr_lock:
        if lang in _ocr_engines:
            return _ocr_engines[lang]
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR(
            det_model_path=str(det_path),
            rec_model_path=str(rec_path),
            rec_keys_path=str(dict_path),
            use_cls=False,
            rec_batch_num=1,
        )
        _ocr_engines[lang] = engine
        return engine


def release_ocr_engines() -> None:
    with _ocr_lock:
        _ocr_engines.clear()


def _devanagari_ratio(text: str) -> float:
    if not text:
        return 0.0
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    dev = sum(1 for ch in letters if "\u0900" <= ch <= "\u097f")
    return dev / len(letters)


def _avg_conf(items: list[Any] | None) -> float:
    if not items:
        return 0.0
    confs = [float(item[2]) for item in items if len(item) >= 3 and item[2] is not None]
    return sum(confs) / len(confs) if confs else 0.0


def _merge_ocr_lines(items: list[Any] | None) -> str:
    if not items:
        return ""
    lines = []
    for item in items:
        if len(item) >= 2 and isinstance(item[1], str):
            line = re.sub(r"\s+", " ", item[1]).strip()
            if line:
                lines.append(line)
    return "\n".join(lines).strip()


def ocr_image_array(img_rgb: np.ndarray) -> str:
    """Run bilingual Hindi + English RapidOCR on an RGB numpy array and merge/select the cleanest text."""
    if not is_ocr_available():
        return _ocr_with_tesseract_fallback(img_rgb)

    hi_engine = _get_ocr_engine("hindi")
    en_engine = _get_ocr_engine("english")

    hi_items, _ = hi_engine(img_rgb) if hi_engine is not None else (None, None)
    en_items, _ = en_engine(img_rgb) if en_engine is not None else (None, None)

    hi_text = _merge_ocr_lines(hi_items)
    en_text = _merge_ocr_lines(en_items)
    if hi_text and not en_text:
        return hi_text
    if en_text and not hi_text:
        return en_text
    if not hi_text and not en_text:
        return ""

    # RapidOCR Hindi rec handles Devanagari + basic Latin; English rec excels on pure English pages.
    hi_dev_ratio = _devanagari_ratio(hi_text)
    hi_conf = _avg_conf(hi_items)
    en_conf = _avg_conf(en_items)

    # If the page has substantial Devanagari characters, prefer Hindi recognizer or merge bilingual lines.
    if hi_dev_ratio >= 0.15:
        if en_items and hi_items and len(hi_items) == len(en_items):
            merged: list[str] = []
            for h_it, e_it in zip(hi_items, en_items):
                h_line = str(h_it[1]).strip()
                e_line = str(e_it[1]).strip()
                if _devanagari_ratio(h_line) >= 0.15:
                    merged.append(h_line)
                elif float(e_it[2]) > float(h_it[2]) + 0.05:
                    merged.append(e_line)
                else:
                    merged.append(h_line)
            return "\n".join(merged).strip()
        return hi_text

    return en_text if en_conf >= hi_conf - 0.03 else hi_text


def _ocr_with_tesseract_fallback(img_rgb: np.ndarray) -> str:
    try:
        from PIL import Image
        import pytesseract

        img = Image.fromarray(img_rgb)
        for lang in ("hin+eng", "eng"):
            try:
                txt = pytesseract.image_to_string(img, lang=lang).strip()
                if txt:
                    return txt
            except Exception:
                continue
    except Exception:
        pass
    return ""


def ocr_pdf_page(page: fitz.Page, dpi: int = 180) -> str:
    """Render a PyMuPDF page to RGB pixels and extract text via offline OCR."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return ocr_image_array(arr)
