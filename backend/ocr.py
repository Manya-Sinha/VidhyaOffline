"""Lightweight offline English + Hindi + Kannada OCR module using ONNX Runtime."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "ocr"

# EasyOCR v1.2 kannada_g2 character set (Apache-2.0); blank token is index 0.
DEFAULT_KANNADA_CHARS = (
    '0123456789!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ '
    'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    'ಂಃಅಆಇಈಉಊಋಎಏಐಒಓಔಕಖಗಘಙಚಛಜಝಞಟಠಡಢಣತಥದಧನಪಫಬಭಮಯರಲಳವಶಷಸಹ'
    'ಾಿೀುೂೃೆೇೈೊೋೌ್೦೧೨೩೪೫೬೭೮೯'
)

_ocr_lock = threading.Lock()
_ocr_engines: dict[str, Any] = {}
_kannada_recognizer: _KannadaOnnxRecognizer | None = None


class _KannadaOnnxRecognizer:
    """ONNX Runtime inference wrapper for the exported EasyOCR kannada_g2 CRNN model."""

    def __init__(self, model_path: Path, charset_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.sess.get_inputs()[0].name
        charset = (
            charset_path.read_text(encoding="utf-8")
            if charset_path.is_file()
            else DEFAULT_KANNADA_CHARS
        )
        self.chars = ["[blank]", *list(charset)]

    def recognize_crops(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        img_h = 64
        for crop in crops_bgr:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            h, w = gray.shape[:2]
            if h <= 0 or w <= 0:
                results.append(("", 0.0))
                continue
            resized_w = max(8, math.ceil(img_h * (w / float(h))))
            pil_resized = Image.fromarray(gray, "L").resize((resized_w, img_h), Image.BICUBIC)
            arr = (np.asarray(pil_resized, dtype=np.float32) / 255.0 - 0.5) / 0.5
            pad_w = max(100, resized_w + 16)
            padded = np.zeros((1, 1, img_h, pad_w), dtype=np.float32)
            padded[0, 0, :, :resized_w] = arr
            if pad_w > resized_w:
                padded[0, 0, :, resized_w:] = arr[:, resized_w - 1 : resized_w]

            logits = self.sess.run(None, {self.input_name: padded})[0][0]
            shifted = logits - np.max(logits, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / np.sum(exp, axis=-1, keepdims=True)
            preds = np.argmax(probs, axis=-1)
            max_probs = np.max(probs, axis=-1)

            decoded: list[str] = []
            confs: list[float] = []
            prev = 0
            for idx, prob in zip(preds, max_probs):
                c_idx = int(idx)
                if c_idx != 0 and c_idx != prev and c_idx < len(self.chars):
                    decoded.append(self.chars[c_idx])
                    confs.append(float(prob))
                prev = c_idx
            avg_conf = float(np.mean(confs)) if confs else 0.0
            results.append(("".join(decoded).strip(), avg_conf))
        return results


def is_ocr_available() -> bool:
    det_path = OCR_MODEL_DIR / "det.onnx"
    if not det_path.is_file():
        return False
    return any(
        (OCR_MODEL_DIR / lang / "rec.onnx").is_file()
        for lang in ("english", "hindi", "kannada")
    )


def available_ocr_languages() -> list[str]:
    langs: list[str] = []
    if (OCR_MODEL_DIR / "english" / "rec.onnx").is_file():
        langs.append("English")
    if (OCR_MODEL_DIR / "hindi" / "rec.onnx").is_file():
        langs.append("Hindi")
    if (OCR_MODEL_DIR / "kannada" / "rec.onnx").is_file():
        langs.append("Kannada")
    return langs


def _get_det_engine():
    if "det" in _ocr_engines:
        return _ocr_engines["det"]
    det_path = OCR_MODEL_DIR / "det.onnx"
    if not det_path.is_file():
        return None
    with _ocr_lock:
        if "det" in _ocr_engines:
            return _ocr_engines["det"]
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR(
            det_model_path=str(det_path),
            use_det=True,
            use_cls=False,
            use_rec=False,
        )
        _ocr_engines["det"] = engine
        return engine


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
            use_det=False,
            use_cls=False,
            use_rec=True,
        )
        _ocr_engines[lang] = engine
        return engine


def _get_kannada_recognizer() -> _KannadaOnnxRecognizer | None:
    global _kannada_recognizer
    if _kannada_recognizer is not None:
        return _kannada_recognizer
    rec_path = OCR_MODEL_DIR / "kannada" / "rec.onnx"
    if not rec_path.is_file():
        return None
    charset_path = OCR_MODEL_DIR / "kannada" / "charset.txt"
    with _ocr_lock:
        if _kannada_recognizer is None:
            _kannada_recognizer = _KannadaOnnxRecognizer(rec_path, charset_path)
        return _kannada_recognizer


def release_ocr_engines() -> None:
    global _kannada_recognizer
    with _ocr_lock:
        _ocr_engines.clear()
        _kannada_recognizer = None


def _estimate_skew_deg(dt_boxes: list[Any] | None) -> float:
    angles: list[float] = []
    weights: list[float] = []
    for box in dt_boxes or []:
        pts = np.asarray(box, dtype=np.float32)
        if pts.shape[0] < 4:
            continue
        dx = float(pts[1, 0] - pts[0, 0])
        dy = float(pts[1, 1] - pts[0, 1])
        width = math.hypot(dx, dy)
        height = math.hypot(float(pts[3, 0] - pts[0, 0]), float(pts[3, 1] - pts[0, 1]))
        if width > max(40.0, height * 2.5):
            angle = math.degrees(math.atan2(dy, dx))
            if abs(angle) <= 12.0:
                angles.append(angle)
                weights.append(width)
    if not angles:
        return 0.0
    order = np.argsort(angles)
    cum = np.cumsum([weights[i] for i in order])
    mid = cum[-1] * 0.5
    for idx, weight_sum in zip(order, cum):
        if weight_sum >= mid:
            return float(angles[idx])
    return 0.0


def _deskew_bgr(img_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img_bgr, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _merge_diacritic_boxes(dt_boxes: list[Any] | None, img_h: int, img_w: int) -> list[np.ndarray]:
    """Merge detached Indic subscripts/diacritics (e.g. Kannada ottaksharas) into parent text lines."""
    if not dt_boxes:
        return []
    rects: list[list[float]] = []
    for box in dt_boxes:
        arr = np.asarray(box, dtype=np.float32)
        if arr.size == 0:
            continue
        rects.append([
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 0].max()),
            float(arr[:, 1].max()),
        ])
    if not rects:
        return []

    order = sorted(range(len(rects)), key=lambda i: (rects[i][2] - rects[i][0]), reverse=True)
    absorbed: set[int] = set()
    for i in order:
        if i in absorbed:
            continue
        x1, y1, x2, y2 = rects[i]
        w = x2 - x1
        h = y2 - y1
        if w < h * 1.15:
            continue
        for j in order:
            if j == i or j in absorbed:
                continue
            sx1, sy1, sx2, sy2 = rects[j]
            sw = sx2 - sx1
            sh = sy2 - sy1
            if sw > w * 0.45 or sw > h * 3.0 or sh > h * 0.9:
                continue
            x_overlap = min(x2, sx2) - max(x1, sx1)
            if x_overlap < sw * 0.5:
                continue
            if sy1 <= y2 + h * 0.45 and sy2 >= y1 - h * 0.35:
                x1, y1, x2, y2 = min(x1, sx1), min(y1, sy1), max(x2, sx2), max(y2, sy2)
                rects[i] = [x1, y1, x2, y2]
                absorbed.add(j)

    kept = [rects[i] for i in range(len(rects)) if i not in absorbed]
    if not kept:
        return []
    heights = sorted(max(1.0, r[3] - r[1]) for r in kept)
    row_bucket = max(12.0, heights[len(heights) // 2] * 0.45)
    kept.sort(key=lambda r: (round(r[1] / row_bucket), r[0]))

    out_boxes: list[np.ndarray] = []
    for idx, (x1, y1, x2, y2) in enumerate(kept):
        h = max(8.0, y2 - y1)
        pad_top = max(2.0, h * 0.05)
        pad_bot = max(2.0, h * 0.09)
        pad_x = max(4.0, h * 0.14)
        for oidx, (ox1, oy1, ox2, oy2) in enumerate(kept):
            if oidx == idx:
                continue
            if min(x2, ox2) - max(x1, ox1) > 10.0:
                if oy2 <= y1:
                    pad_top = min(pad_top, max(0.0, (y1 - oy2) * 0.35))
                if oy1 >= y2:
                    pad_bot = min(pad_bot, max(0.0, (oy1 - y2) * 0.35))
        nx1 = max(0.0, x1 - pad_x)
        nx2 = min(float(img_w - 1), x2 + pad_x)
        ny1 = max(0.0, y1 - pad_top)
        ny2 = min(float(img_h - 1), y2 + pad_bot)
        out_boxes.append(np.array([[nx1, ny1], [nx2, ny1], [nx2, ny2], [nx1, ny2]], dtype=np.float32))
    return out_boxes


def _script_counts(text: str) -> tuple[int, int, int]:
    deva = sum(1 for c in text if "\u0900" <= c <= "\u097f")
    kn = sum(1 for c in text if "\u0c80" <= c <= "\u0cff")
    latin = sum(1 for c in text if ("a" <= c <= "z") or ("A" <= c <= "Z") or c.isdigit())
    return deva, kn, latin


def _choose_crop_text(candidates: dict[str, tuple[str, float]]) -> str:
    en_txt, en_c = candidates.get("english", ("", 0.0))
    hi_txt, hi_c = candidates.get("hindi", ("", 0.0))
    kn_txt, kn_c = candidates.get("kannada", ("", 0.0))

    _, _, en_lat = _script_counts(en_txt)
    hi_deva, _, hi_lat = _script_counts(hi_txt)
    _, kn_cnt, kn_lat = _script_counts(kn_txt)

    if kn_cnt < 2 and hi_deva < 2 and en_txt.strip() and en_c >= 0.45:
        return en_txt.strip()

    kn_score = kn_c * (kn_cnt * 1.4 + kn_lat * 0.8) if kn_cnt >= 1 and kn_c >= 0.55 else 0.0
    hi_score = hi_c * (hi_deva * 1.4 + hi_lat * 0.8) if hi_deva >= 1 and hi_c >= 0.55 else 0.0
    en_score = en_c * max(en_lat, 1) * 0.9 if en_txt.strip() else 0.0

    if kn_score > hi_score and kn_score >= en_score:
        return kn_txt.strip()
    if hi_score >= en_score and hi_score > 0.0:
        return hi_txt.strip()

    ordered = sorted(
        ((txt.strip(), conf) for txt, conf in candidates.values() if txt and txt.strip()),
        key=lambda item: item[1],
        reverse=True,
    )
    if ordered and ordered[0][1] >= 0.35:
        return ordered[0][0]
    return ""


def ocr_image_array(img_rgb: np.ndarray) -> str:
    """Run offline English + Hindi (PP-OCRv5) + Kannada ONNX OCR on an RGB numpy array."""
    if not is_ocr_available():
        return _ocr_with_tesseract_fallback(img_rgb)

    det_engine = _get_det_engine()
    if det_engine is None:
        return ""

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    pre_img, ratio_h, ratio_w = det_engine.preprocess(img_bgr)
    pre_img, _ = det_engine.maybe_add_letterbox(
        pre_img, {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
    )
    dt_boxes, _ = det_engine.auto_text_det(pre_img)
    if not dt_boxes:
        return ""

    skew = _estimate_skew_deg(dt_boxes)
    if abs(skew) >= 0.35:
        deskewed = _deskew_bgr(img_bgr, skew)
        pre_img, ratio_h, ratio_w = det_engine.preprocess(deskewed)
        pre_img, _ = det_engine.maybe_add_letterbox(
            pre_img, {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
        )
        deskew_boxes, _ = det_engine.auto_text_det(pre_img)
        if deskew_boxes:
            dt_boxes = deskew_boxes

    merged_boxes = _merge_diacritic_boxes(dt_boxes, pre_img.shape[0], pre_img.shape[1])
    if not merged_boxes:
        return ""

    crops = det_engine.get_crop_img_list(pre_img, merged_boxes)
    if not crops:
        return ""

    per_lang: dict[str, list[tuple[str, float]]] = {}
    en_engine = _get_ocr_engine("english")
    if en_engine is not None:
        en_res, _ = en_engine.text_rec(crops)
        per_lang["english"] = [(str(t or ""), float(c or 0.0)) for t, c in (en_res or [])]

    hi_engine = _get_ocr_engine("hindi")
    if hi_engine is not None:
        hi_res, _ = hi_engine.text_rec(crops)
        per_lang["hindi"] = [(str(t or ""), float(c or 0.0)) for t, c in (hi_res or [])]

    kn_rec = _get_kannada_recognizer()
    if kn_rec is not None:
        per_lang["kannada"] = kn_rec.recognize_crops(crops)

    if not per_lang:
        return ""

    lines: list[str] = []
    for idx in range(len(crops)):
        crop_candidates = {
            lang: res_list[idx]
            for lang, res_list in per_lang.items()
            if idx < len(res_list)
        }
        chosen = _choose_crop_text(crop_candidates)
        if chosen:
            lines.append(chosen)
    return "\n".join(lines).strip()


def _ocr_with_tesseract_fallback(img_rgb: np.ndarray) -> str:
    try:
        import pytesseract

        img = Image.fromarray(img_rgb)
        for lang in ("hin+eng", "kan+eng", "eng"):
            try:
                txt = pytesseract.image_to_string(img, lang=lang).strip()
                if txt:
                    return txt
            except Exception:
                continue
    except Exception:
        pass
    return ""


def ocr_pdf_page(page: fitz.Page, dpi: int = 200) -> str:
    """Render a PyMuPDF page to RGB pixels and extract text via offline OCR."""
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return ocr_image_array(arr)
