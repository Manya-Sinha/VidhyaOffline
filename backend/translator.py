"""Offline multilingual translation helper backed by locally cached NLLB-200 CTranslate2 int8.

Loads the quantized CTranslate2 model on demand and frees it immediately after translating
so CPU-only 4-8 GB RAM laptops keep memory available for Ollama, embeddings, and STT.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MODELS_ROOT = Path(__file__).resolve().parent / "models"
NLLB_CT2_DIR = _MODELS_ROOT / "nllb-200-ct2-int8"

LANGUAGE_META: dict[str, dict[str, Any]] = {
    "Hindi": {
        "nllb_code": "hin_Deva",
        "native_label": "Hindi (हिन्दी)",
        "char_range": ("\u0900", "\u097f"),
    },
    "Kannada": {
        "nllb_code": "kan_Knda",
        "native_label": "Kannada (ಕನ್ನಡ)",
        "char_range": ("\u0c80", "\u0cff"),
    },
    "Tamil": {
        "nllb_code": "tam_Taml",
        "native_label": "Tamil (தமிழ்)",
        "char_range": ("\u0b80", "\u0bff"),
    },
    "Telugu": {
        "nllb_code": "tel_Telu",
        "native_label": "Telugu (తెలుగు)",
        "char_range": ("\u0c00", "\u0c7f"),
    },
    "Malayalam": {
        "nllb_code": "mal_Mlym",
        "native_label": "Malayalam (മലയാളം)",
        "char_range": ("\u0d00", "\u0d7f"),
    },
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
_BOOK_CITE_RE = re.compile(r"\s*\((?:Book|Source):\s*[^)]+?\)\s*$")
_LINE_PREFIX_RE = re.compile(r"^(\s*(?:[-*]|\d+[.)])\s+)(.*)$")
_COLON_NUM_LIST_RE = re.compile(r"^(.*?:)(\s*[\d,\s.\-–]+(?:\([^)]*\))?)$")


def has_target_script(text: str, language: str, min_chars: int = 8) -> bool:
    """Return True if *text* uses the target language's native Unicode script (or no conversion is needed)."""
    meta = LANGUAGE_META.get((language or "").strip())
    if not meta:
        return True
    lo, hi = meta["char_range"]
    count = sum(1 for ch in (text or "") if lo <= ch <= hi)
    return count >= min_chars


def _needs_localization(text: str, language: str) -> bool:
    """Return True when *text* is primarily non-target-script (e.g. English or mixed parenthetical)."""
    meta = LANGUAGE_META.get((language or "").strip())
    if not meta or _should_skip_translation(text):
        return False
    lo, hi = meta["char_range"]
    target_cnt = sum(1 for ch in text if lo <= ch <= hi)
    ascii_cnt = sum(1 for ch in text if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if target_cnt == 0:
        return True
    return (target_cnt / max(1, target_cnt + ascii_cnt)) < 0.45


def is_nllb_available() -> bool:
    """Check whether the local quantized NLLB-200 CTranslate2 model directory is ready."""
    return (
        (NLLB_CT2_DIR / "model.bin").is_file()
        and (
            (NLLB_CT2_DIR / "tokenizer.json").is_file()
            or (NLLB_CT2_DIR / "sentencepiece.bpe.model").is_file()
        )
    )


def _split_segments(text: str, max_len: int = 200) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_len:
        return [cleaned]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    grouped: list[str] = []
    cur = ""
    for sent in sentences:
        if cur and len(cur) + 1 + len(sent) > max_len:
            grouped.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip() if cur else sent
    if cur:
        grouped.append(cur)
    return grouped


def _should_skip_translation(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    if stripped.lower() in {"none", "n/a", "null"}:
        return True
    if stripped.startswith("```"):
        return True
    # Preserve pure numbers, arithmetic formulas, dates, or bare punctuation/symbols
    if not re.search(r"[A-Za-z]{2,}", stripped):
        return True
    return False


def translate_texts(
    texts: list[str],
    target_language: str,
    *,
    src_lang: str = "eng_Latn",
) -> list[str]:
    """Translate a list of English strings into *target_language* using local CTranslate2 NLLB-200."""
    meta = LANGUAGE_META.get((target_language or "").strip())
    if not meta or not texts or not is_nllb_available():
        return list(texts)

    tgt_code = meta["nllb_code"]
    segments: list[str] = []
    item_slices: list[tuple[int, int] | None] = []

    for idx, raw in enumerate(texts):
        text = str(raw or "")
        if not _needs_localization(text, target_language):
            item_slices.append(None)
            continue
        segs = _split_segments(text)
        if not segs:
            item_slices.append(None)
            continue
        start = len(segments)
        segments.extend(segs)
        item_slices.append((start, len(segments)))

    if not segments:
        return list(texts)

    import ctranslate2
    from transformers import AutoTokenizer

    translator = None
    tokenizer = None
    translated_segs: list[str] = []
    try:
        translator = ctranslate2.Translator(
            str(NLLB_CT2_DIR),
            device="cpu",
            inter_threads=1,
            intra_threads=4,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            str(NLLB_CT2_DIR),
            src_lang=src_lang,
            local_files_only=True,
        )
        for batch_start in range(0, len(segments), 8):
            chunk = segments[batch_start : batch_start + 8]
            encoded = [tokenizer.convert_ids_to_tokens(tokenizer.encode(seg)) for seg in chunk]
            results = translator.translate_batch(
                encoded,
                target_prefix=[[tgt_code]] * len(encoded),
                beam_size=2,
                max_decoding_length=180,
            )
            for seg, res in zip(chunk, results):
                hyp_tokens = res.hypotheses[0][1:] if res.hypotheses else []
                decoded = tokenizer.decode(
                    tokenizer.convert_tokens_to_ids(hyp_tokens),
                    skip_special_tokens=True,
                ).strip()
                translated_segs.append(decoded or seg)
    except Exception as exc:
        logger.warning("Offline NLLB translation failed for %s: %s", target_language, exc)
        return list(texts)
    finally:
        del translator
        del tokenizer
        gc.collect()

    out: list[str] = []
    for raw, slc in zip(texts, item_slices):
        if slc is None:
            out.append(str(raw or ""))
        else:
            start, end = slc
            out.append(" ".join(translated_segs[start:end]).strip() or str(raw or ""))
    return out


def translate_markdown_preserving_structure(text: str, target_language: str) -> str:
    """Translate prose lines in Markdown text while preserving code blocks, numeric lists, and citations."""
    if not text or target_language not in LANGUAGE_META or not is_nllb_available():
        return text

    lines = text.splitlines()
    in_fence = False
    line_slots: list[dict[str, Any]] = []
    to_translate: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            line_slots.append({"raw": line, "tr_idx": None})
            continue
        if in_fence or not stripped:
            line_slots.append({"raw": line, "tr_idx": None})
            continue

        # Preserve trailing "(Book: ..., Page N)" citations verbatim
        cite_match = _BOOK_CITE_RE.search(line)
        cite_suffix = cite_match.group(0) if cite_match else ""
        body_no_cite = line[: cite_match.start()] if cite_match else line

        prefix_match = _LINE_PREFIX_RE.match(body_no_cite)
        prefix = prefix_match.group(1) if prefix_match else ""
        content = (prefix_match.group(2) if prefix_match else body_no_cite).strip()

        clean_content = content.replace("**", "").strip()
        if not _needs_localization(clean_content, target_language):
            line_slots.append({"raw": line, "tr_idx": None})
            continue

        # Keep long numeric sequences after a colon (e.g., prime lists) verbatim.
        num_suffix = ""
        list_match = _COLON_NUM_LIST_RE.match(clean_content)
        if list_match and len(re.findall(r"\d+", list_match.group(2))) >= 5:
            text_for_tr = list_match.group(1).rstrip(":").strip()
            num_suffix = f":{list_match.group(2)}"
            is_bold_line = False
        else:
            is_bold_line = content.startswith("**") and content.endswith("**") and content.count("**") == 2
            text_for_tr = clean_content if is_bold_line else content

        tr_idx = len(to_translate)
        to_translate.append(text_for_tr)
        line_slots.append(
            {
                "prefix": prefix,
                "cite": cite_suffix,
                "num_suffix": num_suffix,
                "bold": is_bold_line,
                "tr_idx": tr_idx,
            }
        )

    if not to_translate:
        return text

    translated = translate_texts(to_translate, target_language)
    out_lines: list[str] = []
    for slot in line_slots:
        tr_idx = slot["tr_idx"]
        if tr_idx is None:
            out_lines.append(slot["raw"])
            continue
        piece = translated[tr_idx]
        if slot["bold"]:
            piece = f"**{piece}**"
        out_lines.append(f"{slot['prefix']}{piece}{slot['num_suffix']}{slot['cite']}")
    return "\n".join(out_lines)


async def localize_markdown_answer(text: str, target_language: str) -> str:
    """Async wrapper translating Markdown AI Tutor responses while keeping formatting & citations."""
    clean_lang = (target_language or "English").strip()
    if not text or clean_lang not in LANGUAGE_META or not is_nllb_available():
        return text
    return await asyncio.to_thread(translate_markdown_preserving_structure, text, clean_lang)


async def localize_study_result(data: dict[str, Any], target_language: str) -> dict[str, Any]:
    """Translate user-facing text slots in a study-tool response dict into *target_language*."""
    clean_lang = (target_language or "English").strip()
    if not isinstance(data, dict) or clean_lang not in LANGUAGE_META or not is_nllb_available():
        return data

    slots: list[tuple[Any, Any, str]] = []

    def queue_key(container: dict[str, Any], key: str) -> None:
        val = container.get(key)
        if isinstance(val, str) and _needs_localization(val, clean_lang):
            slots.append((container, key, val))

    queue_key(data, "title")
    queue_key(data, "overview")
    queue_key(data, "explanation")
    queue_key(data, "example")

    for sec in data.get("sections") or []:
        if isinstance(sec, dict):
            queue_key(sec, "heading")
            queue_key(sec, "explanation")
            queue_key(sec, "example_or_syntax")

    for kp in data.get("key_points") or []:
        if isinstance(kp, dict):
            queue_key(kp, "point")

    for de in data.get("definitions_and_examples") or []:
        if isinstance(de, dict):
            queue_key(de, "term")
            queue_key(de, "explanation")

    for card in data.get("cards") or []:
        if isinstance(card, dict):
            queue_key(card, "front")
            queue_key(card, "back")

    for q_list_key in ("questions", "timed_test"):
        for q in data.get(q_list_key) or []:
            if isinstance(q, dict):
                queue_key(q, "question")
                queue_key(q, "explanation")
                opts = q.get("options")
                if isinstance(opts, list):
                    for idx, opt in enumerate(opts):
                        if isinstance(opt, str) and _needs_localization(opt, clean_lang):
                            slots.append((opts, idx, opt))

    for lq in data.get("likely_questions") or []:
        if isinstance(lq, dict):
            queue_key(lq, "question")
            queue_key(lq, "model_answer")

    def walk_mindmap(node: Any) -> None:
        if not isinstance(node, dict):
            return
        queue_key(node, "label")
        queue_key(node, "summary")
        for child in node.get("children") or []:
            walk_mindmap(child)

    walk_mindmap(data.get("root"))

    if not slots:
        return data

    translated = await asyncio.to_thread(translate_texts, [s[2] for s in slots], clean_lang)
    for (container, key_or_idx, _), new_val in zip(slots, translated):
        if new_val:
            container[key_or_idx] = new_val
    return data
