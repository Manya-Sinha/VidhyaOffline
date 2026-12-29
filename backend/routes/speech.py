import gc
import io
import json
import os
import tempfile
import threading
import wave
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from scipy.signal import resample_poly

from ..db import PROJECT_ROOT

router = APIRouter()

TARGET_SAMPLE_RATE = 16000
EDGE_PAD_SAMPLES = int(0.25 * TARGET_SAMPLE_RATE)
INDIC_MAX_CHUNK_SECONDS = 18.0
INDIC_MIN_CHUNK_SECONDS = 10.0
STT_SMALL_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "faster-whisper-small"
STT_BASE_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "faster-whisper-base"
STT_MODEL_DIR = STT_BASE_MODEL_DIR
INDICCONFORMER_MULTILINGUAL_DIR = PROJECT_ROOT / "backend" / "models" / "indic-conformer-600m-multilingual-onnx"
INDICCONFORMER_DIR = PROJECT_ROOT / "backend" / "models" / "indicconformer"
PIPER_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "piper"
CTC_BLANK_GLOBAL_ID = 5632

LANGUAGE_SUPPORT: dict[str, dict[str, Any]] = {
    "English": {"code": "en", "indic": None, "stt": "supported", "tts": True, "note": ""},
    "Hindi": {"code": "hi", "indic": "hi", "stt": "supported", "tts": True, "note": ""},
    "Hinglish": {
        "code": "hi",
        "indic": "hi",
        "stt": "supported",
        "tts": True,
        "note": "Mixed Hindi + English speech transcribes into Devanagari/Hindi script; review or tweak English terms before sending.",
    },
    "Kannada": {
        "code": "kn",
        "indic": "kn",
        "stt": "limited",
        "tts": True,
        "note": "Offline Whisper-base has limited accuracy for Kannada; please review the transcribed text before sending.",
    },
    "Tamil": {
        "code": "ta",
        "indic": "ta",
        "stt": "limited",
        "tts": True,
        "note": "Offline Whisper-base has limited accuracy for Tamil; please review the transcribed text before sending.",
    },
    "Telugu": {
        "code": "te",
        "indic": "te",
        "stt": "limited",
        "tts": True,
        "note": "Offline Whisper-base has limited accuracy for Telugu; please review the transcribed text before sending.",
    },
    "Malayalam": {
        "code": "ml",
        "indic": "ml",
        "stt": "limited",
        "tts": True,
        "note": "Offline Whisper-base has limited accuracy for Malayalam; please review the transcribed text before sending.",
    },
}

_WHISPER_PROMPTS: dict[str, str] = {
    "hi": "स्कूल प्रश्न: विज्ञान, गणित, इतिहास, प्रकाश संश्लेषण, कोशिका, परमाणु, संविधान।",
    "en": "School student question on science, mathematics, history, geography, photosynthesis, quadratic equations, computer science.",
}

_whisper_model_label = "faster-whisper-base (int8)"

_stt_lock = threading.Lock()
_whisper_model = None
_multilingual_indic: dict[str, Any] | None = None
_indic_recognizers: dict[str, Any] = {}
_tts_lock = threading.Lock()
_piper_voices: dict[str, Any] = {}


def _resolve_piper_voice_path(lang_code: str) -> Path | None:
    if not PIPER_MODEL_DIR.is_dir():
        return None
    prefixes = ("hi_IN", "hi-") if lang_code == "hi" else (f"{lang_code}_", f"{lang_code}-")
    for onnx_path in sorted(PIPER_MODEL_DIR.glob("*.onnx")):
        if any(onnx_path.name.startswith(pref) for pref in prefixes):
            return onnx_path
    return None


def _synthesize_with_piper(text: str, lang_code: str) -> bytes | None:
    model_path = _resolve_piper_voice_path(lang_code)
    if model_path is None:
        return None
    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice  # type: ignore

    with _tts_lock:
        voice = _piper_voices.get(lang_code)
        if voice is None:
            voice = PiperVoice.load(str(model_path))
            _piper_voices[lang_code] = voice
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            voice.synthesize_wav(text[:2500], wf)
        return buf.getvalue()


class TtsRequest(BaseModel):
    text: str
    language: str = "English"


def _load_multilingual_indic_languages() -> dict[str, dict[str, Any]]:
    lang_file = INDICCONFORMER_MULTILINGUAL_DIR / "languages.json"
    if not lang_file.is_file():
        return {}
    try:
        data = json.loads(lang_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _is_multilingual_indic_ready(lang_code: str | None = None) -> bool:
    required = (
        INDICCONFORMER_MULTILINGUAL_DIR / "encoder.onnx",
        INDICCONFORMER_MULTILINGUAL_DIR / "ctc_decoder.onnx",
        INDICCONFORMER_MULTILINGUAL_DIR / "languages.json",
        INDICCONFORMER_MULTILINGUAL_DIR / "mel_filters.f32",
    )
    if not all(p.is_file() for p in required):
        return False
    if lang_code is None:
        return True
    return lang_code in _load_multilingual_indic_languages()


def _resolve_indic_files(lang_code: str) -> tuple[Path, Path] | None:
    """Return (model.int8.onnx, tokens.txt) for a legacy per-language IndicConformer fallback."""
    lang_dir = INDICCONFORMER_DIR / lang_code
    model_path = lang_dir / "model.int8.onnx"
    if not model_path.is_file():
        return None
    for candidate in (lang_dir / "tokens.txt", INDICCONFORMER_DIR / "tokens.txt"):
        if candidate.is_file():
            return model_path, candidate
    return None


def _installed_indic_codes() -> list[str]:
    codes: set[str] = set()
    if _is_multilingual_indic_ready():
        codes.update(_load_multilingual_indic_languages().keys())
    if INDICCONFORMER_DIR.is_dir():
        for child in sorted(INDICCONFORMER_DIR.iterdir()):
            if child.is_dir() and _resolve_indic_files(child.name) is not None:
                codes.add(child.name)
    return sorted(codes)


def _evict_other_stt_models(keep: str) -> None:
    """Keep only one STT model family resident in RAM so 4-8 GB laptops stay within budget alongside Ollama."""
    global _whisper_model, _multilingual_indic
    evicted = False
    if keep != "whisper" and _whisper_model is not None:
        _whisper_model = None
        evicted = True
    if keep != "indic_multilingual" and _multilingual_indic is not None:
        _multilingual_indic = None
        evicted = True
    for code in list(_indic_recognizers.keys()):
        if f"indic:{code}" != keep:
            _indic_recognizers.pop(code, None)
            evicted = True
    if evicted:
        gc.collect()


def _resolve_whisper_model_dir() -> tuple[Path | None, str]:
    if (STT_SMALL_MODEL_DIR / "model.bin").is_file():
        return STT_SMALL_MODEL_DIR, "faster-whisper-small (int8)"
    if (STT_BASE_MODEL_DIR / "model.bin").is_file():
        return STT_BASE_MODEL_DIR, "faster-whisper-base (int8)"
    return None, "faster-whisper-base (int8)"


def _get_whisper_model():
    global _whisper_model, _whisper_model_label
    model_dir, label = _resolve_whisper_model_dir()
    if _whisper_model is not None and _whisper_model_label == label:
        return _whisper_model

    if model_dir is None:
        raise RuntimeError(
            "Local offline Whisper fallback model is not installed at backend/models/faster-whisper-small or faster-whisper-base."
        )

    _evict_other_stt_models(keep="whisper")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from faster_whisper import WhisperModel

    threads = min(4, max(2, os.cpu_count() or 2))
    _whisper_model = WhisperModel(
        str(model_dir),
        device="cpu",
        compute_type="int8",
        cpu_threads=threads,
        local_files_only=True,
    )
    _whisper_model_label = label
    return _whisper_model


def _get_indic_recognizer(lang_code: str):
    existing = _indic_recognizers.get(lang_code)
    if existing is not None:
        return existing

    files = _resolve_indic_files(lang_code)
    if files is None:
        return None

    import sherpa_onnx

    model_path, tokens_path = files
    _evict_other_stt_models(keep=f"indic:{lang_code}")
    threads = min(4, max(2, os.cpu_count() or 2))
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_path),
        tokens=str(tokens_path),
        num_threads=threads,
        provider="cpu",
    )
    _indic_recognizers[lang_code] = recognizer
    return recognizer


def _decode_wav_to_16k_mono(wav_bytes: bytes) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise ValueError("Uploaded audio must be a valid WAV recording.") from exc

    if not frames:
        raise ValueError("Recorded audio is empty.")

    if sample_width == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 1:
        audio = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes.")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != TARGET_SAMPLE_RATE and len(audio) > 0:
        factor = gcd(sample_rate, TARGET_SAMPLE_RATE)
        audio = resample_poly(audio, TARGET_SAMPLE_RATE // factor, sample_rate // factor).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


def _preprocess_audio_for_stt(audio: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Measure clipping/noise floor, remove DC offset, trim dead silence, normalize, and pad edges."""
    if len(audio) == 0:
        return audio, {
            "durationSec": 0.0,
            "peak": 0.0,
            "rms": 0.0,
            "snrRatio": 0.0,
            "clipped": False,
            "tooQuiet": True,
            "hasSpeech": False,
        }

    raw = audio.astype(np.float32)
    duration_sec = round(len(raw) / TARGET_SAMPLE_RATE, 2)
    raw_peak = float(np.max(np.abs(raw)))
    clip_ratio = float(np.mean(np.abs(raw) >= 0.99))

    centered = raw - float(np.mean(raw))
    centered_peak = float(np.max(np.abs(centered)))
    rms = float(np.sqrt(np.mean(np.square(centered))))

    frame = int(0.02 * TARGET_SAMPLE_RATE)
    n_frames = len(centered) // frame
    snr_ratio = 0.0
    active_ratio = 0.0
    has_speech = centered_peak >= 1e-4
    rms_frames = None

    if n_frames >= 3:
        frames = centered[: n_frames * frame].reshape(n_frames, frame)
        rms_frames = np.sqrt(np.mean(frames * frames, axis=1))
        noise_floor = max(1e-6, float(np.percentile(rms_frames, 20)))
        p95 = float(np.percentile(rms_frames, 95))
        snr_ratio = p95 / noise_floor
        # Measure modulation relative to recording scale so ultra-quiet real speech isn't dropped.
        rel_thresh = max(p95 * 0.08, noise_floor * 2.2)
        active = rms_frames > rel_thresh
        active_ratio = float(np.mean(active))
        # Reject steady fan hum / 60Hz tone / flat static before CTC hallucinations occur.
        if (snr_ratio < 1.35 and active_ratio < 0.02 and p95 < 0.02) or centered_peak < 1e-4:
            has_speech = False

    clipped = clip_ratio > 0.001 or int(np.sum(np.abs(raw) >= 0.99)) >= 32
    too_quiet = centered_peak < 0.012 or rms < 0.0015

    # Normalize quiet clean speech up toward -3 dBFS without over-amplifying low-SNR noise.
    normalized = centered
    if centered_peak > 1e-4 and centered_peak < 0.5:
        if snr_ratio >= 5.0:
            max_gain = 64.0
        elif snr_ratio >= 2.5:
            max_gain = 8.0
        else:
            max_gain = 4.0
        gain = min(max_gain, 0.707 / centered_peak)
        normalized = np.clip(centered * gain, -1.0, 1.0)
    elif centered_peak > 0.98:
        normalized = np.clip(centered * (0.95 / centered_peak), -1.0, 1.0)

    # Trim only extended dead digital silence (>0.4s) after normalization so quiet syllables aren't clipped.
    if has_speech and len(normalized) > TARGET_SAMPLE_RATE and n_frames >= 3:
        norm_frames = normalized[: n_frames * frame].reshape(n_frames, frame)
        norm_rms = np.sqrt(np.mean(norm_frames * norm_frames, axis=1))
        norm_peak = float(np.max(np.abs(normalized)))
        sil_thresh = max(0.0015, norm_peak * 0.01)
        speech_idx = np.flatnonzero(norm_rms > sil_thresh)
        if speech_idx.size > 0:
            margin = int(0.4 * TARGET_SAMPLE_RATE)
            s0 = max(0, int(speech_idx[0]) * frame - margin)
            s1 = min(len(normalized), int(speech_idx[-1] + 1) * frame + margin)
            if s1 - s0 >= int(0.35 * TARGET_SAMPLE_RATE):
                normalized = normalized[s0:s1]

    # Ensure 250ms silence border only if leading/trailing samples aren't already quiet padded.
    pad = np.zeros(EDGE_PAD_SAMPLES, dtype=np.float32)
    head_already_quiet = len(normalized) > int(0.15 * TARGET_SAMPLE_RATE) and float(np.max(np.abs(normalized[: int(0.15 * TARGET_SAMPLE_RATE)]))) < 1e-3
    tail_already_quiet = len(normalized) > int(0.15 * TARGET_SAMPLE_RATE) and float(np.max(np.abs(normalized[-int(0.15 * TARGET_SAMPLE_RATE) :]))) < 1e-3
    head_pad = pad[:0] if head_already_quiet else pad
    tail_pad = pad[:0] if tail_already_quiet else pad
    padded = np.ascontiguousarray(np.concatenate([head_pad, normalized, tail_pad]), dtype=np.float32)

    stats = {
        "durationSec": duration_sec,
        "peak": round(raw_peak, 4),
        "rms": round(rms, 4),
        "snrRatio": round(snr_ratio, 2),
        "clipped": clipped,
        "tooQuiet": too_quiet,
        "hasSpeech": has_speech,
    }
    return padded, stats


def _get_multilingual_indic() -> dict[str, Any] | None:
    global _multilingual_indic
    if _multilingual_indic is not None:
        return _multilingual_indic
    if not _is_multilingual_indic_ready():
        return None

    import onnxruntime as ort

    _evict_other_stt_models(keep="indic_multilingual")
    threads = min(4, max(2, os.cpu_count() or 2))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads

    enc_sess = ort.InferenceSession(
        str(INDICCONFORMER_MULTILINGUAL_DIR / "encoder.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    ctc_sess = ort.InferenceSession(
        str(INDICCONFORMER_MULTILINGUAL_DIR / "ctc_decoder.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    langs_meta = _load_multilingual_indic_languages()

    mel_raw = np.fromfile(str(INDICCONFORMER_MULTILINGUAL_DIR / "mel_filters.f32"), dtype=np.float32)
    mel_257_80 = mel_raw.reshape(257, 80)
    if mel_257_80[:30, 0].sum() > mel_257_80[-30:, 0].sum() and mel_257_80[-60:, -1].sum() > mel_257_80[:30, -1].sum():
        fb_257_80 = mel_257_80
    else:
        fb_257_80 = mel_raw.reshape(80, 257).T

    win_400 = np.hanning(400).astype(np.float32)
    pad_left = (512 - 400) // 2
    win_512 = np.zeros(512, dtype=np.float32)
    win_512[pad_left : pad_left + 400] = win_400

    _multilingual_indic = {
        "enc_sess": enc_sess,
        "ctc_sess": ctc_sess,
        "enc_audio_key": enc_sess.get_inputs()[0].name,
        "enc_len_key": enc_sess.get_inputs()[1].name,
        "ctc_in_key": ctc_sess.get_inputs()[0].name,
        "langs_meta": langs_meta,
        "fb_257_80": fb_257_80,
        "win_512": win_512,
    }
    return _multilingual_indic


def _extract_nemo_mel_features(
    audio: np.ndarray,
    fb_257_80: np.ndarray,
    win_512: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Match AI4Bharat IndicConformer NeMo 80-bin log-mel preprocessing without PyTorch."""
    x = audio.astype(np.float32)
    if len(x) > 1:
        x = np.concatenate([[x[0]], x[1:] - np.float32(0.97) * x[:-1]])
    x = np.pad(x, (256, 256), mode="reflect")
    hop = 160
    n_frames = 1 + (len(x) - 512) // hop
    strides = (x.strides[0] * hop, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, 512), strides=strides).copy()
    frames *= win_512[None, :]
    spec = np.fft.rfft(frames, n=512, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel = np.log((power @ fb_257_80) + np.float32(2.0 ** -24))
    mean = mel.mean(axis=0, keepdims=True)
    std = mel.std(axis=0, ddof=0, keepdims=True)
    mel = (mel - mean) / (std + np.float32(1e-5))
    feat = mel.T[None, :, :].astype(np.float32)
    sig_len = np.array([feat.shape[2]], dtype=np.int64)
    return feat, sig_len


def _split_audio_for_indic(audio: np.ndarray) -> list[np.ndarray]:
    """Split long utterances at quiet energy frames so Conformer CMVN and RAM stay bounded."""
    max_samples = int(INDIC_MAX_CHUNK_SECONDS * TARGET_SAMPLE_RATE)
    if len(audio) <= max_samples:
        return [audio]

    min_samples = int(INDIC_MIN_CHUNK_SECONDS * TARGET_SAMPLE_RATE)
    hop = int(0.02 * TARGET_SAMPLE_RATE)
    win = int(0.08 * TARGET_SAMPLE_RATE)
    pad = np.zeros(int(0.12 * TARGET_SAMPLE_RATE), dtype=np.float32)

    chunks: list[np.ndarray] = []
    start = 0
    total = len(audio)
    while start < total:
        if total - start <= max_samples:
            tail = audio[start:]
            chunks.append(np.concatenate([pad, tail]) if start > 0 else tail)
            break

        search_lo = start + min_samples
        search_hi = min(total, start + max_samples)
        best_split = search_hi
        best_energy = float("inf")
        pos = search_lo
        while pos + win <= search_hi:
            energy = float(np.mean(np.square(audio[pos : pos + win])))
            if energy < best_energy:
                best_energy = energy
                best_split = pos + win // 2
            pos += hop

        seg = audio[start:best_split]
        if start > 0:
            chunks.append(np.concatenate([pad, seg, pad]))
        else:
            chunks.append(np.concatenate([seg, pad]))
        start = best_split
    return chunks


def _decode_indic_chunk(bundle: dict[str, Any], meta: dict[str, Any], chunk: np.ndarray) -> str:
    feat, sig_len = _extract_nemo_mel_features(chunk, bundle["fb_257_80"], bundle["win_512"])
    if feat.shape[2] < 1:
        return ""
    enc_out = bundle["enc_sess"].run(
        None,
        {bundle["enc_audio_key"]: feat, bundle["enc_len_key"]: sig_len},
    )[0]
    logits = bundle["ctc_sess"].run(None, {bundle["ctc_in_key"]: enc_out})[0]

    ids = meta["ids"]
    tokens = meta["tokens"]
    pred_idx = np.argmax(logits[0][:, ids], axis=-1).tolist()
    blank_indices = {
        i
        for i, (gid, tok) in enumerate(zip(ids, tokens))
        if gid == CTC_BLANK_GLOBAL_ID or tok in ("<blk>", "")
    }
    pieces: list[str] = []
    prev: int | None = None
    for idx in pred_idx:
        if idx != prev and idx not in blank_indices:
            tok = tokens[idx]
            if tok != "<unk>":
                pieces.append(tok)
        prev = idx
    return "".join(pieces).replace("\u2581", " ").strip()


def _transcribe_with_multilingual_indic(audio: np.ndarray, lang_code: str) -> str | None:
    bundle = _get_multilingual_indic()
    if bundle is None:
        return None
    meta = bundle["langs_meta"].get(lang_code)
    if not meta:
        return None

    chunks = _split_audio_for_indic(audio)
    parts = [text for text in (_decode_indic_chunk(bundle, meta, chunk) for chunk in chunks) if text]
    return " ".join(parts).strip()


def _transcribe_with_indicconformer(audio: np.ndarray, lang_code: str) -> str | None:
    recognizer = _get_indic_recognizer(lang_code)
    if recognizer is None:
        return None
    stream = recognizer.create_stream()
    stream.accept_waveform(TARGET_SAMPLE_RATE, audio)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def _transcribe_with_whisper(audio: np.ndarray, lang_code: str, peak: float) -> str:
    model = _get_whisper_model()
    prompt = _WHISPER_PROMPTS.get(lang_code)
    beam_size = 3 if lang_code == "en" else 2

    def _run(use_vad: bool) -> str:
        kwargs: dict[str, Any] = {
            "language": lang_code,
            "beam_size": beam_size,
            "vad_filter": use_vad,
            "condition_on_previous_text": False,
            "no_repeat_ngram_size": 3,
        }
        if prompt:
            kwargs["initial_prompt"] = prompt
        if use_vad:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": 400, "speech_pad_ms": 200}
        segments, _info = model.transcribe(audio, **kwargs)
        return " ".join(seg.text.strip() for seg in segments).strip()

    transcript = _run(use_vad=True)
    # Retry without VAD if VAD clipped a very brief or soft utterance that still has measurable signal.
    if not transcript and peak >= 0.003:
        transcript = _run(use_vad=False)
    return transcript


def _list_local_tts_voices() -> list[dict[str, Any]]:
    try:
        import pythoncom  # type: ignore
    except ImportError:
        pythoncom = None

    with _tts_lock:
        if pythoncom is not None:
            pythoncom.CoInitialize()
        try:
            import pyttsx3

            engine = pyttsx3.init()
            voices = []
            for v in engine.getProperty("voices") or []:
                langs = [str(x).lower() for x in (getattr(v, "languages", None) or [])]
                voices.append({"id": v.id, "name": v.name, "languages": langs})
            engine.stop()
            return voices
        except Exception:
            return []
        finally:
            if pythoncom is not None:
                pythoncom.CoUninitialize()


def _find_tts_voice_for_language(voices: list[dict[str, Any]], language: str) -> str | None:
    lang_info = LANGUAGE_SUPPORT.get(language)
    if not lang_info or not lang_info.get("tts"):
        return None
    code = lang_info["code"]
    lang_lower = language.lower()
    for voice in voices:
        name_lower = (voice.get("name") or "").lower()
        langs = voice.get("languages") or []
        if any(l.startswith(code) for l in langs) or lang_lower in name_lower:
            return voice["id"]
    return None


@router.get("/api/speech/capabilities")
async def speech_capabilities():
    whisper_dir, whisper_label = _resolve_whisper_model_dir()
    whisper_ready = whisper_dir is not None
    multilingual_ready = _is_multilingual_indic_ready()
    indic_codes = _installed_indic_codes()
    stt_ready = whisper_ready or len(indic_codes) > 0

    languages_payload: dict[str, dict[str, str]] = {}
    for lang, info in LANGUAGE_SUPPORT.items():
        indic_code = info.get("indic")
        has_indic = bool(indic_code and indic_code in indic_codes)
        stt_level = "supported" if (lang == "English" or has_indic or info["stt"] == "supported") else info["stt"]
        note = info["note"]
        if has_indic and lang == "Hinglish" and multilingual_ready:
            note = "Using local AI4Bharat IndicConformer Multilingual (ONNX int8); mixed English words appear in Devanagari, so review or edit before sending."
        elif has_indic and lang in {"Kannada", "Tamil", "Telugu", "Malayalam"}:
            note = (
                "Offline voice input ready via local AI4Bharat IndicConformer Multilingual (ONNX int8)."
                if multilingual_ready
                else "Using local AI4Bharat IndicConformer (ONNX int8)."
            )
        languages_payload[lang] = {
            "code": info["code"],
            "stt": stt_level,
            "note": note,
        }

    voices = _list_local_tts_voices()
    installed_piper_packs: list[str] = []
    if PIPER_MODEL_DIR.is_dir():
        installed_piper_packs = sorted(p.stem for p in PIPER_MODEL_DIR.glob("*.onnx"))

    tts_languages = [
        lang
        for lang, info in LANGUAGE_SUPPORT.items()
        if info.get("tts")
        and (
            _resolve_piper_voice_path(info["code"]) is not None
            or _find_tts_voice_for_language(voices, lang) is not None
        )
    ]
    tts_engines = []
    if installed_piper_packs:
        tts_engines.append(f"Piper optional offline TTS ({', '.join(installed_piper_packs)})")
    if voices:
        tts_engines.append("Windows SAPI5 (pyttsx3)")

    if multilingual_ready and whisper_ready:
        primary_engine = f"AI4Bharat IndicConformer 600M Multilingual (ONNX int8) + {whisper_label}"
    elif multilingual_ready:
        primary_engine = "AI4Bharat IndicConformer 600M Multilingual (ONNX int8)"
    elif indic_codes and whisper_ready:
        primary_engine = f"AI4Bharat IndicConformer (sherpa-onnx int8) + {whisper_label}"
    elif indic_codes:
        primary_engine = "AI4Bharat IndicConformer (sherpa-onnx int8)"
    else:
        primary_engine = whisper_label

    return {
        "sttAvailable": stt_ready,
        "sttEngine": primary_engine,
        "sttFallback": whisper_label if whisper_ready else None,
        "indicLanguages": indic_codes,
        "languages": languages_payload,
        "ttsAvailable": len(tts_languages) > 0,
        "ttsOptional": True,
        "ttsLanguages": tts_languages,
        "ttsEngine": " + ".join(tts_engines) if tts_engines else None,
    }


@router.post("/api/speech/transcribe")
async def transcribe_speech(
    file: UploadFile = File(...),
    language: str = Form(default="English"),
):
    lang_info = LANGUAGE_SUPPORT.get(language)
    if not lang_info:
        raise HTTPException(
            status_code=400,
            detail=f"Offline speech recognition does not support '{language}'. Supported languages: {', '.join(LANGUAGE_SUPPORT)}.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) < 44:
        raise HTTPException(status_code=400, detail="Recording was too short. Please speak clearly and try again.")

    try:
        decoded_audio = _decode_wav_to_16k_mono(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    audio, audio_stats = _preprocess_audio_for_stt(decoded_audio)
    if len(decoded_audio) < 1600 or not audio_stats.get("hasSpeech", True):
        return {
            "text": "",
            "language": language,
            "languageCode": lang_info["code"],
            "engine": None,
            "usedFallback": False,
            "supportLevel": lang_info["stt"],
            "warning": "No clear speech was detected in the recording. Check your microphone and try again.",
            "audioStats": audio_stats,
        }

    lang_code = lang_info["code"]
    indic_code = lang_info.get("indic")
    _, whisper_label = _resolve_whisper_model_dir()
    transcript = ""
    engine_used = whisper_label
    used_fallback = False
    indic_error: str | None = None

    has_multi = bool(indic_code and _is_multilingual_indic_ready(indic_code))
    has_legacy = bool(indic_code and _resolve_indic_files(indic_code) is not None)

    with _stt_lock:
        if has_multi:
            try:
                multi_text = _transcribe_with_multilingual_indic(audio, indic_code)
                if multi_text is not None:
                    transcript = multi_text
                    engine_used = f"indicconformer-multilingual-{indic_code} (ONNX int8)"
            except Exception as exc:
                indic_error = str(exc)

        if not transcript and has_legacy:
            try:
                indic_text = _transcribe_with_indicconformer(audio, indic_code)
                if indic_text is not None:
                    transcript = indic_text
                    engine_used = f"indicconformer-{indic_code} (sherpa-onnx int8)"
            except Exception as exc:
                indic_error = str(exc)

        # Fall back to local Whisper if IndicConformer isn't installed, errored, or returned empty.
        if not transcript:
            try:
                if has_multi or has_legacy:
                    used_fallback = True
                transcript = _transcribe_with_whisper(audio, lang_code, audio_stats["peak"])
                engine_used = _whisper_model_label
            except RuntimeError as exc:
                if indic_error:
                    raise HTTPException(status_code=503, detail=f"Speech recognition failed ({indic_error}); fallback unavailable: {exc}") from exc
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Offline speech transcription failed: {exc}") from exc

    warnings: list[str] = []
    if audio_stats["clipped"]:
        warnings.append("Microphone audio clipped slightly; try speaking a bit softer or moving back from the mic.")
    elif audio_stats["tooQuiet"]:
        warnings.append("Audio level was very low; if words are missing, speak closer to the microphone.")
    if used_fallback and indic_error:
        warnings.append("Used fallback speech engine for this recording.")

    if not transcript:
        warnings.append("Could not recognize clear speech. Please try again.")
    elif lang_info["note"] and (lang_info["stt"] != "limited" or not (has_multi or has_legacy)):
        warnings.append(lang_info["note"])
    elif used_fallback and lang_info["stt"] == "limited":
        warnings.append(lang_info["note"])

    support_level = (
        "supported"
        if (lang_info["stt"] == "supported" or has_multi or has_legacy)
        else lang_info["stt"]
    )
    return {
        "text": transcript,
        "language": language,
        "languageCode": lang_code,
        "engine": engine_used,
        "usedFallback": used_fallback,
        "supportLevel": support_level,
        "warning": " ".join(warnings).strip(),
        "audioStats": audio_stats,
    }


@router.post("/api/speech/tts")
async def synthesize_speech(req: TtsRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided for speech synthesis.")

    lang_info = LANGUAGE_SUPPORT.get(req.language, {})
    lang_code = str(lang_info.get("code") or ("hi" if any("\u0900" <= c <= "\u097f" for c in text) else "en"))

    # Prefer local neural Piper TTS when installed for the target language (e.g. Hindi).
    if _resolve_piper_voice_path(lang_code) is not None:
        try:
            audio_bytes = _synthesize_with_piper(text, lang_code)
            if audio_bytes:
                return Response(content=audio_bytes, media_type="audio/wav")
        except Exception:
            # Fall through cleanly to OS SAPI5 fallback if Piper fails.
            pass

    voices = _list_local_tts_voices()
    voice_id = _find_tts_voice_for_language(voices, req.language)
    if not voice_id:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No optional offline read-aloud voice pack is installed for {req.language}. "
                "Showing text only."
            ),
        )

    try:
        import pythoncom  # type: ignore
    except ImportError:
        pythoncom = None

    wav_path = None
    with _tts_lock:
        if pythoncom is not None:
            pythoncom.CoInitialize()
        try:
            import pyttsx3

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name

            engine = pyttsx3.init()
            engine.setProperty("voice", voice_id)
            engine.setProperty("rate", 165)
            engine.save_to_file(text[:2500], wav_path)
            engine.runAndWait()
            engine.stop()
            audio_bytes = Path(wav_path).read_bytes()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Local text-to-speech failed: {exc}") from exc
        finally:
            if wav_path and Path(wav_path).exists():
                Path(wav_path).unlink(missing_ok=True)
            if pythoncom is not None:
                pythoncom.CoUninitialize()

    return Response(content=audio_bytes, media_type="audio/wav")
