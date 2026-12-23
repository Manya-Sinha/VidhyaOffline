import io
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

STT_MODEL_DIR = PROJECT_ROOT / "backend" / "models" / "faster-whisper-base"

LANGUAGE_SUPPORT: dict[str, dict[str, str]] = {
    "English": {"code": "en", "stt": "supported", "note": ""},
    "Hindi": {"code": "hi", "stt": "supported", "note": ""},
    "Kannada": {
        "code": "kn",
        "stt": "limited",
        "note": "Offline Whisper-base has limited accuracy for Kannada; please review the transcribed text before sending.",
    },
    "Tamil": {
        "code": "ta",
        "stt": "limited",
        "note": "Offline Whisper-base has limited accuracy for Tamil; please review the transcribed text before sending.",
    },
    "Telugu": {
        "code": "te",
        "stt": "limited",
        "note": "Offline Whisper-base has limited accuracy for Telugu; please review the transcribed text before sending.",
    },
    "Malayalam": {
        "code": "ml",
        "stt": "limited",
        "note": "Offline Whisper-base has limited accuracy for Malayalam; please review the transcribed text before sending.",
    },
}

_stt_lock = threading.Lock()
_stt_model = None
_tts_lock = threading.Lock()


class TtsRequest(BaseModel):
    text: str
    language: str = "English"


def _get_stt_model():
    global _stt_model
    if _stt_model is not None:
        return _stt_model

    if not (STT_MODEL_DIR / "model.bin").is_file():
        raise RuntimeError(
            "Local offline speech model is not installed at backend/models/faster-whisper-base."
        )

    with _stt_lock:
        if _stt_model is not None:
            return _stt_model
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from faster_whisper import WhisperModel

        _stt_model = WhisperModel(
            str(STT_MODEL_DIR),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        return _stt_model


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

    if sample_rate != 16000 and len(audio) > 0:
        factor = gcd(sample_rate, 16000)
        audio = resample_poly(audio, 16000 // factor, sample_rate // factor).astype(np.float32)

    return np.ascontiguousarray(audio, dtype=np.float32)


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
    if not lang_info:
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
    stt_ready = (STT_MODEL_DIR / "model.bin").is_file()
    voices = _list_local_tts_voices()
    tts_languages = [
        lang
        for lang in LANGUAGE_SUPPORT
        if _find_tts_voice_for_language(voices, lang) is not None
    ]
    return {
        "sttAvailable": stt_ready,
        "sttEngine": "faster-whisper-base (offline CPU int8)",
        "languages": LANGUAGE_SUPPORT,
        "ttsAvailable": len(tts_languages) > 0,
        "ttsLanguages": tts_languages,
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
        audio = _decode_wav_to_16k_mono(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if len(audio) < 1600 or float(np.max(np.abs(audio))) < 1e-4:
        return {
            "text": "",
            "language": language,
            "languageCode": lang_info["code"],
            "supportLevel": lang_info["stt"],
            "warning": "No speech was detected in the recording. Check your microphone and try again.",
        }

    try:
        model = _get_stt_model()
        segments, _info = model.transcribe(
            audio,
            language=lang_info["code"],
            beam_size=3,
            vad_filter=False,
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Offline speech transcription failed: {exc}") from exc

    return {
        "text": transcript,
        "language": language,
        "languageCode": lang_info["code"],
        "supportLevel": lang_info["stt"],
        "warning": lang_info["note"] if transcript else "Could not recognize clear speech. Please try again.",
    }


@router.post("/api/speech/tts")
async def synthesize_speech(req: TtsRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text provided for speech synthesis.")

    voices = _list_local_tts_voices()
    voice_id = _find_tts_voice_for_language(voices, req.language)
    if not voice_id:
        raise HTTPException(
            status_code=422,
            detail=(
                f"No local offline text-to-speech voice is installed on this computer for {req.language}. "
                "Local English speech output is supported."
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
