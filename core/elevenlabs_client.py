from __future__ import annotations

import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import requests

from config import AUDIO_DIR, ELEVENLABS_API_KEY, ELEVENLABS_BASE_URL
from core.video_utils import get_audio_duration

_STATUS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_VOICES_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}
_MODELS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def _headers(accept: str = "application/json") -> Dict[str, str]:
    return {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Accept": accept,
    }


def _atempo_chain(speed: float) -> str:
    """Build chained atempo filters where every stage stays in [0.5, 2.0]."""
    ratio = max(0.5, min(2.5, float(speed)))
    stages = []
    while ratio > 2.0:
        stages.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        stages.append("atempo=0.5")
        ratio /= 0.5
    stages.append(f"atempo={ratio:.4f}")
    return ",".join(stages)


def check_status(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    if not force and _STATUS_CACHE["data"] and (now - _STATUS_CACHE["ts"]) < 60:
        return _STATUS_CACHE["data"]

    if not ELEVENLABS_API_KEY:
        data = {"connected": False, "detail": "ELEVENLABS_API_KEY missing"}
        _STATUS_CACHE.update({"ts": now, "data": data})
        return data

    try:
        voices = list_voices(force=force)
        models = list_models(force=force)
        data = {
            "connected": True,
            "voice_count": len(voices),
            "model_count": len(models),
            "detail": f"ElevenLabs ready ({len(voices)} voices, {len(models)} TTS models)",
        }
    except Exception as exc:
        data = {"connected": False, "voice_count": 0, "model_count": 0, "detail": str(exc)}

    _STATUS_CACHE.update({"ts": now, "data": data})
    return data


def list_voices(force: bool = False) -> List[Dict[str, Any]]:
    now = time.time()
    if not force and _VOICES_CACHE["data"] is not None and (now - _VOICES_CACHE["ts"]) < 120:
        return _VOICES_CACHE["data"]

    resp = requests.get(f"{ELEVENLABS_BASE_URL}/voices", headers=_headers(), timeout=20)
    resp.raise_for_status()
    raw = resp.json().get("voices") or []
    voices = [
        {
            "voice_id": v.get("voice_id"),
            "name": v.get("name"),
            "category": v.get("category") or "premade",
            "labels": v.get("labels") or {},
            "description": v.get("description") or "",
            "preview_url": v.get("preview_url"),
        }
        for v in raw
        if v.get("voice_id")
    ]
    voices.sort(key=lambda item: (item["category"] != "premade", item["name"] or ""))
    _VOICES_CACHE.update({"ts": now, "data": voices})
    return voices


def list_models(force: bool = False) -> List[Dict[str, Any]]:
    now = time.time()
    if not force and _MODELS_CACHE["data"] is not None and (now - _MODELS_CACHE["ts"]) < 300:
        return _MODELS_CACHE["data"]

    resp = requests.get(f"{ELEVENLABS_BASE_URL}/models", headers=_headers(), timeout=20)
    resp.raise_for_status()
    raw = resp.json()
    models = [
        {
            "model_id": m.get("model_id"),
            "name": m.get("name"),
            "description": m.get("description") or "",
            "languages": [lang.get("name") for lang in (m.get("languages") or [])][:6],
        }
        for m in raw
        if m.get("can_do_text_to_speech")
    ]
    _MODELS_CACHE.update({"ts": now, "data": models})
    return models


def synthesize_speech(
    *,
    text: str,
    voice_id: str,
    model_id: str = "eleven_multilingual_v2",
    stability: float = 0.5,
    similarity_boost: float = 0.75,
    style: float = 0.15,
    speed: float = 1.0,
    use_speaker_boost: bool = True,
) -> Dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Script text cannot be empty")

    payload = {
        "text": cleaned,
        "model_id": model_id,
        "voice_settings": {
            "stability": float(stability),
            "similarity_boost": float(similarity_boost),
            "style": float(style),
            "use_speaker_boost": bool(use_speaker_boost),
        },
    }

    resp = requests.post(
        f"{ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}",
        headers={**_headers(accept="audio/mpeg"), "Content-Type": "application/json"},
        json=payload,
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"ElevenLabs TTS failed ({resp.status_code}): {resp.text[:300]}")

    stem = f"vo_{uuid.uuid4().hex[:10]}"
    raw_mp3 = AUDIO_DIR / f"{stem}_raw.mp3"
    final_mp3 = AUDIO_DIR / f"{stem}.mp3"
    final_wav = AUDIO_DIR / f"{stem}.wav"

    raw_mp3.write_bytes(resp.content)

    if abs(float(speed) - 1.0) > 0.01:
        atempo = _atempo_chain(speed)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_mp3),
                "-af",
                atempo,
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(final_mp3),
            ],
            capture_output=True,
            check=True,
            timeout=60,
        )
        raw_mp3.unlink(missing_ok=True)
    else:
        raw_mp3.replace(final_mp3)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(final_mp3),
            "-ar",
            "44100",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(final_wav),
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )

    duration = get_audio_duration(final_mp3) or get_audio_duration(final_wav)
    return {
        "audio_id": stem,
        "mp3_filename": final_mp3.name,
        "wav_filename": final_wav.name,
        "mp3_path": str(final_mp3),
        "wav_path": str(final_wav),
        "duration": duration,
        "character_count": len(cleaned),
    }
