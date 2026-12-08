from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import AUDIO_DIR, PROCESSED_DIR
from core.video_utils import get_audio_duration, get_video_metadata


def analyze_video(video_path: str | Path) -> Dict[str, Any]:
    path = Path(video_path)
    meta = get_video_metadata(path)
    duration = max(0.5, float(meta.get("duration") or 5.0))

    brightness_vals: List[float] = []
    sat_vals: List[float] = []
    motion_vals: List[float] = []

    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        sample_count = min(10, max(2, total_frames)) if total_frames > 0 else 6
        prev_gray = None
        for idx in range(sample_count):
            if total_frames > 0:
                frame_idx = int((idx / max(1, sample_count - 1)) * max(0, total_frames - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            small = cv2.resize(frame, (160, 90))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            brightness_vals.append(float(np.mean(hsv[:, :, 2])))
            sat_vals.append(float(np.mean(hsv[:, :, 1])))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                motion_vals.append(float(np.mean(cv2.absdiff(gray, prev_gray))))
            prev_gray = gray
        cap.release()

    avg_bright = float(np.mean(brightness_vals)) if brightness_vals else 128.0
    avg_sat = float(np.mean(sat_vals)) if sat_vals else 90.0
    avg_motion = float(np.mean(motion_vals)) if motion_vals else 12.0

    lighting = "Bright & High-Key" if avg_bright > 145 else ("Moody & Low-Key" if avg_bright < 95 else "Balanced Studio")
    pacing = "Fast Dynamic Action" if avg_motion > 20 else ("Calm Steady Flow" if avg_motion < 8 else "Moderate Editorial")
    tone = "Vibrant Energetic" if avg_sat > 110 else "Clean Professional"

    available_sec = max(0.8, duration - 0.30)
    words_min = max(2, int(math.floor(available_sec * 2.1)))
    words_target = max(3, int(round(available_sec * 2.4)))
    words_max = max(words_target + 1, int(math.ceil(available_sec * 2.8)))

    return {
        "metadata": meta,
        "visual_profile": {
            "lighting": lighting,
            "pacing": pacing,
            "color_tone": tone,
            "avg_brightness": round(avg_bright, 1),
            "avg_motion": round(avg_motion, 1),
        },
        "voiceover_budget": {
            "video_duration_sec": round(duration, 2),
            "available_speech_sec": round(available_sec, 2),
            "recommended_words": words_target,
            "min_words": words_min,
            "max_words": words_max,
            "ideal_wpm": 145,
        },
    }


def _trim_words_to_budget(text: str, target_words: int) -> str:
    words = text.split()
    if len(words) <= target_words:
        return text.strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    picked: List[str] = []
    count = 0
    for sent in sentences:
        w = sent.split()
        if count + len(w) <= target_words:
            picked.append(sent)
            count += len(w)
        elif not picked:
            slice_words = w[:target_words]
            while len(slice_words) > 2 and slice_words[-1].lower().strip(",;:") in {
                "a", "an", "the", "of", "to", "in", "on", "for", "with", "and", "or", "by", "from", "at", "as"
            }:
                slice_words.pop()
            truncated = " ".join(slice_words).rstrip(",;:")
            if not truncated.endswith((".", "!", "?")):
                truncated += "."
            picked.append(truncated)
            break
        else:
            break
    result = " ".join(picked).strip()
    return result or (" ".join(words[:target_words]).rstrip(",;:") + ".")


def fit_script_to_video(
    *,
    script_text: str,
    video_duration: float,
    delay_seconds: float = 0.0,
) -> Dict[str, Any]:
    avail = max(0.8, float(video_duration) - max(0.0, float(delay_seconds)) - 0.20)
    target_words = max(3, int(round(avail * 2.4)))
    raw_words = script_text.strip().split()

    fitted = _trim_words_to_budget(script_text, target_words) if raw_words else ""
    fitted_words = len(fitted.split()) if fitted else 0
    est_speech_sec = round(fitted_words / 2.4, 2)
    est_speed = round(max(0.85, min(1.85, (len(raw_words) / 2.4) / max(0.5, avail))), 2) if raw_words else 1.0

    return {
        "fitted_script": fitted,
        "original_words": len(raw_words),
        "fitted_words": fitted_words,
        "target_words": target_words,
        "available_speech_sec": round(avail, 2),
        "estimated_duration_sec": est_speech_sec,
        "recommended_sync_speed": est_speed,
    }


def suggest_scripts(
    *,
    topic: str,
    video_duration: float,
    tone: str = "Professional",
    brand_kit: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    clean_topic = topic.strip() or (
        f"{brand_kit.get('brand_name')} showcase" if brand_kit else "our latest product experience"
    )
    effective_tone = (brand_kit or {}).get("tone_of_voice") or tone
    brand_prefix = f"{brand_kit.get('brand_name')}: " if brand_kit and brand_kit.get("brand_name") else ""
    avail = max(0.8, float(video_duration) - 0.25)
    target_words = max(3, int(round(avail * 2.4)))

    if target_words <= 7:
        candidates = [
            {
                "style": "Punchy Hook",
                "tone": effective_tone,
                "text": _trim_words_to_budget(f"Meet {brand_prefix}{clean_topic}, built to stand out.", target_words),
            },
            {
                "style": "Direct Studio",
                "tone": effective_tone,
                "text": _trim_words_to_budget(f"Elevate every frame with {brand_prefix}{clean_topic}.", target_words),
            },
            {
                "style": "Minimal Impact",
                "tone": effective_tone,
                "text": _trim_words_to_budget(f"Pure precision in {brand_prefix}{clean_topic}.", target_words),
            },
        ]
    else:
        candidates = [
            {
                "style": "Storytelling Flow",
                "tone": effective_tone,
                "text": _trim_words_to_budget(
                    f"Every great moment deserves clarity. Discover how {brand_prefix}{clean_topic} transforms ordinary visuals into refined studio stories with effortless precision and unmistakable style.",
                    target_words,
                ),
            },
            {
                "style": "Punchy Commercial",
                "tone": effective_tone,
                "text": _trim_words_to_budget(
                    f"Ready to upgrade the frame? {brand_prefix}{clean_topic} brings crisp detail, seamless motion, and studio-grade polish from the very first second to the final cut.",
                    target_words,
                ),
            },
            {
                "style": "Editorial Documentary",
                "tone": effective_tone,
                "text": _trim_words_to_budget(
                    f"Behind every frame lies intentional craft. With {brand_prefix}{clean_topic}, light, rhythm, and focus align naturally to tell your story at the right pace.",
                    target_words,
                ),
            },
        ]

    forbidden = [str(t).strip() for t in ((brand_kit or {}).get("banned_words") or []) if str(t).strip()]
    for item in candidates:
        for term in forbidden:
            item["text"] = re.sub(rf"\b{re.escape(term)}\b", "", item["text"], flags=re.IGNORECASE).strip()
            item["text"] = re.sub(r"\s{2,}", " ", item["text"])
        wc = len(item["text"].split())
        item["word_count"] = wc
        item["estimated_sec"] = round(wc / 2.4, 2)

    return {
        "video_duration_sec": round(video_duration, 2),
        "target_words": target_words,
        "suggestions": candidates,
    }


def _atempo_stages(factor: float) -> str:
    ratio = max(0.5, min(2.6, float(factor)))
    stages = []
    while ratio > 2.0:
        stages.append("atempo=2.0")
        ratio /= 2.0
    while ratio < 0.5:
        stages.append("atempo=0.5")
        ratio /= 0.5
    stages.append(f"atempo={ratio:.4f}")
    return ",".join(stages)


def merge_voiceover_to_video(
    *,
    video_path: str | Path,
    audio_path: str | Path,
    output_stem: str,
    delay_seconds: float = 0.0,
    voice_volume: float = 1.0,
    original_audio_volume: float = 0.25,
    keep_original_audio: bool = False,
    auto_sync: bool = True,
) -> Dict[str, Any]:
    """
    Synchronize voiceover strictly to source video length without clipping video or truncating frames.
    Never uses `-shortest`; trims leading/trailing silence, time-fits with chained `atempo` when needed,
    pads/clamps voiceover stream to exact `t_video`, and mixes safely when `has_audio` is True.
    """
    src_video = Path(video_path)
    src_audio = Path(audio_path)
    if not src_video.exists():
        raise FileNotFoundError(f"Video not found: {src_video}")
    if not src_audio.exists():
        raise FileNotFoundError(f"Audio not found: {src_audio}")

    meta = get_video_metadata(src_video)
    t_video = max(0.4, float(meta.get("duration") or 3.0))
    has_orig_audio = bool(meta.get("has_audio"))

    safe_delay = max(0.0, min(max(0.0, t_video - 0.5), float(delay_seconds)))
    t_avail = max(0.4, t_video - safe_delay - 0.12)

    # 1. Strip leading/trailing silence from raw TTS audio
    trimmed_wav = AUDIO_DIR / f"{output_stem}_trimmed.wav"
    silence_filter = (
        "silenceremove=start_periods=1:start_threshold=-45dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_threshold=-45dB:detection=peak,"
        "areverse"
    )
    proc_trim = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_audio),
            "-af",
            silence_filter,
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(trimmed_wav),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc_trim.returncode != 0 or not trimmed_wav.exists() or trimmed_wav.stat().st_size < 1000:
        # Fallback to plain decoded WAV without aggressive silenceremove
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src_audio),
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(trimmed_wav),
            ],
            capture_output=True,
            check=True,
            timeout=60,
        )

    t_speech = max(0.2, get_audio_duration(trimmed_wav) or get_audio_duration(src_audio))
    applied_tempo = 1.0
    voice_chain: List[str] = []

    if auto_sync:
        if t_speech > t_avail:
            applied_tempo = min(2.4, t_speech / t_avail)
            voice_chain.append(_atempo_stages(applied_tempo))
        elif 0.78 <= (t_speech / t_avail) <= 0.94:
            applied_tempo = max(0.88, t_speech / t_avail)
            voice_chain.append(_atempo_stages(applied_tempo))

    delay_ms = int(round(safe_delay * 1000))
    if delay_ms > 0:
        voice_chain.append(f"adelay={delay_ms}|{delay_ms}")

    voice_chain.append(f"volume={max(0.0, float(voice_volume)):.3f}")
    voice_chain.append(
        f"aformat=sample_rates=44100:channel_layouts=stereo,"
        f"apad=whole_dur={t_video:.3f},atrim=0:{t_video:.3f},asetpts=PTS-STARTPTS"
    )

    out_path = PROCESSED_DIR / f"{output_stem}_voiced.mp4"
    voice_filter_str = ",".join(voice_chain)

    if keep_original_audio and has_orig_audio and original_audio_volume > 0.0:
        filter_complex = (
            f"[0:a]volume={float(original_audio_volume):.3f},"
            f"aformat=sample_rates=44100:channel_layouts=stereo,"
            f"apad=whole_dur={t_video:.3f},atrim=0:{t_video:.3f},asetpts=PTS-STARTPTS[orig];"
            f"[1:a]{voice_filter_str}[vo];"
            f"[orig][vo]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
        )
    else:
        filter_complex = f"[1:a]{voice_filter_str}[aout]"

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_video),
        "-i",
        str(trimmed_wav),
        "-filter_complex",
        filter_complex,
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        f"{t_video:.3f}",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    trimmed_wav.unlink(missing_ok=True)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"FFmpeg voiceover merge failed: {proc.stderr[-400:]}")

    out_meta = get_video_metadata(out_path)
    return {
        "output_url": f"/api/files/processed/{out_path.name}",
        "download_url": f"/api/files/processed/{out_path.name}",
        "filename": out_path.name,
        "local_path": str(out_path),
        "video_duration_sec": round(t_video, 3),
        "speech_duration_raw_sec": round(t_speech, 3),
        "applied_tempo": round(applied_tempo, 3),
        "output_duration_sec": out_meta.get("duration"),
        "metadata": out_meta,
    }
