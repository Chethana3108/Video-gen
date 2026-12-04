from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else 30.0
        except ValueError:
            return 30.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 30.0


def get_video_metadata(video_path: str | Path) -> Dict[str, Any]:
    path = Path(video_path)
    meta: Dict[str, Any] = {
        "width": 1280,
        "height": 720,
        "fps": 30.0,
        "duration": 0.0,
        "frame_count": 0,
        "has_audio": False,
        "codec": "unknown",
        "container": path.suffix.lstrip(".").lower() or "mp4",
        "file_size_bytes": path.stat().st_size if path.exists() else 0,
    }
    if not path.exists():
        return meta

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0 or not proc.stdout:
            return meta
        data = json.loads(proc.stdout)
        fmt = data.get("format", {})
        streams = data.get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        if video_stream:
            meta["width"] = int(video_stream.get("width") or 1280)
            meta["height"] = int(video_stream.get("height") or 720)
            fps = _parse_fps(
                video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
            )
            meta["fps"] = fps if fps > 0 else 30.0
            meta["codec"] = (video_stream.get("codec_name") or "unknown").lower()

        dur = fmt.get("duration") or (video_stream.get("duration") if video_stream else None)
        if dur is not None:
            meta["duration"] = round(float(dur), 3)

        if video_stream and video_stream.get("nb_frames"):
            try:
                meta["frame_count"] = int(video_stream["nb_frames"])
            except ValueError:
                pass
        if meta["frame_count"] <= 0 and meta["duration"] > 0:
            meta["frame_count"] = max(1, int(round(meta["duration"] * meta["fps"])))

        meta["has_audio"] = audio_stream is not None
    except Exception:
        pass
    return meta


def get_audio_duration(audio_path: str | Path) -> float:
    path = Path(audio_path)
    if not path.exists():
        return 0.0
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if proc.returncode == 0 and proc.stdout.strip():
            return round(float(proc.stdout.strip()), 3)
    except Exception:
        pass
    return 0.0


def ensure_browser_compatible(input_path: str | Path) -> Path:
    """Return a browser-playable H.264/WebM path; transcode only when needed."""
    src = Path(input_path)
    meta = get_video_metadata(src)
    ext = src.suffix.lower()
    codec = meta.get("codec", "").lower()

    if ext in {".mp4", ".webm"} and codec in {"h264", "vp8", "vp9", "av1"}:
        return src

    out_path = src.with_suffix(".web.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if meta.get("has_audio"):
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(out_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
        try:
            os.remove(src)
        except OSError:
            pass
        return out_path
    return src


def image_to_mp4(
    image_path: str | Path,
    output_path: str | Path,
    width: int = 1280,
    height: int = 720,
    duration: float = 5.0,
    fps: float = 24.0,
) -> Path:
    """Convert an image into a clean cover-cropped MP4 for Bria background replacement."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = max(2, int(width) - (int(width) % 2))
    h = max(2, int(height) - (int(height) % 2))
    dur = max(1.0, float(duration))
    target_fps = max(12.0, min(60.0, float(fps)))

    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},setsar=1,format=yuv420p"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-t",
        f"{dur:.3f}",
        "-r",
        f"{target_fps:.3f}",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"Failed converting background image to MP4: {proc.stderr[-300:]}")
    return out


def solid_color_mp4(
    hex_color: str,
    output_path: str | Path,
    width: int = 1280,
    height: int = 720,
    duration: float = 5.0,
    fps: float = 24.0,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "0F172A"
    w = max(2, int(width) - (int(width) % 2))
    h = max(2, int(height) - (int(height) % 2))
    dur = max(1.0, float(duration))
    target_fps = max(12.0, min(60.0, float(fps)))

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x{cleaned}:s={w}x{h}:d={dur:.3f}:r={target_fps:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"Failed creating solid color background MP4: {proc.stderr[-300:]}")
    return out


def generate_webm_preview(input_path: str | Path, output_path: str | Path) -> Optional[Path]:
    out = Path(output_path)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-c:v",
        "libvpx-vp9",
        "-crf",
        "30",
        "-b:v",
        "0",
        "-deadline",
        "realtime",
        "-cpu-used",
        "4",
        "-auto-alt-ref",
        "0",
        "-c:a",
        "libopus",
        str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if proc.returncode == 0 and out.exists() and out.stat().st_size > 0:
        return out
    return None
