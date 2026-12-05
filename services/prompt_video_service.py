from __future__ import annotations

import base64
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from google import genai
from google.genai import types
from PIL import Image

from config import GEMINI_API_KEY, GEMINI_MODEL, PROCESSED_DIR, UPLOAD_DIR
from core.sitecore_dam import SitecoreDAMClient
from core.video_utils import get_video_metadata
from job_manager import update_job

_STATUS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}

ASPECT_RATIOS = {
    "16:9": "16:9 landscape",
    "9:16": "9:16 vertical portrait",
    "1:1": "1:1 square",
}

RESOLUTION_SHORT_SIDE = {
    "480p": 480,
    "720p": 720,
    "1080p": 1080,
}


def _normalize_resolution(resolution: Optional[str]) -> str:
    val = (resolution or "720p").strip().lower()
    return val if val in RESOLUTION_SHORT_SIDE else "720p"


def _target_dimensions(aspect_ratio: Optional[str], resolution: str) -> Optional[tuple[int, int]]:
    short_side = RESOLUTION_SHORT_SIDE.get(_normalize_resolution(resolution), 720)
    if aspect_ratio == "16:9":
        w = int(round(short_side * 16 / 9 / 2) * 2)
        return (w, short_side)
    if aspect_ratio == "9:16":
        h = int(round(short_side * 16 / 9 / 2) * 2)
        return (short_side, h)
    if aspect_ratio == "1:1":
        return (short_side, short_side)
    return None


def _create_gemini_client(api_key: str) -> genai.Client:
    """Create a Gemini SDK client pinned to v1beta (required for gemini-omni-* video models)."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )


def check_prompt_video_status(api_key: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    active_key = (api_key or GEMINI_API_KEY).strip()
    now = time.time()
    if (
        not force
        and not api_key
        and _STATUS_CACHE["data"]
        and (now - _STATUS_CACHE["ts"]) < 45
    ):
        return _STATUS_CACHE["data"]

    model_available = False
    billing_ok = False
    credits_depleted = False
    detail = ""

    try:
        mr = requests.get(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}",
            params={"key": active_key},
            timeout=10,
        )
        model_available = mr.status_code == 200
        if not model_available:
            detail = f"Service check HTTP {mr.status_code}: {mr.text[:220]}"
    except Exception as exc:
        detail = str(exc)

    if model_available:
        try:
            client = _create_gemini_client(active_key)
            client.interactions.create(
                model=GEMINI_MODEL,
                input="Reply with OK.",
                response_modalities=["text"],
            )
            billing_ok = True
            detail = "Cloud video generation engine ready"
        except Exception as exc:
            err_str = str(exc)
            detail = err_str
            if "402" in err_str or "payment_required" in err_str or "prepayment credits" in err_str.lower():
                credits_depleted = True
                detail = (
                    "402 Payment Required: Prepayment credits depleted on this API key. "
                    "Top up your billing balance or enter a funded API key."
                )

    data = {
        "connected": model_available and billing_ok,
        "model_available": model_available,
        "billing_ok": billing_ok,
        "credits_depleted": credits_depleted,
        "detail": detail,
    }
    if not api_key:
        _STATUS_CACHE.update({"ts": now, "data": data})
    return data


def _prepare_image_b64(image_path: Path, dest_preview: Path) -> tuple[str, str]:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        scale = min(1.0, 1280 / max(w, h))
        if scale < 1.0:
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        rgb.save(dest_preview, format="PNG")
    raw = dest_preview.read_bytes()
    return base64.b64encode(raw).decode("utf-8"), "image/png"


def _ensure_browser_mp4(
    raw_path: Path,
    final_path: Path,
    *,
    aspect_ratio: Optional[str] = None,
    resolution: str = "720p",
) -> Path:
    res_key = _normalize_resolution(resolution)
    short_side = RESOLUTION_SHORT_SIDE[res_key]
    dims = _target_dimensions(aspect_ratio, res_key)
    if dims is not None:
        tw, th = dims
        vf = (
            f"scale={tw}:{th}:force_original_aspect_ratio=increase,"
            f"crop={tw}:{th},setsar=1"
        )
    else:
        vf = f"scale='if(gte(iw,ih),-2,{short_side})':'if(gte(iw,ih),{short_side},-2)',setsar=1"

    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_path),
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
            "-movflags",
            "+faststart",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(final_path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode == 0 and final_path.exists() and final_path.stat().st_size > 0:
        raw_path.unlink(missing_ok=True)
        return final_path
    shutil.copyfile(raw_path, final_path)
    raw_path.unlink(missing_ok=True)
    return final_path


def _extract_video_from_interaction(interaction: Any, api_key: str, raw_dest: Path) -> tuple[Path, str]:
    video_block = getattr(interaction, "output_video", None)
    if video_block is None:
        steps = getattr(interaction, "steps", None) or []
        for step in reversed(steps):
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "video":
                    video_block = item
                    break
            if video_block:
                break

    caption = getattr(interaction, "output_text", "") or ""
    if video_block is None:
        errors = getattr(interaction, "errors", None)
        raise RuntimeError(f"Video engine did not return a video stream. text={caption[:200]} errors={errors}")

    b64_data = getattr(video_block, "data", None)
    uri = getattr(video_block, "uri", None)

    if b64_data:
        if isinstance(b64_data, bytes):
            decoded = b64_data if b"ftyp" in b64_data[:64] else base64.b64decode(b64_data)
            raw_dest.write_bytes(decoded)
        else:
            raw_dest.write_bytes(base64.b64decode(b64_data))
        return raw_dest, caption

    if uri:
        headers = {"x-goog-api-key": api_key}
        with requests.get(uri, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(raw_dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        return raw_dest, caption

    raise RuntimeError("Video content block contained neither inline data nor URI.")


def _call_video_generation(
    *,
    job_id: str,
    input_payload: Any,
    api_key: Optional[str],
    seed: int,
    randomize_seed: bool,
    raw_out: Path,
) -> tuple[Path, str]:
    active_key = (api_key or GEMINI_API_KEY).strip()
    client = _create_gemini_client(active_key)

    gen_cfg: Dict[str, Any] = {}
    if not randomize_seed:
        gen_cfg["seed"] = int(seed)

    update_job(
        job_id,
        progress=30,
        message="Submitting cloud video generation request...",
        log="Submitted generation request to cloud video engine",
    )

    interaction = client.interactions.create(
        model=GEMINI_MODEL,
        input=input_payload,
        response_modalities=["text", "video"],
        generation_config=gen_cfg or None,
    )

    status = str(getattr(interaction, "status", "") or "").lower()
    ticks = 0
    while status in ("in_progress", "queued", "running", "requires_action") and getattr(interaction, "id", None):
        ticks += 1
        update_job(
            job_id,
            progress=min(82, 35 + ticks * 4),
            message=f"Rendering cloud video ({status})...",
        )
        time.sleep(2.5)
        interaction = client.interactions.get(interaction.id)
        status = str(getattr(interaction, "status", "") or "").lower()
        if ticks > 120:
            raise TimeoutError("Timed out waiting for video generation completion.")

    if status in ("failed", "cancelled"):
        raise RuntimeError(f"Generation status={status}, errors={getattr(interaction, 'errors', None)}")

    return _extract_video_from_interaction(interaction, active_key, raw_out)


def run_text_to_video_job(
    *,
    job_id: str,
    prompt: str,
    negative_prompt: str = "",
    aspect_ratio: str = "16:9",
    resolution: str = "720p",
    duration_seconds: float = 5.0,
    seed: int = 42,
    randomize_seed: bool = True,
    api_key: Optional[str] = None,
) -> None:
    try:
        ar_desc = ASPECT_RATIOS.get(aspect_ratio, "16:9 landscape")
        res_key = _normalize_resolution(resolution)
        dims = _target_dimensions(aspect_ratio, res_key)
        res_desc = f"{res_key} ({dims[0]}x{dims[1]})" if dims else res_key
        dur_int = max(3, min(15, int(round(duration_seconds))))
        full_prompt = (
            f"Generate a {dur_int}-second {res_desc} {ar_desc} video matching this description:\n"
            f"{prompt.strip()}\n"
            + (f"Avoid: {negative_prompt.strip()}" if negative_prompt.strip() else "")
        )

        update_job(
            job_id,
            status="running",
            progress=15,
            message=f"Preparing {res_key} prompt-to-video request...",
            log=f"Prompt-to-Video ({dur_int}s, {res_desc}, {ar_desc})",
        )

        raw_out = PROCESSED_DIR / f"{job_id}_raw.mp4"
        _, notes = _call_video_generation(
            job_id=job_id,
            input_payload=full_prompt,
            api_key=api_key,
            seed=seed,
            randomize_seed=randomize_seed,
            raw_out=raw_out,
        )

        update_job(job_id, progress=90, message=f"Finalizing {res_key} playable MP4...")
        final_out = PROCESSED_DIR / f"{job_id}_generated.mp4"
        _ensure_browser_mp4(raw_out, final_out, aspect_ratio=aspect_ratio, resolution=res_key)
        meta = get_video_metadata(final_out)

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Video generation complete",
            log=f"Saved {final_out.name} ({meta['duration']}s)",
            result={
                "output_url": f"/api/files/processed/{final_out.name}",
                "download_url": f"/api/files/processed/{final_out.name}",
                "filename": final_out.name,
                "suggested_filename": SitecoreDAMClient.generate_suggested_filename(
                    prompt=prompt,
                    ext="mp4",
                    tool_label="TextToVideo",
                ),
                "prompt": prompt,
                "local_path": str(final_out),
                "has_alpha": False,
                "notes": notes,
                "metadata": meta,
            },
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message=f"Failed: {exc}",
            log=f"ERROR: {exc}",
            error=str(exc),
        )


def run_image_to_video_job(
    *,
    job_id: str,
    image_path: str,
    prompt: str,
    negative_prompt: str = "",
    resolution: str = "720p",
    duration_seconds: float = 5.0,
    seed: int = 42,
    randomize_seed: bool = True,
    api_key: Optional[str] = None,
    source_asset_id: Optional[int] = None,
    source_asset_name: Optional[str] = None,
    brand_id: Optional[int] = None,
    brand_name: Optional[str] = None,
) -> None:
    try:
        src = Path(image_path)
        preview_img = UPLOAD_DIR / f"{job_id}_input.png"
        b64_str, mime = _prepare_image_b64(src, preview_img)

        res_key = _normalize_resolution(resolution)
        dur_int = max(3, min(15, int(round(duration_seconds))))
        motion_prompt = (
            f"Animate this reference image into a smooth {dur_int}-second {res_key} HD cinematic video:\n"
            f"{prompt.strip()}\n"
            + (f"Avoid: {negative_prompt.strip()}" if negative_prompt.strip() else "")
        )

        update_job(
            job_id,
            status="running",
            progress=18,
            message=f"Preparing starting image frame ({res_key})...",
            log=f"Prepared {preview_img.name} for Image-to-Video ({dur_int}s, {res_key})",
        )

        input_items: List[Dict[str, Any]] = [
            {"type": "text", "text": motion_prompt},
            {"type": "image", "data": b64_str, "mime_type": mime},
        ]

        raw_out = PROCESSED_DIR / f"{job_id}_raw.mp4"
        _, notes = _call_video_generation(
            job_id=job_id,
            input_payload=input_items,
            api_key=api_key,
            seed=seed,
            randomize_seed=randomize_seed,
            raw_out=raw_out,
        )

        update_job(job_id, progress=90, message=f"Finalizing {res_key} playable MP4...")
        final_out = PROCESSED_DIR / f"{job_id}_i2v.mp4"
        _ensure_browser_mp4(raw_out, final_out, resolution=res_key)
        meta = get_video_metadata(final_out)

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Image-to-Video complete",
            log=f"Saved {final_out.name} ({meta['duration']}s)",
            result={
                "output_url": f"/api/files/processed/{final_out.name}",
                "download_url": f"/api/files/processed/{final_out.name}",
                "filename": final_out.name,
                "suggested_filename": SitecoreDAMClient.generate_suggested_filename(
                    source_name=source_asset_name,
                    prompt=prompt,
                    brand_name=brand_name,
                    ext="mp4",
                    tool_label="ImageToVideo",
                ),
                "prompt": prompt,
                "source_asset_id": source_asset_id,
                "source_asset_name": source_asset_name,
                "brand_id": brand_id,
                "local_path": str(final_out),
                "has_alpha": False,
                "notes": notes,
                "metadata": meta,
            },
        )
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message=f"Failed: {exc}",
            log=f"ERROR: {exc}",
            error=str(exc),
        )
