from __future__ import annotations

import base64
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from google import genai
from google.genai import types
from PIL import Image

from config import BASE_DIR, GEMINI_API_KEY, GEMINI_MODEL, PROCESSED_DIR, UPLOAD_DIR
from core.sitecore_dam import SitecoreDAMClient
from core.video_utils import get_video_metadata
from job_manager import update_job
from services.brand_kit_service import validate_video_against_brand_kit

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


def _normalize_aspect_ratio(aspect_ratio: Optional[str]) -> Optional[str]:
    if not aspect_ratio:
        return None
    val = aspect_ratio.strip().lower()
    if val in ("auto", "original", "none"):
        return None
    if val in ("16:9", "16/9", "landscape"):
        return "16:9"
    if val in ("9:16", "9/16", "portrait", "vertical"):
        return "9:16"
    if val in ("1:1", "1/1", "square"):
        return "1:1"
    return None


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


def _resize_and_encode_png(rgb: Image.Image, dest_preview: Path) -> tuple[str, str]:
    w, h = rgb.size
    scale = min(1.0, 1280 / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    rgb.save(dest_preview, format="PNG")
    raw = dest_preview.read_bytes()
    return base64.b64encode(raw).decode("utf-8"), "image/png"


def _prepare_image_b64(image_path: Path, dest_preview: Path) -> tuple[str, str]:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        return _resize_and_encode_png(rgb, dest_preview)


_LOGO_VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp")
_LOGO_DIR_CANDIDATES = (
    BASE_DIR / "logo referance",
    BASE_DIR / "logo_reference",
    BASE_DIR / "logo reference",
    BASE_DIR.parent / "Video-gen-main" / "logo referance",
)


def _should_attach_brand_logo(prompt: str) -> bool:
    """Return True when the generation prompt positively requests a brand/Cadila logo."""
    if not prompt or not prompt.strip():
        return False
    cleaned = re.sub(
        r"\b(?:no|without|avoid|remove|exclude)\s+(?:any\s+|the\s+|a\s+)?logos?\b",
        " ",
        prompt,
        flags=re.IGNORECASE,
    )
    if re.search(
        r"\b(?:cadila(?:'s|\s+pharmaceuticals)?\s+logo|brand\s+logo|company\s+logo|official\s+logo|logo)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return True
    return bool(
        re.search(r"\bcadila\b", cleaned, re.IGNORECASE)
        and re.search(r"\blogo\b", cleaned, re.IGNORECASE)
    )


def _find_logo_reference_path(prompt: str = "", brand_name: Optional[str] = None) -> Optional[Path]:
    """Locate the matching logo reference image (defaulting to Cadila logo in logo referance)."""
    candidates: List[Path] = []
    for directory in _LOGO_DIR_CANDIDATES:
        if directory.exists() and directory.is_dir():
            for p in sorted(directory.iterdir()):
                if p.is_file() and p.suffix.lower() in _LOGO_VALID_EXTS:
                    candidates.append(p)
            if candidates:
                break

    if not candidates:
        return None

    hints = f"{brand_name or ''} {prompt or ''}".lower()
    if "cadila" in hints:
        for c in candidates:
            if "cadila" in c.stem.lower():
                return c

    tokens = {t for t in re.findall(r"[a-z0-9]{3,}", hints) if t not in {"logo", "brand", "video", "with"}}
    for c in candidates:
        stem_l = c.stem.lower()
        if any(tok in stem_l for tok in tokens):
            return c

    return candidates[0]


def _prepare_logo_reference_b64(logo_path: Path, dest_preview: Path) -> tuple[str, str]:
    """Composite any transparent logo PNG cleanly onto white so Gemini preserves exact colors/text."""
    with Image.open(logo_path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
        else:
            rgb = im.convert("RGB")
        return _resize_and_encode_png(rgb, dest_preview)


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
    brand_id: Optional[int] = None,
    brandkit_id: Optional[str] = None,
    brand_name: Optional[str] = None,
    brand_kit: Optional[Dict[str, Any]] = None,
    stream_client: Optional[Any] = None,
) -> None:
    try:
        normalized_ar = _normalize_aspect_ratio(aspect_ratio) or "16:9"
        ar_desc = ASPECT_RATIOS.get(normalized_ar, "16:9 landscape")
        res_key = _normalize_resolution(resolution)
        dims = _target_dimensions(normalized_ar, res_key)
        res_desc = f"{res_key} ({dims[0]}x{dims[1]})" if dims else res_key
        dur_int = max(3, min(15, int(round(duration_seconds))))
        full_prompt = (
            f"Generate a {dur_int}-second {res_desc} {ar_desc} video matching this description:\n"
            f"{prompt.strip()}\n"
            + (f"Avoid: {negative_prompt.strip()}" if negative_prompt.strip() else "")
        )

        logo_path: Optional[Path] = None
        if _should_attach_brand_logo(prompt):
            logo_path = _find_logo_reference_path(prompt=prompt, brand_name=brand_name)

        if logo_path is not None:
            logo_preview = UPLOAD_DIR / f"{job_id}_logo_ref.png"
            logo_b64, logo_mime = _prepare_logo_reference_b64(logo_path, logo_preview)
            full_prompt_with_logo = (
                f"{full_prompt}\n\n"
                "EXACT BRAND LOGO REFERENCE REQUIREMENT: The attached reference image is the official brand logo "
                f"({logo_path.stem}). Reproduce this exact logo faithfully in the generated video — preserving its "
                "exact typography, lettering, emblem shapes, proportions, and colors without inventing or altering any logo design."
            )
            gen_input: Any = [
                {"type": "text", "text": full_prompt_with_logo},
                {"type": "image", "data": logo_b64, "mime_type": logo_mime},
            ]
        else:
            gen_input = full_prompt

        update_job(
            job_id,
            status="running",
            progress=15,
            message=f"Preparing {res_key} prompt-to-video request...",
            log=(
                f"Prompt-to-Video ({dur_int}s, {res_desc}, {ar_desc})"
                + (f" + exact logo reference ({logo_path.name})" if logo_path else "")
            ),
        )

        raw_out = PROCESSED_DIR / f"{job_id}_raw.mp4"
        _, notes = _call_video_generation(
            job_id=job_id,
            input_payload=gen_input,
            api_key=api_key,
            seed=seed,
            randomize_seed=randomize_seed,
            raw_out=raw_out,
        )

        update_job(job_id, progress=90, message=f"Finalizing {res_key} playable MP4...")
        final_out = PROCESSED_DIR / f"{job_id}_generated.mp4"
        _ensure_browser_mp4(raw_out, final_out, aspect_ratio=normalized_ar, resolution=res_key)
        meta = get_video_metadata(final_out)

        compliance = None
        if brand_kit and stream_client:
            try:
                compliance = validate_video_against_brand_kit(
                    stream_client=stream_client,
                    video_path=final_out,
                    brand_kit=brand_kit,
                    prompt=prompt,
                )
            except Exception as comp_exc:
                update_job(job_id, log=f"Stream Brand Review skipped: {comp_exc}")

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
                    brand_name=brand_name,
                    ext="mp4",
                    tool_label="TextToVideo",
                ),
                "prompt": prompt,
                "brand_id": brand_id,
                "brandkit_id": brandkit_id,
                "brand_name": brand_name,
                "aspect_ratio": normalized_ar,
                "logo_reference_used": logo_path.name if logo_path else None,
                "brand_compliance": compliance,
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
    aspect_ratio: Optional[str] = None,
    resolution: str = "720p",
    duration_seconds: float = 5.0,
    seed: int = 42,
    randomize_seed: bool = True,
    api_key: Optional[str] = None,
    source_asset_id: Optional[int] = None,
    source_asset_name: Optional[str] = None,
    brand_id: Optional[int] = None,
    brandkit_id: Optional[str] = None,
    brand_name: Optional[str] = None,
    brand_kit: Optional[Dict[str, Any]] = None,
    stream_client: Optional[Any] = None,
) -> None:
    try:
        src = Path(image_path)
        preview_img = UPLOAD_DIR / f"{job_id}_input.png"
        b64_str, mime = _prepare_image_b64(src, preview_img)

        normalized_ar = _normalize_aspect_ratio(aspect_ratio)
        ar_desc = ASPECT_RATIOS.get(normalized_ar, "") if normalized_ar else ""
        res_key = _normalize_resolution(resolution)
        dims = _target_dimensions(normalized_ar, res_key) if normalized_ar else None
        res_desc = f"{res_key} ({dims[0]}x{dims[1]})" if dims else res_key
        format_clause = f"{res_desc} {ar_desc}".strip() if ar_desc else f"{res_desc} HD"
        dur_int = max(3, min(15, int(round(duration_seconds))))
        motion_prompt = (
            f"Animate this reference image into a smooth {dur_int}-second {format_clause} cinematic video:\n"
            + (f"Target framing: {ar_desc} ({dims[0]}x{dims[1]}).\n" if dims and ar_desc else "")
            + f"{prompt.strip()}\n"
            + (f"Avoid: {negative_prompt.strip()}" if negative_prompt.strip() else "")
        )

        logo_path: Optional[Path] = None
        if _should_attach_brand_logo(prompt):
            logo_path = _find_logo_reference_path(prompt=prompt, brand_name=brand_name)

        input_items: List[Dict[str, Any]]
        if logo_path is not None:
            logo_preview = UPLOAD_DIR / f"{job_id}_logo_ref.png"
            logo_b64, logo_mime = _prepare_logo_reference_b64(logo_path, logo_preview)
            motion_prompt_with_logo = (
                f"{motion_prompt}\n\n"
                "IMAGE REFERENCE ROLES:\n"
                "- Image 1 is the starting scene frame to animate.\n"
                f"- Image 2 is the exact official brand logo reference ({logo_path.stem}). "
                "Reproduce Image 2's exact typography, lettering, emblem shapes, proportions, and colors faithfully whenever the logo is shown."
            )
            input_items = [
                {"type": "text", "text": motion_prompt_with_logo},
                {"type": "image", "data": b64_str, "mime_type": mime},
                {"type": "image", "data": logo_b64, "mime_type": logo_mime},
            ]
        else:
            input_items = [
                {"type": "text", "text": motion_prompt},
                {"type": "image", "data": b64_str, "mime_type": mime},
            ]

        update_job(
            job_id,
            status="running",
            progress=18,
            message=f"Preparing starting image frame ({res_key})...",
            log=(
                f"Prepared {preview_img.name} for Image-to-Video ({dur_int}s, {res_key})"
                + (f" + exact logo reference ({logo_path.name})" if logo_path else "")
            ),
        )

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
        _ensure_browser_mp4(raw_out, final_out, aspect_ratio=normalized_ar, resolution=res_key)
        meta = get_video_metadata(final_out)

        compliance = None
        if brand_kit and stream_client:
            try:
                compliance = validate_video_against_brand_kit(
                    stream_client=stream_client,
                    video_path=final_out,
                    brand_kit=brand_kit,
                    prompt=prompt,
                )
            except Exception as comp_exc:
                update_job(job_id, log=f"Stream Brand Review skipped: {comp_exc}")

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
                "brandkit_id": brandkit_id,
                "brand_name": brand_name,
                "aspect_ratio": normalized_ar,
                "logo_reference_used": logo_path.name if logo_path else None,
                "brand_compliance": compliance,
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
