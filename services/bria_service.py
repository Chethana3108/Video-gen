from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from config import PROCESSED_DIR, UPLOAD_DIR
from core import bria_client
from core.video_utils import (
    generate_webm_preview,
    get_video_metadata,
    image_to_mp4,
    solid_color_mp4,
)
from job_manager import update_job
from services.brand_kit_service import validate_video_against_brand_kit


def _codec_ext(codec: str) -> str:
    if codec == "webm_vp9":
        return ".webm"
    if codec == "mov_proresks":
        return ".mov"
    return ".mp4"


def run_bria_remove_background(
    *,
    job_id: str,
    video_path: str,
    background_color: str = "Transparent",
    output_container_and_codec: str = "webm_vp9",
    auto_zoom: bool = False,
    preserve_audio: bool = True,
    auto_trim: bool = False,
) -> None:
    try:
        src = Path(video_path)
        update_job(
            job_id,
            status="running",
            progress=10,
            message="Uploading video to Bria secure storage...",
            log=f"Uploading {src.name} to Bria v2...",
        )
        bria_video_url = bria_client.upload_video_to_bria(src)

        codec = output_container_and_codec
        if background_color == "Transparent" and codec == "mp4_h264":
            codec = "webm_vp9"

        update_job(
            job_id,
            progress=25,
            message="Submitting Bria background removal job...",
            log=f"Requested remove_background (bg={background_color}, codec={codec})",
        )
        submit = bria_client.remove_background(
            video_url=bria_video_url,
            background_color=background_color,
            output_container_and_codec=codec,
            auto_zoom=auto_zoom,
            preserve_audio=preserve_audio,
            auto_trim=auto_trim,
        )

        status_url = submit.get("status_url")
        if status_url:
            polled = bria_client.poll_bria_job(
                status_url,
                progress_cb=lambda pct, msg: update_job(job_id, progress=pct, message=msg),
            )
            remote_url = polled["output_url"]
        else:
            res = submit.get("result") or {}
            remote_url = res.get("video_url") or res.get("url")
            if not remote_url:
                raise RuntimeError(f"Unexpected Bria response: {submit}")

        update_job(
            job_id,
            progress=92,
            message="Downloading processed video...",
            log=f"Downloading output from Bria: {remote_url[:80]}...",
        )
        ext = _codec_ext(codec)
        out_file = PROCESSED_DIR / f"{job_id}_nobg{ext}"
        bria_client.download_file(remote_url, out_file)

        preview_url = f"/api/files/processed/{out_file.name}"
        if ext == ".mov":
            webm_preview = PROCESSED_DIR / f"{job_id}_nobg_preview.webm"
            if generate_webm_preview(out_file, webm_preview):
                preview_url = f"/api/files/processed/{webm_preview.name}"

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Background removal complete",
            log=f"Saved {out_file.name}",
            result={
                "output_url": preview_url,
                "download_url": f"/api/files/processed/{out_file.name}",
                "filename": out_file.name,
                "local_path": str(out_file),
                "has_alpha": background_color == "Transparent",
                "metadata": get_video_metadata(out_file),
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


def run_bria_replace_background(
    *,
    job_id: str,
    video_path: str,
    mode: str = "prompt",  # "prompt" | "image" | "video" | "solid"
    background_prompt: str = "",
    background_color: str = "#0F172A",
    background_file_path: Optional[str] = None,
    output_container_and_codec: str = "mp4_h264",
    preserve_audio: bool = True,
    auto_trim: bool = False,
    brand_kit: Optional[Dict[str, Any]] = None,
    stream_client: Optional[Any] = None,
) -> None:
    try:
        src = Path(video_path)
        meta = get_video_metadata(src)
        width = meta["width"] or 1280
        height = meta["height"] or 720
        fps = meta["fps"] or 24.0
        duration = max(2.0, min(15.0, float(meta["duration"] or 5.0)))

        aspect = "16:9"
        if height > width * 1.1:
            aspect = "9:16"
        elif abs(width - height) < min(width, height) * 0.2:
            aspect = "1:1"

        update_job(
            job_id,
            status="running",
            progress=8,
            message="Preparing source video and new background...",
            log=f"Preparing replace_background (mode={mode}, {width}x{height}@{fps}fps)",
        )

        # Build background video matching source dimensions
        bg_video_path: Path
        if mode == "video" and background_file_path:
            bg_video_path = Path(background_file_path)
        elif mode == "image" and background_file_path:
            update_job(job_id, progress=16, message="Converting background image to matching MP4...")
            bg_video_path = UPLOAD_DIR / f"{job_id}_bg.mp4"
            image_to_mp4(background_file_path, bg_video_path, width=width, height=height, duration=duration, fps=fps)
        elif mode == "solid":
            update_job(job_id, progress=16, message=f"Creating studio backdrop ({background_color})...")
            bg_video_path = UPLOAD_DIR / f"{job_id}_solid_bg.mp4"
            solid_color_mp4(background_color, bg_video_path, width=width, height=height, duration=duration, fps=fps)
        else:
            prompt_text = background_prompt.strip() or "modern architectural photography studio with soft ambient lighting"
            update_job(
                job_id,
                progress=15,
                message="Generating AI background image via Bria...",
                log=f"Bria image/generate prompt: {prompt_text}",
            )
            img_url = bria_client.generate_background_image(prompt_text, aspect_ratio=aspect)
            bg_img_path = UPLOAD_DIR / f"{job_id}_bg_gen.png"
            bria_client.download_file(img_url, bg_img_path)
            bg_video_path = UPLOAD_DIR / f"{job_id}_bg_gen.mp4"
            image_to_mp4(bg_img_path, bg_video_path, width=width, height=height, duration=duration, fps=fps)

        update_job(job_id, progress=24, message="Uploading source & background to Bria cloud...")
        source_bria_url = bria_client.upload_video_to_bria(src)
        bg_bria_url = bria_client.upload_video_to_bria(bg_video_path)

        update_job(
            job_id,
            progress=32,
            message="Running Bria background replacement...",
            log="Submitted /v2/video/edit/replace_background",
        )
        submit = bria_client.replace_background(
            video_url=source_bria_url,
            background_url=bg_bria_url,
            output_container_and_codec=output_container_and_codec,
            preserve_audio=preserve_audio,
            auto_trim=auto_trim,
        )

        status_url = submit.get("status_url")
        if status_url:
            polled = bria_client.poll_bria_job(
                status_url,
                progress_cb=lambda pct, msg: update_job(job_id, progress=pct, message=msg),
            )
            remote_url = polled["output_url"]
        else:
            res = submit.get("result") or {}
            remote_url = res.get("video_url") or res.get("url")
            if not remote_url:
                raise RuntimeError(f"Unexpected Bria response: {submit}")

        update_job(job_id, progress=92, message="Downloading composited video...")
        ext = _codec_ext(output_container_and_codec)
        out_file = PROCESSED_DIR / f"{job_id}_replaced_bg{ext}"
        bria_client.download_file(remote_url, out_file)

        preview_url = f"/api/files/processed/{out_file.name}"
        if ext == ".mov":
            webm_preview = PROCESSED_DIR / f"{job_id}_replaced_preview.webm"
            if generate_webm_preview(out_file, webm_preview):
                preview_url = f"/api/files/processed/{webm_preview.name}"

        compliance = None
        if brand_kit and stream_client:
            try:
                compliance = validate_video_against_brand_kit(
                    stream_client=stream_client,
                    video_path=out_file,
                    brand_kit=brand_kit,
                    prompt=background_prompt or f"Background ({mode}: {background_color})",
                )
            except Exception as comp_exc:
                update_job(job_id, log=f"Stream Brand Review skipped: {comp_exc}")

        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Background replacement complete",
            log=f"Saved {out_file.name}",
            result={
                "output_url": preview_url,
                "download_url": f"/api/files/processed/{out_file.name}",
                "filename": out_file.name,
                "local_path": str(out_file),
                "has_alpha": False,
                "brandkit_id": brand_kit.get("brandkit_id") if brand_kit else None,
                "brand_id": brand_kit.get("dam_brand_id") if brand_kit else None,
                "brand_name": brand_kit.get("brand_name") if brand_kit else None,
                "brand_compliance": compliance,
                "metadata": get_video_metadata(out_file),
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
