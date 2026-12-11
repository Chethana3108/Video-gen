from __future__ import annotations

import logging
import mimetypes
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import AUDIO_DIR, EXPORTS_DIR, PROCESSED_DIR, SAMPLES_DIR, UPLOAD_DIR
from core import bria_client, elevenlabs_client
from core.sitecore_dam import SitecoreDAMClient
from core.sitecore_stream import SitecoreStreamClient
from core.video_utils import ensure_browser_compatible, get_video_metadata
from job_manager import create_job, get_job, list_jobs
from services.bria_service import run_bria_replace_background, run_bria_remove_background
from services.brand_kit_service import (
    apply_brand_guardrails_to_prompt,
    get_brand_kit,
    refine_prompt_with_gpt,
    validate_video_against_brand_kit,
)
from services.clip_editor import run_replace_clip, run_trim_clip
from services.prompt_video_service import (
    check_prompt_video_status,
    run_image_to_video_job,
    run_text_to_video_job,
)
from services.voiceover_service import (
    analyze_video,
    fit_script_to_video,
    merge_voiceover_to_video,
    suggest_scripts,
)

logger = logging.getLogger(__name__)
app = FastAPI(title="AI Video Studio Backend", version="3.0.0")
dam_client = SitecoreDAMClient()
stream_client = SitecoreStreamClient()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_FOLDER_MAP = {
    "uploads": UPLOAD_DIR,
    "audio": AUDIO_DIR,
    "processed": PROCESSED_DIR,
    "exports": EXPORTS_DIR,
    "samples": SAMPLES_DIR,
}

_SAMPLES_CACHE: Optional[List[Dict[str, Any]]] = None


def _ensure_sample_videos() -> None:
    existing = list(SAMPLES_DIR.glob("*.mp4"))
    if existing:
        return
    fallback = SAMPLES_DIR / "studio_demo_8s.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=24:duration=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(fallback),
    ]
    subprocess.run(cmd, capture_output=True, timeout=60)


def _resolve_video_path(video_id_or_path: str) -> Path:
    val = (video_id_or_path or "").strip()
    if not val:
        raise HTTPException(status_code=400, detail="Missing video reference")

    if "/api/files/" in val:
        rel = val.split("/api/files/", 1)[1].split("?", 1)[0]
        parts = rel.split("/", 1)
        if len(parts) == 2 and parts[0] in _FOLDER_MAP:
            candidate = _FOLDER_MAP[parts[0]] / Path(parts[1]).name
            if candidate.exists():
                return candidate

    name_only = Path(val).name
    for folder in (UPLOAD_DIR, SAMPLES_DIR, PROCESSED_DIR, AUDIO_DIR, EXPORTS_DIR):
        candidate = folder / name_only
        if candidate.exists():
            return candidate

    direct = Path(val)
    if direct.exists() and direct.is_file():
        return direct

    raise HTTPException(status_code=404, detail=f"Video or file not found: {val}")


# ----------------------------- Health & Status ----------------------------- #


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "AI Video Studio",
        "sitecore_configured": dam_client.is_configured,
        "sitecore_ch_url": dam_client.ch_url,
        "capabilities": [
            "prompt_text_to_video",
            "prompt_image_to_video",
            "remove_background",
            "replace_background",
            "voiceover_sync",
            "clip_editor",
            "dam_integration",
        ],
    }


@app.get("/api/generate/status")
def generate_status(force: bool = False, api_key: Optional[str] = None):
    return check_prompt_video_status(api_key=api_key, force=force)


@app.get("/api/bria/status")
def bria_status(force: bool = False):
    return bria_client.check_bria_status(force=force)


@app.get("/api/elevenlabs/status")
def elevenlabs_status(force: bool = False):
    return elevenlabs_client.check_status(force=force)


# ----------------------------- Sitecore Stream Brand Kits ----------------------------- #


@app.get("/api/stream/brandkits")
def list_stream_brandkits():
    try:
        kits = stream_client.list_brand_kits()
        return {"brandkits": kits, "total": len(kits)}
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed loading Brand Kits from Sitecore Stream: {exc}",
        )


@app.get("/api/stream/brandkits/{brandkit_id}")
def get_stream_brandkit(brandkit_id: str, refresh: bool = False):
    try:
        return get_brand_kit(stream_client, dam_client, brandkit_id, force_refresh=refresh)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Failed loading Sitecore Stream Brand Kit '{brandkit_id}': {exc}",
        )


class ValidateBrandVideoRequest(BaseModel):
    video_id: str
    brandkit_id: str
    prompt: Optional[str] = None
    script_text: Optional[str] = None
    full_audit: bool = False


@app.post("/api/brand/validate-video")
def validate_brand_video_endpoint(req: ValidateBrandVideoRequest):
    src = _resolve_video_path(req.video_id)
    try:
        kit = get_brand_kit(stream_client, dam_client, req.brandkit_id)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Sitecore Stream Brand Kit '{req.brandkit_id}' not found: {exc}",
        )
    try:
        return validate_video_against_brand_kit(
            stream_client=stream_client,
            video_path=src,
            brand_kit=kit,
            prompt=req.prompt,
            script_text=req.script_text,
            full_audit=req.full_audit,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Sitecore Stream Brand Review failed: {exc}")


class RefineBrandPromptRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    mode: str = "t2v"
    brandkit_id: Optional[str] = None
    checks: List[Dict[str, Any]] = []
    recommendations: List[str] = []


@app.post("/api/brand/refine-prompt")
def refine_brand_prompt_endpoint(req: RefineBrandPromptRequest):
    kit: Optional[Dict[str, Any]] = None
    if req.brandkit_id:
        try:
            kit = get_brand_kit(stream_client, dam_client, req.brandkit_id)
        except Exception as exc:
            logger.warning("Continuing prompt refinement without full Brand Kit '%s': %s", req.brandkit_id, exc)
    try:
        return refine_prompt_with_gpt(
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            mode=req.mode,
            brand_kit=kit,
            checks=req.checks,
            recommendations=req.recommendations,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"GPT prompt refinement failed: {exc}")


# ----------------------------- Sitecore Content Hub DAM ----------------------------- #


@app.get("/api/dam/brands")
def list_dam_brands():
    try:
        brands = dam_client.list_brands()
        return {"brands": brands, "total": len(brands)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed loading brands from Sitecore DAM: {exc}")


@app.get("/api/dam/assets")
def list_dam_assets(
    response: Response,
    media_type: Optional[str] = Query(default="all", description="Filter by 'video', 'image', or 'all'"),
    query: Optional[str] = None,
    brand_id: Optional[int] = None,
    take: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    try:
        effective_take = None if (take is None or take == 40) else take
        assets = dam_client.list_assets(
            media_type=media_type or "all",
            take=effective_take,
            filter_query=query,
            brand_id=brand_id,
        )
        return {
            "assets": assets,
            "total": len(assets),
            "media_type": media_type or "all",
            "brand_id": brand_id,
            "browse_url": dam_client.browse_url,
            "realtime": True,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/dam/asset/{asset_id}")
def get_dam_asset(asset_id: int):
    try:
        return dam_client.get_asset_by_id(asset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Asset #{asset_id} not found: {exc}")


class SelectDamVideoRequest(BaseModel):
    asset_id: int


@app.post("/api/dam/select-video")
def select_dam_video(req: SelectDamVideoRequest):
    try:
        details = dam_client.get_asset_by_id(req.asset_id)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"DAM asset #{req.asset_id} not found: {exc}")

    delivery_url = details.get("delivery_url")
    if not delivery_url:
        raise HTTPException(
            status_code=404,
            detail=f"Unable to locate downloadable video stream for DAM asset #{req.asset_id}.",
        )

    orig_name = Path(details.get("filename") or f"dam_{req.asset_id}.mp4")
    ext = orig_name.suffix.lower() or ".mp4"
    dest_path = UPLOAD_DIR / f"dam_{req.asset_id}_{uuid.uuid4().hex[:6]}{ext}"

    try:
        dam_client.download_asset_to_file(delivery_url, dest_path)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed downloading video from Sitecore DAM: {exc}")

    playable_path = ensure_browser_compatible(dest_path)
    meta = get_video_metadata(playable_path)

    return {
        "video_id": playable_path.name,
        "filename": playable_path.name,
        "original_name": details.get("filename") or details.get("title") or playable_path.name,
        "url": f"/api/files/uploads/{playable_path.name}",
        "metadata": meta,
        "dam_asset_id": req.asset_id,
        "dam_asset_title": details.get("title") or details.get("filename"),
        "brand_id": details.get("brand_id"),
        "brand_name": details.get("brand_name"),
    }


class ApproveAndSaveVideoRequest(BaseModel):
    video_id: str
    source_asset_id: Optional[int] = None
    source_asset_name: Optional[str] = None
    prompt: Optional[str] = None
    filename: Optional[str] = None
    title: Optional[str] = None
    brand_id: Optional[int] = None
    tool: Optional[str] = None


@app.post("/api/dam/approve-and-save")
@app.post("/api/approve-and-save")
def approve_and_save_video_to_dam(req: ApproveAndSaveVideoRequest):
    video_path = _resolve_video_path(req.video_id)
    actual_ext = video_path.suffix.lower() or ".mp4"

    filename = (req.filename or "").strip()
    if not filename:
        filename = dam_client.generate_suggested_filename(
            source_name=req.source_asset_name,
            prompt=req.prompt,
            ext=actual_ext,
            tool_label=req.tool or "StudioVideo",
        )
    elif "." not in Path(filename).name:
        filename = f"{filename}{actual_ext}"

    title = (req.title or "").strip() or Path(filename).stem.replace("_", " ")

    try:
        result = dam_client.save_approved_campaign_asset(
            file_bytes_or_path=video_path,
            filename=filename,
            title=title,
            source_asset_id=req.source_asset_id,
            source_asset_name=req.source_asset_name,
            prompt=req.prompt,
            model_identifier=req.tool or "ai-video-studio",
            brand_id=req.brand_id,
        )
        return {
            "success": True,
            "asset_id": result.get("asset_id"),
            "filename": filename,
            "title": title,
            "source_asset_id": req.source_asset_id or 0,
            "create_tab_url": result.get("create_tab_url"),
            "asset_url": result.get("asset_url"),
            "browse_url": result.get("browse_url"),
            "public_url": result.get("public_url"),
            "public_link_id": result.get("public_link_id"),
            "message": (
                f"Successfully created new video asset #{result.get('asset_id')} "
                "with Public Link in Sitecore Content Hub Create Tab."
            ),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sitecore DAM asset creation failed: {exc}")


# ----------------------------- Files & Samples ----------------------------- #


@app.get("/api/videos/samples")
def list_samples(refresh: bool = False):
    global _SAMPLES_CACHE
    if _SAMPLES_CACHE is not None and not refresh:
        return {"samples": _SAMPLES_CACHE}

    _ensure_sample_videos()
    items: List[Dict[str, Any]] = []
    label_map = {
        "sample_model_portrait.mp4": ("Portrait Subject Studio", "Best for Background Removal & Change"),
        "sample_product_commercial.mp4": ("Product Showcase 16:9", "Best for AI Backgrounds & Clip Editing"),
        "studio_demo_8s.mp4": ("Studio Architecture Demo (8s)", "Best for AI Voiceover Timing & Clips"),
    }
    for path in sorted(SAMPLES_DIR.glob("*.mp4")):
        title, tag = label_map.get(path.name, (path.stem.replace("_", " ").title(), "Sample Clip"))
        items.append(
            {
                "id": path.name,
                "name": title,
                "subtitle": tag,
                "filename": path.name,
                "url": f"/api/files/samples/{path.name}",
                "metadata": get_video_metadata(path),
            }
        )
    _SAMPLES_CACHE = items
    return {"samples": items}


@app.post("/api/videos/upload")
def upload_video(file: UploadFile = File(...)):
    orig_name = Path(file.filename or "upload.mp4")
    ext = orig_name.suffix.lower() or ".mp4"
    dest_name = f"vid_{uuid.uuid4().hex[:10]}{ext}"
    dest_path = UPLOAD_DIR / dest_name

    with open(dest_path, "wb") as out_fh:
        while True:
            chunk = file.file.read(1024 * 1024)
            if not chunk:
                break
            out_fh.write(chunk)

    playable_path = ensure_browser_compatible(dest_path)
    meta = get_video_metadata(playable_path)

    return {
        "video_id": playable_path.name,
        "filename": playable_path.name,
        "original_name": orig_name.name,
        "url": f"/api/files/uploads/{playable_path.name}",
        "metadata": meta,
    }


@app.post("/api/media/upload")
def upload_media(file: UploadFile = File(...)):
    orig_name = Path(file.filename or "asset.bin")
    ext = orig_name.suffix.lower() or ".bin"
    dest_name = f"asset_{uuid.uuid4().hex[:10]}{ext}"
    dest_path = UPLOAD_DIR / dest_name
    with open(dest_path, "wb") as out_fh:
        shutil.copyfileobj(file.file, out_fh, length=1024 * 1024)
    return {
        "filename": dest_path.name,
        "local_path": str(dest_path),
        "url": f"/api/files/uploads/{dest_path.name}",
    }


@app.get("/api/files/{folder}/{filename}")
async def serve_file(folder: str, filename: str):
    if folder not in _FOLDER_MAP:
        raise HTTPException(status_code=404, detail="Invalid storage folder")
    safe_name = Path(filename).name
    target = _FOLDER_MAP[folder] / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    ext = target.suffix.lower()
    mime_overrides = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    media_type = mime_overrides.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    return FileResponse(path=target, media_type=media_type, filename=safe_name)


# ----------------------------- Jobs ----------------------------- #


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs")
def get_jobs_list(limit: int = 20):
    return {"jobs": list_jobs(limit=limit)}


# ----------------------------- Prompt & Image-to-Video ----------------------------- #


class TextToVideoRequest(BaseModel):
    prompt: str
    negative_prompt: str = "blurry, distorted, static, watermark, text, low quality"
    aspect_ratio: str = "16:9"
    resolution: str = "720p"
    duration_seconds: float = 5.0
    seed: int = 42
    randomize_seed: bool = True
    api_key: Optional[str] = None
    brandkit_id: Optional[str] = None
    brand_id: Optional[int] = None


@app.post("/api/generate/text-to-video")
def generate_text_to_video_endpoint(req: TextToVideoRequest, background_tasks: BackgroundTasks):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    brand_kit = None
    brand_name = None
    dam_brand_id = req.brand_id
    final_prompt = req.prompt.strip()
    final_neg = req.negative_prompt

    if req.brandkit_id:
        brand_kit = get_brand_kit(stream_client, dam_client, req.brandkit_id)
        brand_name = brand_kit.get("brand_name") or brand_kit.get("name")
        dam_brand_id = dam_brand_id or brand_kit.get("dam_brand_id")
        guarded = apply_brand_guardrails_to_prompt(
            brand_kit=brand_kit,
            prompt=final_prompt,
            negative_prompt=final_neg,
        )
        final_prompt = guarded["prompt"]
        final_neg = guarded["negative_prompt"]

    job = create_job(
        "text_to_video",
        {
            "prompt": req.prompt,
            "aspect_ratio": req.aspect_ratio,
            "resolution": req.resolution,
            "brandkit_id": req.brandkit_id,
            "brand_id": dam_brand_id,
            "brand_name": brand_name,
        },
    )
    background_tasks.add_task(
        run_text_to_video_job,
        job_id=job["job_id"],
        prompt=final_prompt,
        negative_prompt=final_neg,
        aspect_ratio=req.aspect_ratio,
        resolution=req.resolution,
        duration_seconds=req.duration_seconds,
        seed=req.seed,
        randomize_seed=req.randomize_seed,
        api_key=req.api_key,
        brand_id=dam_brand_id,
        brandkit_id=req.brandkit_id,
        brand_name=brand_name,
        brand_kit=brand_kit,
        stream_client=stream_client if brand_kit else None,
    )
    return job


@app.post("/api/generate/image-to-video")
def generate_image_to_video_endpoint(
    background_tasks: BackgroundTasks,
    image: Optional[UploadFile] = File(None),
    asset_id: Optional[int] = Form(None),
    prompt: str = Form("Smooth cinematic motion with natural lighting"),
    negative_prompt: str = Form("blurry, distorted, static, watermark, text, low quality"),
    aspect_ratio: Optional[str] = Form(None),
    resolution: str = Form("720p"),
    duration_seconds: float = Form(5.0),
    seed: int = Form(42),
    randomize_seed: bool = Form(True),
    api_key: Optional[str] = Form(None),
    brandkit_id: Optional[str] = Form(None),
    brand_id: Optional[int] = Form(None),
):
    source_asset_name: Optional[str] = None
    resolved_brand_id: Optional[int] = brand_id
    brand_name: Optional[str] = None

    if asset_id is not None:
        try:
            details = dam_client.get_asset_by_id(asset_id)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"DAM image asset #{asset_id} not found: {exc}")
        delivery_url = details.get("delivery_url")
        if not delivery_url:
            raise HTTPException(status_code=404, detail=f"No downloadable image file found for DAM asset #{asset_id}.")
        orig = Path(details.get("filename") or f"dam_{asset_id}.png")
        ext = orig.suffix.lower() or ".png"
        saved = UPLOAD_DIR / f"i2v_dam_{asset_id}_{uuid.uuid4().hex[:6]}{ext}"
        try:
            dam_client.download_asset_to_file(delivery_url, saved)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed downloading image from Sitecore DAM: {exc}")
        source_asset_name = details.get("title") or details.get("filename") or orig.name
        if not resolved_brand_id:
            resolved_brand_id = details.get("brand_id")
        brand_name = details.get("brand_name")
    elif image is not None and image.filename:
        orig = Path(image.filename or "frame.png")
        ext = orig.suffix.lower() or ".png"
        saved = UPLOAD_DIR / f"i2v_{uuid.uuid4().hex[:10]}{ext}"
        with open(saved, "wb") as out_fh:
            shutil.copyfileobj(image.file, out_fh, length=1024 * 1024)
    else:
        raise HTTPException(status_code=400, detail="Either an uploaded image or a Sitecore DAM asset_id is required.")

    brand_kit = None
    final_prompt = prompt.strip() or "Smooth cinematic motion"
    final_neg = negative_prompt

    if brandkit_id:
        brand_kit = get_brand_kit(stream_client, dam_client, brandkit_id)
        brand_name = brand_name or brand_kit.get("brand_name") or brand_kit.get("name")
        resolved_brand_id = resolved_brand_id or brand_kit.get("dam_brand_id")
        guarded = apply_brand_guardrails_to_prompt(
            brand_kit=brand_kit,
            prompt=final_prompt,
            negative_prompt=final_neg,
        )
        final_prompt = guarded["prompt"]
        final_neg = guarded["negative_prompt"]

    job = create_job(
        "image_to_video",
        {
            "prompt": prompt,
            "image": orig.name,
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "source_asset_id": asset_id,
            "source_asset_name": source_asset_name,
            "brandkit_id": brandkit_id,
            "brand_id": resolved_brand_id,
            "brand_name": brand_name,
        },
    )
    background_tasks.add_task(
        run_image_to_video_job,
        job_id=job["job_id"],
        image_path=str(saved),
        prompt=final_prompt,
        negative_prompt=final_neg,
        aspect_ratio=aspect_ratio,
        resolution=resolution,
        duration_seconds=duration_seconds,
        seed=seed,
        randomize_seed=randomize_seed,
        api_key=api_key,
        source_asset_id=asset_id,
        source_asset_name=source_asset_name,
        brand_id=resolved_brand_id,
        brandkit_id=brandkit_id,
        brand_name=brand_name,
        brand_kit=brand_kit,
        stream_client=stream_client if brand_kit else None,
    )
    return job


# ----------------------------- Background Editing ----------------------------- #


class BriaRemoveBgRequest(BaseModel):
    video_id: str
    background_color: str = "Transparent"
    output_container_and_codec: str = "webm_vp9"
    auto_zoom: bool = False
    preserve_audio: bool = True
    auto_trim: bool = False


@app.post("/api/bria/remove-background")
def bria_remove_bg_endpoint(req: BriaRemoveBgRequest, background_tasks: BackgroundTasks):
    src = _resolve_video_path(req.video_id)
    job = create_job("remove_background", {"video": src.name, "bg": req.background_color})
    background_tasks.add_task(
        run_bria_remove_background,
        job_id=job["job_id"],
        video_path=str(src),
        background_color=req.background_color,
        output_container_and_codec=req.output_container_and_codec,
        auto_zoom=req.auto_zoom,
        preserve_audio=req.preserve_audio,
        auto_trim=req.auto_trim,
    )
    return job


@app.post("/api/bria/replace-background")
def bria_replace_bg_endpoint(
    background_tasks: BackgroundTasks,
    video_id: str = Form(...),
    mode: str = Form("prompt"),
    background_prompt: str = Form(""),
    background_color: str = Form("#0F172A"),
    output_container_and_codec: str = Form("mp4_h264"),
    preserve_audio: bool = Form(True),
    auto_trim: bool = Form(False),
    brandkit_id: Optional[str] = Form(None),
    background_file: Optional[UploadFile] = File(None),
):
    src = _resolve_video_path(video_id)
    bg_path: Optional[str] = None
    if background_file is not None and background_file.filename:
        ext = Path(background_file.filename).suffix.lower() or ".png"
        saved_bg = UPLOAD_DIR / f"bg_{uuid.uuid4().hex[:8]}{ext}"
        with open(saved_bg, "wb") as out_fh:
            shutil.copyfileobj(background_file.file, out_fh, length=1024 * 1024)
        bg_path = str(saved_bg)

    brand_kit = get_brand_kit(stream_client, dam_client, brandkit_id) if brandkit_id else None
    final_bg_prompt = background_prompt
    if brand_kit and mode == "prompt":
        guarded = apply_brand_guardrails_to_prompt(
            brand_kit=brand_kit,
            prompt=background_prompt or "modern architectural photography studio",
        )
        final_bg_prompt = guarded["prompt"]

    job = create_job("replace_background", {"video": src.name, "mode": mode, "brandkit_id": brandkit_id})
    background_tasks.add_task(
        run_bria_replace_background,
        job_id=job["job_id"],
        video_path=str(src),
        mode=mode,
        background_prompt=final_bg_prompt,
        background_color=background_color,
        background_file_path=bg_path,
        output_container_and_codec=output_container_and_codec,
        preserve_audio=preserve_audio,
        auto_trim=auto_trim,
        brand_kit=brand_kit,
        stream_client=stream_client if brand_kit else None,
    )
    return job


# ----------------------------- Voiceover Studio ----------------------------- #


class VideoRefRequest(BaseModel):
    video_id: str


@app.post("/api/videos/analyze")
def analyze_video_endpoint(req: VideoRefRequest):
    src = _resolve_video_path(req.video_id)
    return analyze_video(src)


@app.get("/api/voiceover/voices")
def list_voices_endpoint():
    return {"voices": elevenlabs_client.list_voices()}


@app.get("/api/voiceover/models")
def list_models_endpoint():
    return {"models": elevenlabs_client.list_models()}


class SuggestScriptsRequest(BaseModel):
    topic: str = ""
    video_duration: float = 8.0
    tone: str = "Professional"
    brandkit_id: Optional[str] = None


@app.post("/api/voiceover/suggest-scripts")
def suggest_scripts_endpoint(req: SuggestScriptsRequest):
    brand_kit = (
        get_brand_kit(stream_client, dam_client, req.brandkit_id)
        if req.brandkit_id
        else None
    )
    return suggest_scripts(
        topic=req.topic,
        video_duration=req.video_duration,
        tone=req.tone,
        brand_kit=brand_kit,
    )


class FitScriptRequest(BaseModel):
    script_text: str
    video_duration: float
    delay_seconds: float = 0.0


@app.post("/api/voiceover/fit-script")
def fit_script_endpoint(req: FitScriptRequest):
    return fit_script_to_video(
        script_text=req.script_text,
        video_duration=req.video_duration,
        delay_seconds=req.delay_seconds,
    )


class GenerateVoiceoverRequest(BaseModel):
    text: str
    voice_id: str
    model_id: str = "eleven_multilingual_v2"
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.15
    speed: float = 1.0
    use_speaker_boost: bool = True
    video_id: Optional[str] = None
    auto_fit_to_video: bool = False
    delay_seconds: float = 0.0


@app.post("/api/voiceover/generate")
def generate_voiceover_endpoint(req: GenerateVoiceoverRequest):
    text_to_speak = req.text.strip()
    fit_info = None
    if req.auto_fit_to_video and req.video_id:
        src = _resolve_video_path(req.video_id)
        meta = get_video_metadata(src)
        fit_info = fit_script_to_video(
            script_text=text_to_speak,
            video_duration=float(meta["duration"] or 5.0),
            delay_seconds=req.delay_seconds,
        )
        if fit_info["fitted_script"]:
            text_to_speak = fit_info["fitted_script"]

    tts = elevenlabs_client.synthesize_speech(
        text=text_to_speak,
        voice_id=req.voice_id,
        model_id=req.model_id,
        stability=req.stability,
        similarity_boost=req.similarity_boost,
        style=req.style,
        speed=req.speed,
        use_speaker_boost=req.use_speaker_boost,
    )
    return {
        **tts,
        "text_spoken": text_to_speak,
        "audio_url": f"/api/files/audio/{tts['mp3_filename']}",
        "wav_url": f"/api/files/audio/{tts['wav_filename']}",
        "fit_info": fit_info,
    }


class MergeVoiceoverRequest(BaseModel):
    video_id: str
    audio_filename: str
    delay_seconds: float = 0.0
    voice_volume: float = 1.0
    original_audio_volume: float = 0.25
    keep_original_audio: bool = False
    auto_sync: bool = True
    brandkit_id: Optional[str] = None
    script_text: Optional[str] = None


@app.post("/api/voiceover/merge")
def merge_voiceover_endpoint(req: MergeVoiceoverRequest):
    video_path = _resolve_video_path(req.video_id)
    audio_path = _resolve_video_path(req.audio_filename)
    stem = f"vo_{uuid.uuid4().hex[:8]}"
    res = merge_voiceover_to_video(
        video_path=video_path,
        audio_path=audio_path,
        output_stem=stem,
        delay_seconds=req.delay_seconds,
        voice_volume=req.voice_volume,
        original_audio_volume=req.original_audio_volume,
        keep_original_audio=req.keep_original_audio,
        auto_sync=req.auto_sync,
    )
    if req.brandkit_id:
        try:
            kit = get_brand_kit(stream_client, dam_client, req.brandkit_id)
            res["brand_compliance"] = validate_video_against_brand_kit(
                stream_client=stream_client,
                video_path=res["local_path"],
                brand_kit=kit,
                script_text=req.script_text,
            )
        except Exception as exc:
            logger.warning("Stream Brand Review skipped on voiceover merge: %s", exc)
    return res


# ----------------------------- Clip Editor ----------------------------- #


class TrimClipRequest(BaseModel):
    video_id: str
    start_time: float
    end_time: float


@app.post("/api/clip-editor/trim")
def clip_trim_endpoint(req: TrimClipRequest, background_tasks: BackgroundTasks):
    src = _resolve_video_path(req.video_id)
    job = create_job("clip_trim", {"video": src.name})
    background_tasks.add_task(
        run_trim_clip,
        job_id=job["job_id"],
        video_path=str(src),
        start_time=req.start_time,
        end_time=req.end_time,
    )
    return job


@app.post("/api/clip-editor/replace")
def clip_replace_endpoint(
    background_tasks: BackgroundTasks,
    video_id: str = Form(...),
    start_time: float = Form(...),
    end_time: float = Form(...),
    replacement_mode: str = Form("ai_scene"),
    prompt: str = Form(""),
    replacement_file: Optional[UploadFile] = File(None),
):
    src = _resolve_video_path(video_id)
    rep_path: Optional[str] = None
    if replacement_file is not None and replacement_file.filename:
        ext = Path(replacement_file.filename).suffix.lower() or ".mp4"
        saved_rep = UPLOAD_DIR / f"rep_{uuid.uuid4().hex[:8]}{ext}"
        with open(saved_rep, "wb") as out_fh:
            shutil.copyfileobj(replacement_file.file, out_fh, length=1024 * 1024)
        rep_path = str(saved_rep)

    job = create_job("clip_replace", {"video": src.name, "mode": replacement_mode})
    background_tasks.add_task(
        run_replace_clip,
        job_id=job["job_id"],
        video_path=str(src),
        start_time=start_time,
        end_time=end_time,
        replacement_mode=replacement_mode,
        prompt=prompt,
        replacement_video_path=rep_path,
    )
    return job


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
