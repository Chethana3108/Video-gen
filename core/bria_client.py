from __future__ import annotations

import mimetypes
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests

from config import BRIA_API_BASE, BRIA_API_KEY

_STATUS_CACHE: Dict[str, Any] = {"ts": 0.0, "data": None}


def _headers() -> Dict[str, str]:
    return {
        "api_token": BRIA_API_KEY,
        "Content-Type": "application/json",
    }


def check_bria_status(force: bool = False) -> Dict[str, Any]:
    now = time.time()
    if not force and _STATUS_CACHE["data"] and (now - _STATUS_CACHE["ts"]) < 60:
        return _STATUS_CACHE["data"]

    if not BRIA_API_KEY:
        data = {"connected": False, "detail": "BRIA_API_KEY is missing"}
        _STATUS_CACHE.update({"ts": now, "data": data})
        return data

    try:
        resp = requests.post(
            f"{BRIA_API_BASE}/video/upload",
            headers=_headers(),
            json={},
            timeout=15,
        )
        if resp.status_code == 200 and resp.json().get("result"):
            data = {
                "connected": True,
                "api_base": BRIA_API_BASE,
                "detail": "Bria Video API v2 ready",
            }
        else:
            data = {
                "connected": False,
                "detail": f"HTTP {resp.status_code}: {resp.text[:200]}",
            }
    except Exception as exc:
        data = {"connected": False, "detail": str(exc)}

    _STATUS_CACHE.update({"ts": now, "data": data})
    return data


def upload_video_to_bria(file_path: str | Path) -> str:
    """Request a presigned S3 upload URL from Bria v2 and upload with matching Content-Type."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    resp = requests.post(
        f"{BRIA_API_BASE}/video/upload",
        headers=_headers(),
        json={},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Bria presign failed ({resp.status_code}): {resp.text[:300]}")

    result = resp.json().get("result") or {}
    upload_url = result.get("upload_url")
    upload_fields = dict(result.get("upload_fields") or {})
    file_url = result.get("file_url")
    if not upload_url or not file_url:
        raise RuntimeError(f"Unexpected Bria presign response: {resp.text[:300]}")

    guessed_mime, _ = mimetypes.guess_type(str(path))
    mime_type = guessed_mime or "video/mp4"
    if not mime_type.startswith("video/"):
        mime_type = "video/mp4"

    # Bria S3 policy enforces ["starts-with", "$Content-Type", "video/"] in form fields
    upload_fields["Content-Type"] = mime_type

    with open(path, "rb") as fh:
        s3_resp = requests.post(
            upload_url,
            data=upload_fields,
            files={"file": (path.name, fh, mime_type)},
            timeout=300,
        )
    if s3_resp.status_code not in (200, 201, 204):
        raise RuntimeError(
            f"Bria S3 upload failed ({s3_resp.status_code}): {s3_resp.text[:300]}"
        )
    return file_url


def poll_bria_job(
    status_url: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    timeout: int = 600,
) -> Dict[str, Any]:
    start = time.time()
    ticks = 0
    while time.time() - start < timeout:
        ticks += 1
        resp = requests.get(
            status_url,
            headers={"api_token": BRIA_API_KEY},
            timeout=30,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Bria status poll failed ({resp.status_code}): {resp.text[:300]}")

        payload = resp.json()
        status = (payload.get("status") or "").upper()
        result = payload.get("result") or {}

        if status == "COMPLETED":
            out_url = result.get("video_url") or result.get("image_url") or result.get("url")
            if not out_url:
                raise RuntimeError(f"Bria completed without output URL: {payload}")
            return {"output_url": out_url, "payload": payload}

        if status in {"ERROR", "FAILED", "CANCELLED"}:
            err = payload.get("error") or payload.get("message") or str(payload)
            raise RuntimeError(f"Bria job failed: {err}")

        if progress_cb:
            pct = min(88, 30 + ticks * 3)
            progress_cb(pct, f"Bria cloud processing ({status or 'IN_PROGRESS'})...")
        time.sleep(2.0)

    raise TimeoutError(f"Bria job timed out after {timeout}s")


def remove_background(
    *,
    video_url: str,
    background_color: str = "Transparent",
    output_container_and_codec: str = "webm_vp9",
    auto_zoom: bool = False,
    preserve_audio: bool = True,
    auto_trim: bool = False,
) -> Dict[str, Any]:
    codec = output_container_and_codec
    if background_color == "Transparent" and codec == "mp4_h264":
        codec = "webm_vp9"

    payload = {
        "video": video_url,
        "background_color": background_color,
        "output_container_and_codec": codec,
        "auto_zoom": auto_zoom,
        "preserve_audio": preserve_audio,
        "auto_trim": auto_trim,
    }
    resp = requests.post(
        f"{BRIA_API_BASE}/video/edit/remove_background",
        headers=_headers(),
        json=payload,
        timeout=60,
    )
    if resp.status_code not in (200, 202):
        raise RuntimeError(f"Bria remove_background failed ({resp.status_code}): {resp.text[:400]}")
    return resp.json()


def replace_background(
    *,
    video_url: str,
    background_url: str,
    output_container_and_codec: str = "mp4_h264",
    preserve_audio: bool = True,
    auto_trim: bool = False,
) -> Dict[str, Any]:
    payload = {
        "video": video_url,
        "background_url": background_url,
        "output_container_and_codec": output_container_and_codec,
        "preserve_audio": preserve_audio,
        "auto_trim": auto_trim,
    }
    resp = requests.post(
        f"{BRIA_API_BASE}/video/edit/replace_background",
        headers=_headers(),
        json=payload,
        timeout=60,
    )
    if resp.status_code not in (200, 202):
        raise RuntimeError(f"Bria replace_background failed ({resp.status_code}): {resp.text[:400]}")
    return resp.json()


def generate_background_image(prompt: str, aspect_ratio: str = "16:9") -> str:
    payload = {
        "prompt": prompt,
        "aspect_ratio": aspect_ratio,
    }
    resp = requests.post(
        f"{BRIA_API_BASE}/image/generate",
        headers=_headers(),
        json=payload,
        timeout=60,
    )
    if resp.status_code not in (200, 202):
        raise RuntimeError(f"Bria image/generate failed ({resp.status_code}): {resp.text[:400]}")
    body = resp.json()
    if body.get("result") and (body["result"].get("image_url") or body["result"].get("url")):
        return body["result"].get("image_url") or body["result"].get("url")
    status_url = body.get("status_url")
    if not status_url:
        raise RuntimeError(f"Unexpected Bria image/generate response: {body}")
    polled = poll_bria_job(status_url, timeout=180)
    return polled["output_url"]


def download_file(url: str, dest_path: str | Path) -> Path:
    out = Path(dest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(out, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    return out
