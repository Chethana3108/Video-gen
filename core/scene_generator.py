from __future__ import annotations

import math
import re
from typing import Iterator, List, Tuple

import cv2
import numpy as np
import requests

from config import OPENVERSE_USER_AGENT

_STOPWORDS = {
    "a",
    "an",
    "the",
    "in",
    "on",
    "at",
    "of",
    "with",
    "for",
    "to",
    "and",
    "or",
    "showing",
    "scene",
    "video",
    "shot",
    "clip",
    "footage",
    "ultra",
    "realistic",
    "cinematic",
    "4k",
    "hd",
}


def _extract_search_query(prompt: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9]+", prompt.lower())
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    if not filtered:
        return "modern architecture"
    return " ".join(filtered[:5])


def _fetch_openverse_image(query: str) -> np.ndarray | None:
    try:
        resp = requests.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 8},
            headers={"User-Agent": OPENVERSE_USER_AGENT},
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        results = resp.json().get("results") or []
        for item in results:
            img_url = item.get("url") or item.get("thumbnail")
            w = item.get("width") or 0
            h = item.get("height") or 0
            if not img_url or (w and h and w < 600):
                continue
            try:
                img_resp = requests.get(
                    img_url,
                    headers={"User-Agent": OPENVERSE_USER_AGENT},
                    timeout=10,
                )
                if img_resp.status_code != 200:
                    continue
                arr = np.frombuffer(img_resp.content, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None and decoded.shape[0] >= 360 and decoded.shape[1] >= 480:
                    return decoded
            except Exception:
                continue
    except Exception:
        return None
    return None


def _fetch_wikimedia_image(query: str) -> np.ndarray | None:
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 6,
                "prop": "imageinfo",
                "iiprop": "url|size",
                "format": "json",
            },
            headers={"User-Agent": OPENVERSE_USER_AGENT},
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        pages = (resp.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            url = infos[0].get("url")
            if not url or not any(url.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png")):
                continue
            img_resp = requests.get(url, headers={"User-Agent": OPENVERSE_USER_AGENT}, timeout=10)
            if img_resp.status_code != 200:
                continue
            arr = np.frombuffer(img_resp.content, dtype=np.uint8)
            decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if decoded is not None and decoded.shape[0] >= 360 and decoded.shape[1] >= 480:
                return decoded
    except Exception:
        return None
    return None


def _generate_architectural_scene(prompt: str, width: int, height: int) -> np.ndarray:
    """High-detail procedural fallback with perspective geometry and warm lighting."""
    w, h = max(640, width), max(360, height)
    img = np.zeros((h, w, 3), dtype=np.uint8)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    sky_b = (210 - 110 * y_norm).astype(np.uint8)
    sky_g = (165 - 60 * y_norm).astype(np.uint8)
    sky_r = (115 - 25 * y_norm).astype(np.uint8)
    img[:, :, 0] = sky_b
    img[:, :, 1] = sky_g
    img[:, :, 2] = sky_r

    horizon_y = int(h * 0.56)
    cv2.rectangle(img, (0, horizon_y), (w, h), (44, 48, 56), -1)

    sun_x, sun_y = int(w * 0.78), int(h * 0.24)
    for radius, alpha in [(220, 0.10), (140, 0.16), (80, 0.24)]:
        overlay = img.copy()
        cv2.circle(overlay, (sun_x, sun_y), radius, (140, 210, 255), -1)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    rng = np.random.default_rng(abs(hash(prompt)) % (2**31))
    x = 20
    while x < w - 40:
        bw = int(rng.integers(max(50, w // 18), max(90, w // 9)))
        bh = int(rng.integers(int(h * 0.16), int(h * 0.48)))
        top_y = max(30, horizon_y - bh)
        base_tone = int(rng.integers(50, 95))
        cv2.rectangle(img, (x, top_y), (x + bw, horizon_y), (base_tone + 18, base_tone + 10, base_tone), -1)
        cv2.rectangle(img, (x, top_y), (x + bw, horizon_y), (base_tone + 35, base_tone + 28, base_tone + 20), 2)
        for wy in range(top_y + 12, horizon_y - 12, 18):
            for wx in range(x + 10, x + bw - 12, 18):
                lit = rng.random() > 0.35
                color = (180, 225, 255) if lit else (65, 72, 84)
                cv2.rectangle(img, (wx, wy), (wx + 9, wy + 10), color, -1)
        x += bw + int(rng.integers(8, 22))

    # Perspective street markings and reflective sheen
    for idx in range(1, 10):
        py = horizon_y + int(((idx / 10.0) ** 1.6) * (h - horizon_y))
        cv2.line(img, (0, py), (w, py), (58, 63, 72), 1)
    cv2.line(img, (int(w * 0.5), horizon_y), (int(w * 0.15), h), (160, 175, 195), 2)
    cv2.line(img, (int(w * 0.5), horizon_y), (int(w * 0.85), h), (160, 175, 195), 2)

    return img


def generate_scene_frames(
    prompt: str,
    width: int,
    height: int,
    num_frames: int,
) -> Tuple[str, Iterator[np.ndarray]]:
    """Fetch/synthesize a high-detail keyframe and yield smooth Ken Burns BGR frames."""
    query = _extract_search_query(prompt)
    source = "openverse"
    base_img = _fetch_openverse_image(query)
    if base_img is None:
        source = "wikimedia"
        base_img = _fetch_wikimedia_image(query)
    if base_img is None:
        source = "procedural_architecture"
        base_img = _generate_architectural_scene(prompt, width, height)

    # Upscale clean canvas 15% larger than target so Ken Burns pan/zoom stays razor sharp
    canvas_w = max(width + 64, int(round(width * 1.16)))
    canvas_h = max(height + 36, int(round(height * 1.16)))
    src_h, src_w = base_img.shape[:2]
    scale = max(canvas_w / src_w, canvas_h / src_h)
    resized = cv2.resize(
        base_img,
        (int(math.ceil(src_w * scale)), int(math.ceil(src_h * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    rh, rw = resized.shape[:2]
    x0 = max(0, (rw - canvas_w) // 2)
    y0 = max(0, (rh - canvas_h) // 2)
    canvas = resized[y0 : y0 + canvas_h, x0 : x0 + canvas_w]

    total = max(1, int(num_frames))

    def _iter_frames() -> Iterator[np.ndarray]:
        max_dx = max(1, canvas_w - width)
        max_dy = max(1, canvas_h - height)
        for i in range(total):
            t = i / max(1, total - 1)
            # Smooth ease-in-out
            eased = 0.5 - 0.5 * math.cos(math.pi * t)
            zoom = 1.0 + 0.08 * eased
            crop_w = int(round(width / zoom * 1.08))
            crop_h = int(round(height / zoom * 1.08))
            crop_w = min(canvas_w, max(width, crop_w))
            crop_h = min(canvas_h, max(height, crop_h))
            cx = int(round((canvas_w - crop_w) * (0.25 + 0.5 * eased)))
            cy = int(round((canvas_h - crop_h) * (0.45 - 0.2 * eased)))
            cx = max(0, min(max_dx, cx))
            cy = max(0, min(max_dy, cy))
            patch = canvas[cy : cy + crop_h, cx : cx + crop_w]
            frame = cv2.resize(patch, (width, height), interpolation=cv2.INTER_LINEAR)
            yield frame

    return source, _iter_frames()
