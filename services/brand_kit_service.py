from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import requests
from dotenv import load_dotenv
from PIL import Image

from core.sitecore_dam import SitecoreDAMClient
from core.sitecore_stream import SitecoreStreamClient
from core.video_utils import get_video_metadata

_SERVICE_BACKEND_DIR = Path(__file__).resolve().parent.parent
if (_SERVICE_BACKEND_DIR / ".env").exists():
    load_dotenv(dotenv_path=_SERVICE_BACKEND_DIR / ".env", override=False)

logger = logging.getLogger(__name__)


def _extract_hexes_from_text(text: str) -> List[str]:
    if not text:
        return []
    matches = re.findall(r"#[0-9a-fA-F]{6}\b", text)
    seen: List[str] = []
    for m in matches:
        up = m.upper()
        if up not in seen:
            seen.append(up)
    return seen


def _find_matching_dam_brand_id(
    dam_client: Optional[SitecoreDAMClient],
    brand_name: str,
) -> Optional[int]:
    if not dam_client or not dam_client.is_configured or not brand_name:
        return None
    target = brand_name.strip().lower()
    try:
        for b in dam_client.list_brands():
            bname = str(b.get("name") or "").strip().lower()
            blabel = str(b.get("label") or "").strip().lower()
            if bname == target or blabel == target or target in bname or bname in target:
                return int(b["id"])
    except Exception as exc:
        logger.debug("DAM brand matching skipped: %s", exc)
    return None


def get_brand_kit(
    stream_client: SitecoreStreamClient,
    dam_client: Optional[SitecoreDAMClient],
    brandkit_id: str,
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """
    Loads Brand Kit & Brand Book Knowledge strictly from Sitecore Stream
    (Sections, populated Fields, Brand Book PDFs & Knowledge Chunks).
    """
    details = stream_client.get_brand_kit_details(brandkit_id, force_refresh=force_refresh)
    sections = details.get("sections") or []
    documents = details.get("documents") or []
    chunks = details.get("chunks") or []
    brand_name = details.get("brand_name") or details.get("name") or ""

    # Collect structured summaries directly from populated Stream sections (no invented defaults)
    section_map: Dict[str, str] = {}
    all_text_parts: List[str] = []
    for sec in sections:
        sec_name = str(sec.get("name") or "")
        field_texts = [
            f"{f['name']}: {f['value']}"
            for f in (sec.get("fields") or [])
            if f.get("value")
        ]
        if field_texts:
            joined = "\n".join(field_texts)
            section_map[sec_name] = joined
            all_text_parts.append(f"[{sec_name}]\n{joined}")

    for ch in chunks:
        if ch.get("content"):
            all_text_parts.append(str(ch["content"]))

    palette = _extract_hexes_from_text("\n".join(all_text_parts))
    dam_brand_id = _find_matching_dam_brand_id(dam_client, brand_name)

    return {
        "brandkit_id": details["brandkit_id"],
        "name": details["name"],
        "brand_name": brand_name,
        "industry": details.get("industry"),
        "company_url": details.get("company_url"),
        "description": details.get("description"),
        "logo_url": details.get("logo_url"),
        "status": details.get("status"),
        "updated_on": details.get("updated_on"),
        "dam_brand_id": dam_brand_id,
        "sections": sections,
        "documents": documents,
        "chunk_count": details.get("chunk_count", len(chunks)),
        "chunks_preview": [
            {
                "order": c.get("order"),
                "document_title": c.get("document_title"),
                "content": c.get("content"),
                "summary": c.get("summary"),
            }
            for c in chunks[:16]
        ],
        "palette": palette,
        "tone_of_voice": section_map.get("Tone of Voice"),
        "brand_context": section_map.get("Brand Context"),
        "visual_guidance": section_map.get("Visual Guidelines"),
        "image_style": section_map.get("Image Style"),
        "dos_and_donts": section_map.get("Dos and Dont's"),
        "doc_summary": documents[0].get("summary") if documents else None,
    }


def apply_brand_guardrails_to_prompt(
    *,
    brand_kit: Dict[str, Any],
    prompt: str,
    negative_prompt: str = "",
) -> Dict[str, Any]:
    """Enriches generation/background prompts directly from Sitecore Stream Brand Kit sections."""
    clean_prompt = (prompt or "").strip()
    bname = brand_kit.get("brand_name") or brand_kit.get("name") or "Brand"

    clauses: List[str] = []
    if brand_kit.get("industry"):
        clauses.append(f"Industry: {brand_kit['industry']}.")
    if brand_kit.get("visual_guidance"):
        clauses.append(brand_kit["visual_guidance"][:420])
    if brand_kit.get("image_style"):
        clauses.append(brand_kit["image_style"][:320])
    if brand_kit.get("tone_of_voice"):
        clauses.append(f"Brand Tone: {brand_kit['tone_of_voice'][:280]}")
    if brand_kit.get("dos_and_donts"):
        clauses.append(f"Dos & Don'ts: {brand_kit['dos_and_donts'][:280]}")
    if brand_kit.get("palette"):
        clauses.append(f"Brand Colors: {', '.join(brand_kit['palette'][:5])}.")
    if not clauses and brand_kit.get("doc_summary"):
        clauses.append(str(brand_kit["doc_summary"])[:500])

    enriched_prompt = clean_prompt
    if clauses:
        enriched_prompt = (
            f"{clean_prompt}\n\n"
            f"[Sitecore Stream Brand Kit — {bname}]\n"
            + " ".join(clauses)
        )

    neg_parts = [p.strip() for p in (negative_prompt,) if p and p.strip()]
    neg_addition = "competing brand logos, distorted brand text, off-brand watermarks"
    if neg_addition.lower() not in (negative_prompt or "").lower():
        neg_parts.append(neg_addition)

    return {
        "prompt": enriched_prompt,
        "negative_prompt": ", ".join(neg_parts),
    }


def _sample_video_frames(video_path: Path, count: int = 3) -> List[Image.Image]:
    frames: List[Image.Image] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return frames
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        steps = max(1, count)
        for i in range(steps):
            if total > 0:
                idx = int((i / max(1, steps - 1)) * max(0, total - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
    finally:
        cap.release()
    return frames


def _image_to_data_uri(im: Image.Image, max_side: int = 720) -> str:
    copy = im.copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    copy.convert("RGB").save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def validate_video_against_brand_kit(
    *,
    stream_client: SitecoreStreamClient,
    video_path: str | Path,
    brand_kit: Dict[str, Any],
    prompt: Optional[str] = None,
    script_text: Optional[str] = None,
    full_audit: bool = False,
) -> Dict[str, Any]:
    """
    Evaluates a video (sampled keyframes + creative prompt + voiceover script)
    using Sitecore Stream's official Brand Review AI (/api/skills/v1/brandreview/generate)
    against the published Brand Kit & Brand Book knowledge.
    """
    path = Path(video_path)
    meta = get_video_metadata(path)
    w = int(meta.get("width") or 0)
    h = int(meta.get("height") or 0)
    dur = float(meta.get("duration") or 0.0)
    fps = float(meta.get("fps") or 0.0)

    frames = _sample_video_frames(path, count=3 if full_audit else 2)

    input_payload: Dict[str, Any] = {
        "brand_name": brand_kit.get("brand_name") or brand_kit.get("name"),
        "video_specs": f"{w}x{h}, {dur:.2f}s, {fps:.1f}fps, audio={'yes' if meta.get('has_audio') else 'no'}",
        "creative_prompt": (prompt or "Brand promotional video").strip(),
    }
    if script_text and script_text.strip():
        input_payload["voiceover_script"] = script_text.strip()

    for idx, frm in enumerate(frames, start=1):
        input_payload[f"video_frame_{idx}"] = {
            "name": f"keyframe_{idx}.jpg",
            "type": "image",
            "url": _image_to_data_uri(frm),
            "mimeType": "image/jpeg",
            "detail": "high" if full_audit else "low",
        }

    all_sections = brand_kit.get("sections") or []
    sec_lookup = {s["id"]: s for s in all_sections if s.get("id")}
    if full_audit:
        target_sections = [{"sectionId": s["id"]} for s in all_sections if s.get("id")]
    else:
        # Focus on sections populated from the Brand Book PDF first for fast, relevant scoring
        populated = [s for s in all_sections if s.get("fields")]
        chosen = populated if populated else all_sections[:4]
        target_sections = [{"sectionId": s["id"]} for s in chosen if s.get("id")]

    raw_reviews = stream_client.generate_brand_review(
        brandkit_id=brand_kit["brandkit_id"],
        input_payload=input_payload,
        sections=target_sections or None,
    )

    checks: List[Dict[str, Any]] = []
    recommendations: List[str] = []
    scores_5: List[int] = []

    for rev in raw_reviews:
        sid = rev.get("sectionId") or ""
        sec_info = sec_lookup.get(sid) or {}
        sec_name = sec_info.get("name") or sid or "Stream Section"
        score_5 = int(rev.get("score") or 3)
        scores_5.append(score_5)

        if score_5 >= 4:
            status = "pass"
        elif score_5 == 3:
            status = "warn"
        else:
            status = "fail"

        reason = str(rev.get("reason") or "").strip()
        suggestion = str(rev.get("suggestion") or "").strip()
        checks.append(
            {
                "id": sid or sec_name.lower().replace(" ", "_"),
                "label": f"{sec_name} ({score_5}/5)",
                "status": status,
                "score_5": score_5,
                "detail": reason,
                "suggestion": suggestion,
            }
        )
        if status != "pass" and suggestion and suggestion not in recommendations:
            recommendations.append(f"[{sec_name}] {suggestion}")

    avg_5 = (sum(scores_5) / len(scores_5)) if scores_5 else 0.0
    score_pct = int(round((avg_5 / 5.0) * 100)) if scores_5 else 0
    passed = bool(scores_5) and avg_5 >= 3.0 and not any(c["status"] == "fail" for c in checks)

    return {
        "source": "sitecore_stream_brand_review",
        "passed": passed,
        "score": score_pct,
        "average_rating_5": round(avg_5, 2),
        "brandkit_id": brand_kit["brandkit_id"],
        "brand_name": brand_kit.get("brand_name") or brand_kit.get("name"),
        "checks": checks,
        "recommendations": recommendations[:5],
    }


def refine_prompt_with_gpt(
    *,
    prompt: str,
    negative_prompt: str = "",
    mode: str = "t2v",
    brand_kit: Optional[Dict[str, Any]] = None,
    checks: Optional[List[Dict[str, Any]]] = None,
    recommendations: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Rephrase a video generation prompt using OpenAI GPT based on Sitecore Stream
    Brand Kit rules and Brand Review comments/cautions.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured in backend .env."
        )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    clean_prompt = (prompt or "").strip()
    clean_neg = (negative_prompt or "").strip()
    is_i2v = mode.strip().lower() == "i2v"

    kit_lines: List[str] = []
    if brand_kit:
        bname = brand_kit.get("brand_name") or brand_kit.get("name") or "Brand"
        kit_lines.append(f"Brand Name: {bname}")
        if brand_kit.get("visual_guidance"):
            kit_lines.append(f"Visual Guidance: {brand_kit['visual_guidance']}")
        if brand_kit.get("image_style"):
            kit_lines.append(f"Image/Visual Style: {brand_kit['image_style']}")
        if brand_kit.get("tone_of_voice"):
            kit_lines.append(f"Tone of Voice: {brand_kit['tone_of_voice']}")
        if brand_kit.get("dos_and_donts"):
            kit_lines.append(f"Dos and Don'ts: {brand_kit['dos_and_donts']}")
        if brand_kit.get("palette"):
            kit_lines.append(f"Brand Color Palette: {', '.join(brand_kit['palette'])}")
        if brand_kit.get("brand_context"):
            kit_lines.append(f"Brand Context: {str(brand_kit['brand_context'])[:800]}")
        elif brand_kit.get("doc_summary"):
            kit_lines.append(f"Brand Book Summary: {str(brand_kit['doc_summary'])[:800]}")

    review_lines: List[str] = []
    for chk in checks or []:
        label = chk.get("label") or chk.get("id") or "Section"
        status = chk.get("status") or "warn"
        detail = str(chk.get("detail") or "").strip()
        suggestion = str(chk.get("suggestion") or "").strip()
        line = f"- [{status.upper()}] {label}: {detail}"
        if suggestion:
            line += f" | Suggestion: {suggestion}"
        review_lines.append(line)

    for rec in recommendations or []:
        if rec:
            review_lines.append(f"- Recommendation: {rec}")

    mode_instruction = (
        "Mode is IMAGE-TO-VIDEO (i2v): the user starts from a fixed image. "
        "Refine camera movement, lighting, color grading/atmosphere, motion pacing, and mood "
        "to address the brand review comments without inventing unrelated objects that contradict the input image."
        if is_i2v
        else "Mode is TEXT-TO-VIDEO (t2v): rewrite the full scene prompt so visuals, colors, composition, "
        "lighting, tone, and aesthetic align strictly with the brand guidelines and resolve every flagged issue."
    )

    system_msg = (
        "You are an expert commercial video prompt engineer and brand compliance coach. "
        "Rewrite video generation prompts so they follow the brand guidelines and resolve all cautions "
        "raised in the Sitecore Stream Brand Review while preserving the user's core creative intent. "
        "Return strict JSON with keys: "
        '"refined_prompt" (string, concise production-ready prompt under 120 words), '
        '"refined_negative_prompt" (string, comma-separated elements to avoid), '
        '"changes_summary" (string, 1-2 short sentences explaining what was fixed).'
    )

    user_msg = (
        f"{mode_instruction}\n\n"
        f"ORIGINAL PROMPT:\n{clean_prompt or '(none provided)'}\n\n"
        f"ORIGINAL NEGATIVE PROMPT:\n{clean_neg or '(none)'}\n\n"
        f"BRAND KIT GUIDELINES:\n{chr(10).join(kit_lines) if kit_lines else '(general brand polish)'}\n\n"
        f"BRAND REVIEW COMMENTS & CAUTIONS:\n"
        f"{chr(10).join(review_lines) if review_lines else '(Align visuals more closely with brand guidelines.)'}"
    )

    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.4,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        },
        timeout=45,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenAI prompt refinement failed ({resp.status_code}): {resp.text[:400]}")

    payload = resp.json()
    raw_content = (
        (((payload.get("choices") or [{}])[0]).get("message") or {}).get("content") or "{}"
    ).strip()
    try:
        parsed = json.loads(raw_content)
    except Exception:
        parsed = {}

    refined_prompt = str(parsed.get("refined_prompt") or clean_prompt).strip()
    refined_neg = str(parsed.get("refined_negative_prompt") or clean_neg).strip()
    changes_summary = str(
        parsed.get("changes_summary")
        or "Updated prompt to align visuals, tone, and brand cues with Brand Review feedback."
    ).strip()

    return {
        "refined_prompt": refined_prompt,
        "refined_negative_prompt": refined_neg,
        "changes_summary": changes_summary,
        "model": payload.get("model") or model,
    }
