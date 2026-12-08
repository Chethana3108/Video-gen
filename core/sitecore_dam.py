"""
Universal Sitecore Content Hub DAM Client for AI Video Studio.
Handles real-time image and video asset retrieval, streaming downloads,
and verified asset ingestion into Sitecore Content Hub DAM Create Sandbox.
"""

from __future__ import annotations

import datetime
import logging
import mimetypes
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
from dotenv import load_dotenv

# Load environment from Video Gen backend, Video Gen root, or sibling Image API .env
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_VIDEO_GEN_DIR = _BACKEND_DIR.parent
_WORKSPACE_DIR = _VIDEO_GEN_DIR.parent

for _env_candidate in (
    _BACKEND_DIR / ".env",
    _VIDEO_GEN_DIR / ".env",
    _VIDEO_GEN_DIR / "gemini_brand_image_api" / ".env",
    _WORKSPACE_DIR / "gemini_brand_image_api" / ".env",
):
    if _env_candidate.exists():
        load_dotenv(dotenv_path=_env_candidate, override=False)

logger = logging.getLogger(__name__)

VALID_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
VALID_VIDEO_EXTS = (".mp4", ".mov", ".webm", ".m4v", ".avi", ".mkv")


def _guess_mime_type(filename: str) -> str:
    lower = filename.lower()
    explicit = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".m4v": "video/x-m4v",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".pdf": "application/pdf",
    }
    for ext, mime in explicit.items():
        if lower.endswith(ext):
            return mime
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


class SitecoreDAMClient:
    """
    Universal Sitecore Content Hub DAM Client.
    Connects to Sitecore Content Hub DAM using environment configuration.
    """

    def __init__(
        self,
        ch_url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
    ):
        raw_ch_url = (ch_url or os.getenv("SITECORE_CH_URL", "")).strip().rstrip("/")
        raw_ch_url = re.sub(r"/(en-us|Assets|create).*$", "", raw_ch_url, flags=re.IGNORECASE).rstrip("/")
        self.ch_url = raw_ch_url
        self.username = username or os.getenv("SITECORE_USERNAME", "")
        self.password = password or os.getenv("SITECORE_PASSWORD", "")
        self.client_id = client_id or os.getenv("SITECORE_CLIENT_ID", "")
        self.client_secret = client_secret or os.getenv("SITECORE_CLIENT_SECRET", "")

        self._token: Optional[str] = None
        self._token_expiry: float = 0
        self._identifier_cache: Dict[str, Optional[int]] = {}

    @property
    def browse_url(self) -> str:
        return f"{self.ch_url}/en-us/Assets" if self.ch_url else ""

    @property
    def create_tab_url(self) -> str:
        return f"{self.ch_url}/en-us/create?p840=1" if self.ch_url else ""

    @property
    def is_configured(self) -> bool:
        return bool(self.ch_url and self.username and self.password and self.client_id and self.client_secret)

    def get_token(self, force_refresh: bool = False) -> str:
        if not self.is_configured:
            raise RuntimeError("Sitecore Content Hub credentials are not configured in environment.")

        if not force_refresh and self._token and time.time() < (self._token_expiry - 60):
            return self._token

        token_url = f"{self.ch_url}/oauth/token"
        data = {
            "grant_type": "password",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "username": self.username,
            "password": self.password,
        }
        headers = {"Content-Type": "application/x-www-form-urlencoded"}

        try:
            resp = requests.post(token_url, data=data, headers=headers, timeout=15)
            resp.raise_for_status()
            res_json = resp.json()
            self._token = res_json.get("access_token")
            expires_in = res_json.get("expires_in", 3600)
            self._token_expiry = time.time() + float(expires_in)
            logger.info("Successfully authenticated with Sitecore Content Hub OAuth.")
            return self._token
        except Exception as e:
            logger.error("Failed to authenticate with Sitecore Content Hub: %s", e)
            raise RuntimeError(f"Sitecore Content Hub Authentication Failed: {e}")

    def _auth_headers(self) -> Dict[str, str]:
        token = self.get_token()
        return {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
        }

    def _get_entity_id_by_identifier(self, identifier: str) -> Optional[int]:
        if identifier in self._identifier_cache:
            return self._identifier_cache[identifier]

        try:
            headers = self._auth_headers()
            url = f"{self.ch_url}/api/entities/identifier/{identifier}"
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 200:
                ent_id = resp.json().get("id")
                self._identifier_cache[identifier] = ent_id
                return ent_id
            self._identifier_cache[identifier] = None
            return None
        except Exception as e:
            logger.warning("Error resolving entity identifier '%s': %s", identifier, e)
            return None

    def _fetch_all_asset_entities(self, query: str = "Definition.Name=='M.Asset'") -> List[Dict[str, Any]]:
        headers = self._auth_headers()
        encoded_query = urllib.parse.quote(query, safe="='()")
        next_url = f"{self.ch_url}/api/entities/query?query={encoded_query}&take=100"
        all_items: List[Dict[str, Any]] = []
        page = 0
        max_pages = 25

        while next_url and page < max_pages:
            page += 1
            try:
                r = requests.get(next_url, headers=headers, timeout=15)
                if r.status_code != 200:
                    break
                data = r.json()
                items = data.get("items", [])
                all_items.extend(items)
                next_obj = data.get("next")
                next_url = next_obj.get("href") if next_obj else None
            except Exception as e:
                logger.warning("Error fetching asset page %d: %s", page, e)
                break

        return all_items

    @staticmethod
    def _classify_media_type(fname: str, content_type: str) -> Optional[str]:
        fname_l = (fname or "").lower()
        ct_l = (content_type or "").lower()
        if any(fname_l.endswith(ext) for ext in VALID_VIDEO_EXTS) or ct_l.startswith("video/"):
            return "video"
        if any(fname_l.endswith(ext) for ext in VALID_IMAGE_EXTS):
            return "image"
        return None

    def list_brand_guidelines(self) -> List[Dict[str, Any]]:
        """Fetches all BrandGuideline entities dynamically from Sitecore Content Hub DAM."""
        headers = self._auth_headers()
        url = f"{self.ch_url}/api/entities/query?query=Definition.Name=='BrandGuideline'&take=50"
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return []
        return resp.json().get("items", [])

    def get_brand_guideline_for_brand(self, brand_name: str) -> Optional[Dict[str, Any]]:
        """Finds the matching active BrandGuideline entity in Sitecore DAM by BrandName."""
        target = (brand_name or "").strip().lower()
        if not target:
            return None
        items = self.list_brand_guidelines()
        for item in items:
            props = item.get("properties") or {}
            bname = str(props.get("BrandName") or "").strip().lower()
            is_active = props.get("IsActive")
            if bname == target and (is_active is None or bool(is_active)):
                return item
        return None

    def list_brands(self) -> List[Dict[str, Any]]:
        """Lists all M.Brand entities dynamically from Sitecore Content Hub DAM."""
        headers = self._auth_headers()
        url = f"{self.ch_url}/api/entities/query?query=Definition.Name=='M.Brand'&take=50"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        items = resp.json().get("items", [])

        guideline_names = set()
        try:
            for g in self.list_brand_guidelines():
                gp = g.get("properties") or {}
                if gp.get("IsActive") is False:
                    continue
                gname = str(gp.get("BrandName") or "").strip().lower()
                if gname:
                    guideline_names.add(gname)
        except Exception:
            pass

        brands: List[Dict[str, Any]] = []
        for item in items:
            props = item.get("properties") or {}
            bid = item.get("id")
            bname = (
                props.get("BrandName")
                or (props.get("BrandLabel") or {}).get("en-US")
                or f"Brand #{bid}"
            )
            label = (props.get("BrandLabel") or {}).get("en-US") or bname
            desc = (props.get("BrandDescription") or {}).get("en-US") or ""
            synonyms = (props.get("BrandSynonyms") or {}).get("en-US") or ""
            brands.append(
                {
                    "id": bid,
                    "identifier": item.get("identifier"),
                    "name": bname,
                    "label": label,
                    "description": desc,
                    "synonyms": synonyms,
                    "has_guidelines": str(bname).strip().lower() in guideline_names,
                }
            )
        brands.sort(key=lambda b: str(b["name"]).lower())
        return brands

    def get_brand_entity(self, brand_id: int) -> Dict[str, Any]:
        """Fetches a single M.Brand entity by ID."""
        headers = self._auth_headers()
        resp = requests.get(f"{self.ch_url}/api/entities/{brand_id}", headers=headers, timeout=15)
        if resp.status_code != 200:
            raise ValueError(f"Brand #{brand_id} not found in Sitecore DAM.")
        item = resp.json()
        props = item.get("properties") or {}
        bname = (
            props.get("BrandName")
            or (props.get("BrandLabel") or {}).get("en-US")
            or f"Brand #{brand_id}"
        )
        return {
            "id": brand_id,
            "identifier": item.get("identifier"),
            "name": bname,
            "label": (props.get("BrandLabel") or {}).get("en-US") or bname,
            "description": (props.get("BrandDescription") or {}).get("en-US") or "",
            "synonyms": (props.get("BrandSynonyms") or {}).get("en-US") or "",
        }

    def get_brand_linked_assets(self, brand_id: int, take: int = 80) -> List[Dict[str, Any]]:
        """Fetches all assets (images, videos, logos, PDFs) linked to a brand via PCMBrandToAsset."""
        query = f"Parent('PCMBrandToAsset').id=={int(brand_id)}"
        headers = self._auth_headers()
        encoded_query = urllib.parse.quote(query, safe="='()")
        url = f"{self.ch_url}/api/entities/query?query={encoded_query}&take={min(100, max(1, take))}"
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            return []

        items = resp.json().get("items", [])
        results: List[Dict[str, Any]] = []
        for item in items:
            props = item.get("properties") or {}
            rels = item.get("relations") or {}
            user_del_rel = rels.get("UserToDeletedAsset") or {}
            if props.get("DeletedOn") or user_del_rel.get("parent"):
                continue

            aid = item.get("id")
            fname = props.get("FileName") or ""
            title = props.get("Title") or fname or f"Asset_{aid}"
            fprops = (props.get("FileProperties") or {}).get("properties") or {}
            content_type = fprops.get("content_type") or _guess_mime_type(fname)
            ext = fprops.get("extension") or (fname.rsplit(".", 1)[-1].lower() if "." in fname else "")
            media_kind = self._classify_media_type(fname, content_type)
            if not media_kind:
                if ext == "svg" or "svg" in content_type.lower():
                    media_kind = "logo"
                elif ext in ("pdf", "txt", "json", "docx"):
                    media_kind = "document"
                else:
                    media_kind = "other"

            rend_dict = item.get("renditions") or {}
            thumb_url = None
            for pref in ("preview", "bigthumbnail", "thumbnail", "downloadPreview", "downloadOriginal"):
                plist = rend_dict.get(pref)
                if plist and isinstance(plist, list) and len(plist) > 0:
                    cand = (plist[0] or {}).get("href")
                    if cand and "no-image" not in cand:
                        thumb_url = cand
                        break
            if not thumb_url and media_kind in ("image", "video"):
                thumb_url = self._get_asset_delivery_url(aid, preferred=["preview", "bigthumbnail", "thumbnail"])

            results.append(
                {
                    "id": aid,
                    "title": title,
                    "filename": fname,
                    "media_type": media_kind,
                    "extension": ext,
                    "mime_type": content_type,
                    "thumbnail_url": thumb_url,
                }
            )
        results.sort(key=lambda x: x["id"], reverse=True)
        return results

    def list_assets(
        self,
        media_type: str = "all",
        take: Optional[int] = None,
        filter_query: Optional[str] = None,
        brand_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Lists available image and/or video assets in Sitecore Content Hub DAM in real time.
        Excludes soft-deleted or rejected assets and sorts newest assets first.
        """
        query = (
            f"Parent('PCMBrandToAsset').id=={int(brand_id)}"
            if brand_id
            else "Definition.Name=='M.Asset'"
        )
        items = self._fetch_all_asset_entities(query)
        assets: List[Dict[str, Any]] = []
        target_type = (media_type or "all").lower()

        for item in items:
            props = item.get("properties") or {}
            rels = item.get("relations") or {}

            user_del_rel = rels.get("UserToDeletedAsset") or {}
            if props.get("DeletedOn") or user_del_rel.get("parent"):
                continue

            lc_rel = rels.get("FinalLifeCycleStatusToAsset") or {}
            lc_parent = lc_rel.get("parent") or {}
            lc_href = lc_parent.get("href") or ""
            if lc_href.endswith("/545"):  # M.Final.LifeCycle.Status.Rejected
                continue

            fname_raw = props.get("FileName") or ""
            fname = fname_raw.lower()
            title = props.get("Title") or fname_raw
            file_props_obj = props.get("FileProperties") or {}
            file_props = file_props_obj.get("properties") or {}
            content_type = file_props.get("content_type") or _guess_mime_type(fname_raw)

            item_media_type = self._classify_media_type(fname, content_type)
            if not item_media_type:
                continue
            if target_type in ("image", "video") and item_media_type != target_type:
                continue

            if filter_query:
                fq = filter_query.lower()
                if fq not in fname and fq not in str(title).lower() and fq not in str(item.get("id")):
                    continue

            aid = item.get("id")
            w = file_props.get("width")
            h = file_props.get("height")
            dim_str = f"{w}x{h}" if (w and h) else ""

            duration_ms = file_props.get("durationms")
            duration_sec: Optional[float] = None
            if duration_ms is not None:
                try:
                    ms_val = float(duration_ms)
                    if ms_val > 0:
                        duration_sec = round(ms_val / 1000.0, 2)
                except (TypeError, ValueError):
                    pass

            filesize_bytes = 0
            raw_bytes = file_props.get("filesizebytes") or file_props.get("filesize")
            if raw_bytes is not None:
                try:
                    filesize_bytes = int(float(raw_bytes))
                except (TypeError, ValueError):
                    filesize_bytes = 0

            # Never use downloadOriginal as an <img> thumbnail for video files
            thumb_prefs = (
                ["preview", "bigthumbnail", "thumbnail", "downloadPreview"]
                if item_media_type == "video"
                else ["preview", "bigthumbnail", "thumbnail", "downloadPreview", "downloadOriginal"]
            )

            thumb_url = None
            rend_dict = item.get("renditions") or {}
            for pref in thumb_prefs:
                pref_list = rend_dict.get(pref)
                if pref_list and isinstance(pref_list, list) and len(pref_list) > 0:
                    candidate_url = (pref_list[0] or {}).get("href")
                    if candidate_url and "no-image" not in candidate_url:
                        thumb_url = candidate_url
                        break

            if not thumb_url:
                thumb_url = self._get_asset_delivery_url(aid, preferred=thumb_prefs)

            assets.append(
                {
                    "id": aid,
                    "title": title,
                    "filename": fname_raw,
                    "media_type": item_media_type,
                    "thumbnail_url": thumb_url,
                    "dimensions": dim_str,
                    "duration_seconds": duration_sec,
                    "mime_type": content_type,
                    "extension": file_props.get("extension") or (fname_raw.rsplit(".", 1)[-1].lower() if "." in fname_raw else ""),
                    "filesize": filesize_bytes,
                }
            )

        assets.sort(key=lambda x: x["id"], reverse=True)
        if take and len(assets) > take:
            assets = assets[:take]
        return assets

    def get_asset_by_id(self, asset_id: int) -> Dict[str, Any]:
        """Directly retrieves an image or video asset's metadata and delivery URL by ID."""
        headers = self._auth_headers()
        ent_url = f"{self.ch_url}/api/entities/{asset_id}"
        resp = requests.get(ent_url, headers=headers, timeout=15)
        if resp.status_code != 200:
            raise ValueError(f"Asset ID {asset_id} not found in DAM.")

        data = resp.json()
        props = data.get("properties") or {}
        rels = data.get("relations") or {}

        fname = props.get("FileName") or ""
        title = props.get("Title") or fname or f"Asset_{asset_id}"
        fprops = (props.get("FileProperties") or {}).get("properties") or {}
        content_type = fprops.get("content_type") or _guess_mime_type(fname)
        media_type = self._classify_media_type(fname, content_type) or "image"

        preferred = (
            ["downloadOriginal", "video_mp4", "downloadAlternative", "preview"]
            if media_type == "video"
            else ["downloadOriginal", "vision_ready", "preview", "downloadPreview"]
        )
        delivery_url = self._get_asset_delivery_url(asset_id, preferred=preferred)
        thumb_url = self._get_asset_delivery_url(
            asset_id,
            preferred=["preview", "bigthumbnail", "thumbnail", "downloadPreview"],
        )

        brand_id = None
        brand_name = None
        for b_rel_key in ("PCMBrandToAsset", "BrandToAsset"):
            b_rel = rels.get(b_rel_key, {})
            for b_item in b_rel.get("parents", []) + b_rel.get("children", []):
                href = b_item.get("href", "")
                if "/api/entities/" in href:
                    try:
                        brand_id = int(href.rstrip("/").split("/")[-1])
                        b_resp = requests.get(f"{self.ch_url}/api/entities/{brand_id}", headers=headers, timeout=10)
                        if b_resp.status_code == 200:
                            b_props = b_resp.json().get("properties", {})
                            brand_name = b_props.get("BrandName") or (b_props.get("BrandLabel") or {}).get("en-US")
                        break
                    except Exception:
                        pass
            if brand_id:
                break

        w = fprops.get("width")
        h = fprops.get("height")
        duration_sec = None
        if fprops.get("durationms"):
            try:
                duration_sec = round(float(fprops["durationms"]) / 1000.0, 2)
            except (TypeError, ValueError):
                pass

        return {
            "id": asset_id,
            "title": title,
            "filename": fname,
            "media_type": media_type,
            "delivery_url": delivery_url,
            "thumbnail_url": thumb_url,
            "mime_type": content_type,
            "extension": fprops.get("extension") or (fname.rsplit(".", 1)[-1].lower() if "." in fname else ""),
            "dimensions": f"{w}x{h}" if (w and h) else "",
            "duration_seconds": duration_sec,
            "brand_id": brand_id,
            "brand_name": brand_name,
        }

    def _get_asset_delivery_url(self, asset_id: int, preferred: Optional[List[str]] = None) -> Optional[str]:
        preferred = preferred or ["preview", "downloadPreview", "downloadOriginal", "bigthumbnail"]
        headers = self._auth_headers()
        url = f"{self.ch_url}/api/entities/{asset_id}/renditions"

        try:
            r = requests.get(url, headers=headers, timeout=12)
            if r.status_code != 200:
                return None
            renditions = r.json().get("renditions", [])
            rend_map: Dict[str, str] = {}
            for ritem in renditions:
                rname = (ritem.get("rendition_link") or {}).get("name")
                files = (ritem.get("file_location") or {}).get("files") or []
                if rname and files and isinstance(files[0], dict) and "delivery_link" in files[0]:
                    rend_map[rname] = (files[0].get("delivery_link") or {}).get("href")

            for pref in preferred:
                if pref in rend_map and rend_map[pref]:
                    return rend_map[pref]
            for href in rend_map.values():
                if href:
                    return href
        except Exception as e:
            logger.warning("Error getting delivery URL for asset %s: %s", asset_id, e)
        return None

    def download_asset_to_file(self, delivery_url: str, dest_path: Path) -> Path:
        """Streams an asset (image or video) from Sitecore Content Hub directly to disk."""
        headers = self._auth_headers()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(delivery_url, headers=headers, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as out_fh:
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        out_fh.write(chunk)
        return dest_path

    @staticmethod
    def generate_suggested_filename(
        source_name: Optional[str] = None,
        prompt: Optional[str] = None,
        brand_name: Optional[str] = None,
        ext: str = "mp4",
        tool_label: Optional[str] = None,
    ) -> str:
        src = (source_name or "").strip()
        src = re.sub(r"(\.(mp4|mov|webm|m4v|png|jpg|jpeg|webp)|_BRS_[a-f0-9]+|_[a-f0-9]{6,})", "", src, flags=re.IGNORECASE)
        src_clean = re.sub(r"[^a-zA-Z0-9]+", "_", src).strip("_")

        brand_clean = re.sub(r"[^a-zA-Z0-9]+", "", brand_name).strip() if brand_name else ""
        if brand_clean and src_clean and not src_clean.lower().startswith(brand_clean.lower()):
            prod_part = f"{brand_clean}_{src_clean}"
        else:
            prod_part = src_clean or brand_clean or ""

        words = re.findall(r"[a-zA-Z]{3,}", prompt or "")
        skip = {
            "create", "generate", "realistic", "video", "animate", "this", "that",
            "with", "from", "into", "smooth", "cinematic", "motion", "shot", "scene",
        }
        context_words = [
            w.capitalize()
            for w in words
            if w.lower() not in skip and w.lower() not in prod_part.lower()
        ]
        context_part = "_".join(context_words[:3]) if context_words else (tool_label or "Studio_Video")

        clean_ext = ext.lstrip(".").lower() or "mp4"
        if prod_part:
            return f"{prod_part}_{context_part}.{clean_ext}"
        return f"{context_part}_AI_Video.{clean_ext}"

    def save_approved_campaign_asset(
        self,
        file_bytes_or_path: Union[bytes, Path, str],
        filename: str,
        title: Optional[str] = None,
        source_asset_id: Optional[int] = None,
        source_asset_name: Optional[str] = None,
        prompt: Optional[str] = None,
        model_identifier: str = "ai-video-studio",
        brand_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Complete Sitecore Content Hub Asset Creation & Relationship Linking Workflow for Video/Media.
        """
        token = self.get_token()
        title = title or filename
        generation_time = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

        if isinstance(file_bytes_or_path, (Path, str)):
            file_bytes = Path(file_bytes_or_path).read_bytes()
        else:
            file_bytes = file_bytes_or_path

        # Step 1: Initiate upload session
        req_body = {
            "file_name": filename,
            "file_size": len(file_bytes),
            "action": {"name": "NewAsset"},
            "upload_configuration": {"name": "AssetUploadConfiguration"},
        }
        step1_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        step1_resp = requests.post(
            f"{self.ch_url}/api/v2.0/upload",
            json=req_body,
            headers=step1_headers,
            timeout=30,
        )
        if step1_resp.status_code not in (200, 201):
            raise RuntimeError(f"Sitecore Upload Step 1 Failed ({step1_resp.status_code}): {step1_resp.text}")

        raw_upload_url = step1_resp.headers.get("Location")
        step1_data = step1_resp.json()
        upload_id = step1_data.get("upload_identifier")
        file_id = step1_data.get("file_identifier")

        if not raw_upload_url:
            raise RuntimeError("Sitecore Upload Step 1 did not return a Location header.")

        # Step 2: Binary multipart upload
        boundary = "----WebKitFormBoundaryDAMVideoStudio" + str(int(time.time()))
        mime_content_type = _guess_mime_type(filename)
        header_part = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime_content_type}\r\n\r\n"
        ).encode("utf-8")
        footer_part = f"\r\n--{boundary}--\r\n".encode("utf-8")
        multipart_body = header_part + file_bytes + footer_part

        req = urllib.request.Request(
            raw_upload_url,
            data=multipart_body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "Mozilla/5.0 SitecoreDAMClient",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if resp.status not in (200, 201):
                    raise RuntimeError(f"Sitecore Upload Step 2 binary transfer returned status {resp.status}")
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Sitecore Upload Step 2 HTTP Error {e.code}: {err_msg}")

        # Step 3: Finalize upload session
        finalize_body = {
            "upload_identifier": upload_id,
            "file_identifier": file_id,
        }
        r_finalize = requests.post(
            f"{self.ch_url}/api/v2.0/upload/finalize",
            json=finalize_body,
            headers=step1_headers,
            timeout=60,
        )
        if r_finalize.status_code not in (200, 201):
            raise RuntimeError(f"Sitecore Finalize Step 3 Failed ({r_finalize.status_code}): {r_finalize.text}")

        fin_data = r_finalize.json()
        asset_id = fin_data.get("asset_id")
        if not asset_id:
            raise RuntimeError("Sitecore upload finalize did not return an asset_id.")

        logger.info("Video asset created in Sitecore DAM: ID %s. Applying metadata and relations...", asset_id)

        # Step 4: Enrich metadata & establish relationships
        provenance_html = (
            "<p><strong>GenAI Video Studio Campaign Asset</strong></p>"
            "<ul>"
            f"<li><strong>Engine / Tool:</strong> <code>{model_identifier}</code></li>"
            f"<li><strong>Generated On:</strong> {generation_time}</li>"
            f"<li><strong>Creative Prompt / Context:</strong> {prompt or 'AI Video Studio Export'}</li>"
            f"<li><strong>Source DAM Asset ID:</strong> #{source_asset_id or 'N/A'} ({source_asset_name or 'N/A'})</li>"
            "<li><strong>Workflow Status:</strong> Created / Under Review in Create Tab</li>"
            "</ul>"
        )
        alt_text = f"AI Video Studio asset for {source_asset_name or 'campaign'}: {prompt or title}"

        repo_id = self._get_entity_id_by_identifier("M.Content.Repository.Standard") or 734
        relations_payload: Dict[str, Any] = {
            "ContentRepositoryToAsset": {
                "parents": [{"href": f"{self.ch_url}/api/entities/{repo_id}"}]
            }
        }

        is_video = mime_content_type.startswith("video/")
        asset_type_ident = "M.AssetType.Video" if is_video else "M.AssetType.Image"
        type_id = self._get_entity_id_by_identifier(asset_type_ident)
        if type_id:
            relations_payload["AssetTypeToAsset"] = {
                "parent": {"href": f"{self.ch_url}/api/entities/{type_id}"}
            }

        if source_asset_id and source_asset_id > 0:
            relations_payload["RelatedAsset"] = {
                "parents": [{"href": f"{self.ch_url}/api/entities/{source_asset_id}"}]
            }

        if brand_id and brand_id > 0:
            relations_payload["PCMBrandToAsset"] = {
                "parents": [{"href": f"{self.ch_url}/api/entities/{brand_id}"}]
            }

        update_payload: Dict[str, Any] = {
            "entitydefinition": {
                "href": f"{self.ch_url}/api/entitydefinitions/M.Asset"
            },
            "properties": {
                "Title": title,
                "FileName": filename,
                "Description": {"en-US": provenance_html},
                "SC.Asset.AltText": {"en-US": alt_text},
                "SocialPostCaption": prompt or title,
            },
            "relations": relations_payload,
        }

        put_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        r_put = requests.put(
            f"{self.ch_url}/api/entities/{asset_id}",
            json=update_payload,
            headers=put_headers,
            timeout=20,
        )
        if r_put.status_code not in (200, 204):
            raise RuntimeError(
                f"Sitecore DAM metadata enrichment failed for asset #{asset_id} with status {r_put.status_code}: {r_put.text}"
            )

        # Step 5: Verify created asset entity
        verify_resp = requests.get(f"{self.ch_url}/api/entities/{asset_id}", headers=self._auth_headers(), timeout=15)
        if verify_resp.status_code != 200:
            raise RuntimeError(f"Verification of created asset #{asset_id} failed: entity could not be retrieved.")

        # Step 6: Create Public Link in Create Sandbox
        public_url = None
        public_link_id = None
        try:
            clean_base = re.sub(r"[^a-zA-Z0-9]", "", filename.split(".")[0]).lower()[:20] or "video"
            unique_slug = f"{clean_base}_{int(time.time())}"
            pl_res = self.create_public_link(
                asset_id=asset_id,
                relative_url=unique_slug,
                resource="downloadOriginal",
            )
            if pl_res.get("success"):
                public_url = pl_res.get("public_url")
                public_link_id = pl_res.get("public_link_id")
        except Exception as e_pl:
            logger.warning("Non-fatal: could not attach public link to asset #%s: %s", asset_id, e_pl)

        return {
            "success": True,
            "asset_id": asset_id,
            "filename": filename,
            "title": title,
            "source_asset_id": source_asset_id,
            "source_asset_name": source_asset_name,
            "model_identifier": model_identifier,
            "generated_at": generation_time,
            "public_url": public_url,
            "public_link_id": public_link_id,
            "create_tab_url": f"{self.ch_url}/en-us/create?p840=1",
            "asset_url": f"{self.ch_url}/en-us/asset/{asset_id}",
            "browse_url": f"{self.ch_url}/en-us/Assets",
        }

    def create_public_link(
        self,
        asset_id: int,
        relative_url: Optional[str] = None,
        resource: str = "downloadOriginal",
    ) -> Dict[str, Any]:
        token = self.get_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if not relative_url:
            relative_url = uuid.uuid4().hex[:16]
        else:
            relative_url = re.sub(r"[^a-zA-Z0-9_\-]", "", relative_url).lower()

        payload = {
            "properties": {
                "RelativeUrl": relative_url,
                "Resource": resource,
            },
            "entitydefinition": {
                "href": f"{self.ch_url}/api/entitydefinitions/M.PublicLink"
            },
            "relations": {
                "AssetToPublicLink": {
                    "parents": [{"href": f"{self.ch_url}/api/entities/{asset_id}"}]
                }
            },
        }

        try:
            url = f"{self.ch_url}/api/entitydefinitions/M.PublicLink/entities"
            resp = requests.post(url, json=payload, headers=headers, timeout=15)
            if resp.status_code not in (200, 201):
                return {
                    "success": False,
                    "error": f"HTTP {resp.status_code}: {resp.text}",
                    "public_url": None,
                    "public_link_id": None,
                }

            data = resp.json()
            pl_id = data.get("id")
            public_url = None
            try:
                pl_ent = requests.get(f"{self.ch_url}/api/entities/{pl_id}", headers=self._auth_headers(), timeout=10)
                if pl_ent.status_code == 200:
                    public_url = pl_ent.json().get("public_link")
            except Exception:
                pass

            if not public_url:
                public_url = f"{self.ch_url}/api/public/content/{relative_url}"

            return {
                "success": True,
                "public_link_id": pl_id,
                "relative_url": relative_url,
                "public_url": public_url,
                "resource": resource,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "public_url": None,
                "public_link_id": None,
            }
