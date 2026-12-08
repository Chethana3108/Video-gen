"""
Sitecore Stream Brand Kit & AI Brand Review Client.
Connects to Sitecore Cloud OAuth + Sitecore Stream Brand Management,
Document Management, and AI Skills (Brand Review) APIs.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_VIDEO_GEN_DIR = _BACKEND_DIR.parent
for _env_cand in (_BACKEND_DIR / ".env", _VIDEO_GEN_DIR / ".env"):
    if _env_cand.exists():
        load_dotenv(dotenv_path=_env_cand, override=False)

logger = logging.getLogger(__name__)


class SitecoreStreamClient:
    """Client for Sitecore Stream Brand Kits, Knowledge Documents/Chunks, and Brand Review."""

    AUTH_URL = "https://auth.sitecorecloud.io/oauth/token"
    AUDIENCE = "https://api.sitecorecloud.io"

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        org_id: Optional[str] = None,
        region: Optional[str] = None,
    ) -> None:
        self.client_id = (client_id or os.getenv("SITECORE_STREAM_CLIENT_ID", "")).strip()
        self.client_secret = (client_secret or os.getenv("SITECORE_STREAM_CLIENT_SECRET", "")).strip()
        self.org_id = (org_id or os.getenv("SITECORE_STREAM_ORG_ID", "")).strip()
        self.region = (region or os.getenv("SITECORE_STREAM_REGION", "sg")).strip().lower() or "sg"

        self.brands_base = f"https://ai-brands-api-{self.region}.sitecorecloud.io"
        self.docs_base = f"https://ai-documents-api-{self.region}.sitecorecloud.io"
        self.skills_base = f"https://ai-skills-api-{self.region}.sitecorecloud.io"

        self._token: Optional[str] = None
        self._token_expiry: float = 0.0
        self._kit_cache: Dict[str, Dict[str, Any]] = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.org_id)

    def get_token(self, force_refresh: bool = False) -> str:
        if not self.is_configured:
            raise RuntimeError(
                "Sitecore Stream credentials (SITECORE_STREAM_CLIENT_ID / CLIENT_SECRET / ORG_ID) are not configured."
            )
        if not force_refresh and self._token and time.time() < (self._token_expiry - 60):
            return self._token

        resp = requests.post(
            self.AUTH_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "grant_type": "client_credentials",
                "audience": self.AUDIENCE,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Sitecore Stream OAuth failed ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        self._token = data["access_token"]
        self._token_expiry = time.time() + float(data.get("expires_in", 3600))
        return self._token

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.get_token()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def list_brand_kits(self) -> List[Dict[str, Any]]:
        """Lists all Brand Kits from Sitecore Stream for the configured organization."""
        url = f"{self.brands_base}/api/brands/v1/organizations/{self.org_id}/brandkits"
        resp = requests.get(url, headers=self._headers(), timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("data", []) if isinstance(payload, dict) else payload
        kits: List[Dict[str, Any]] = []
        for k in items:
            if k.get("deletedAt"):
                continue
            kits.append(
                {
                    "id": k.get("id"),
                    "name": k.get("name") or k.get("brandName") or "Unnamed Brand Kit",
                    "brand_name": k.get("brandName") or k.get("name"),
                    "company_url": k.get("companyName"),
                    "industry": k.get("industry"),
                    "description": k.get("description"),
                    "logo_url": k.get("logo"),
                    "status": k.get("status"),
                    "updated_on": k.get("updatedOn"),
                    "has_documents": bool(k.get("references")),
                }
            )
        kits.sort(key=lambda item: str(item["name"]).lower())
        return kits

    @staticmethod
    def _extract_field_text(field_obj: Dict[str, Any]) -> Optional[str]:
        """Normalizes Stream v3 field payload into clean readable text or None if empty."""
        val = field_obj.get("value")
        if val is None and "values" in field_obj:
            val = field_obj.get("values")

        if isinstance(val, str):
            s = val.strip()
            return s or None

        if isinstance(val, list):
            parts: List[str] = []
            for item in val:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, dict):
                    txt = (
                        item.get("name")
                        or item.get("value")
                        or item.get("text")
                        or item.get("description")
                    )
                    if txt and str(txt).strip():
                        extra = item.get("restrictions") or item.get("tone") or item.get("details")
                        if extra and str(extra).strip():
                            parts.append(f"{str(txt).strip()} ({str(extra).strip()})")
                        else:
                            parts.append(str(txt).strip())
            joined = "\n".join(parts).strip()
            return joined or None

        if isinstance(val, dict):
            # Stream returns metadata wrapper dict with `value: ''` or `value: []` for unpopulated fields
            inner = val.get("value")
            if isinstance(inner, str):
                return inner.strip() or None
            if isinstance(inner, list) and inner:
                return SitecoreStreamClient._extract_field_text({"value": inner})
            return None

        return None

    def _fetch_documents_and_chunks(
        self,
        doc_ids: List[str],
        brand_name: str,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        headers = self._headers()
        docs: List[Dict[str, Any]] = []
        chunks: List[Dict[str, Any]] = []

        try:
            dr = requests.get(
                f"{self.docs_base}/api/documents/v2/organizations/{self.org_id}/documents",
                headers=headers,
                timeout=15,
            )
            if dr.status_code == 200:
                all_docs = dr.json().get("data", [])
                b_tokens = [t for t in (brand_name or "").lower().split() if len(t) > 2]
                for d in all_docs:
                    did = d.get("id")
                    title = str(d.get("title") or "")
                    if did in doc_ids or (b_tokens and any(t in title.lower() for t in b_tokens)):
                        docs.append(
                            {
                                "id": did,
                                "title": title,
                                "file_type": d.get("fileType"),
                                "size_bytes": d.get("size"),
                                "pages": d.get("numberOfPages"),
                                "status": d.get("status"),
                                "summary": d.get("summary"),
                                "url": d.get("url"),
                            }
                        )
        except Exception as exc:
            logger.warning("Failed fetching Stream documents: %s", exc)

        matched_doc_ids = {d["id"] for d in docs if d.get("id")} | set(doc_ids)
        if matched_doc_ids:
            try:
                cr = requests.get(
                    f"{self.docs_base}/api/documents/v2/organizations/{self.org_id}/chunks?pageSize=100",
                    headers=headers,
                    timeout=15,
                )
                if cr.status_code == 200:
                    for ch in cr.json().get("data", []):
                        if ch.get("documentId") in matched_doc_ids:
                            chunks.append(
                                {
                                    "id": ch.get("id"),
                                    "order": ch.get("order"),
                                    "document_id": ch.get("documentId"),
                                    "document_title": ch.get("parent_title"),
                                    "content": ch.get("content") or "",
                                    "summary": ch.get("summary") or "",
                                }
                            )
                    chunks.sort(key=lambda c: int(c.get("order") or 0))
            except Exception as exc:
                logger.warning("Failed fetching Stream document chunks: %s", exc)

        return docs, chunks

    def get_brand_kit_details(
        self,
        brandkit_id: str,
        *,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        """Fetches full Stream Brand Kit details, populated Sections/Fields, and Knowledge PDFs/Chunks."""
        now = time.time()
        cached = self._kit_cache.get(brandkit_id)
        if not force_refresh and cached and (now - cached["ts"]) < 180.0:
            return dict(cached["data"])

        headers = self._headers()
        bk_url = f"{self.brands_base}/api/brands/v1/organizations/{self.org_id}/brandkits/{brandkit_id}"
        bk_resp = requests.get(bk_url, headers=headers, timeout=15)
        if bk_resp.status_code != 200:
            raise ValueError(f"Sitecore Stream Brand Kit '{brandkit_id}' not found ({bk_resp.status_code})")
        bk = bk_resp.json()

        sec_resp = requests.get(f"{bk_url}/sections?limit=50", headers=headers, timeout=15)
        raw_sections = sec_resp.json() if sec_resp.status_code == 200 else []
        if isinstance(raw_sections, dict):
            raw_sections = raw_sections.get("data", [])

        sections: List[Dict[str, Any]] = []
        for sec in sorted(raw_sections, key=lambda s: int(s.get("order") or 99)):
            sid = sec.get("id")
            fields_list: List[Dict[str, Any]] = []
            try:
                f_resp_v3 = requests.get(
                    f"{self.brands_base}/api/brands/v3/organizations/{self.org_id}/brandkits/{brandkit_id}/sections/{sid}/fields",
                    headers=headers,
                    timeout=15,
                )
                if f_resp_v3.status_code == 200:
                    raw_fields = f_resp_v3.json()
                else:
                    f_resp = requests.get(
                        f"{bk_url}/sections/{sid}/fields",
                        headers=headers,
                        timeout=15,
                    )
                    raw_fields = f_resp.json() if f_resp.status_code == 200 else []
                if isinstance(raw_fields, dict):
                    raw_fields = raw_fields.get("data", [])
                for f in raw_fields:
                    txt = self._extract_field_text(f)
                    if txt:
                        fields_list.append(
                            {
                                "id": f.get("id"),
                                "name": f.get("name"),
                                "value": txt,
                            }
                        )
            except Exception as exc:
                logger.warning("Failed fetching fields for section %s: %s", sid, exc)

            sections.append(
                {
                    "id": sid,
                    "name": sec.get("name"),
                    "order": sec.get("order"),
                    "fields": fields_list,
                }
            )

        doc_ids = [
            ref.get("id")
            for ref in (bk.get("references") or [])
            if ref.get("type") == "document" and ref.get("id")
        ]
        bname = bk.get("brandName") or bk.get("name") or ""
        docs, chunks = self._fetch_documents_and_chunks(doc_ids, bname)

        details = {
            "brandkit_id": bk.get("id"),
            "organization_id": bk.get("organizationId") or self.org_id,
            "name": bk.get("name") or bname,
            "brand_name": bname,
            "company_url": bk.get("companyName"),
            "industry": bk.get("industry"),
            "description": bk.get("description"),
            "logo_url": bk.get("logo"),
            "status": bk.get("status"),
            "updated_on": bk.get("updatedOn"),
            "sections": sections,
            "documents": docs,
            "chunks": chunks,
            "chunk_count": len(chunks),
        }
        self._kit_cache[brandkit_id] = {"ts": now, "data": dict(details)}
        return details

    def generate_brand_review(
        self,
        *,
        brandkit_id: str,
        input_payload: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Calls Sitecore Stream's Brand Review AI skill (/api/skills/v1/brandreview/generate)
        against the specified Brand Kit using text and/or ExtractableFile images.
        """
        body: Dict[str, Any] = {
            "brandkitId": brandkit_id,
            "input": input_payload,
        }
        if sections:
            body["sections"] = sections

        resp = requests.post(
            f"{self.skills_base}/api/skills/v1/brandreview/generate",
            headers=self._headers(),
            json=body,
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"Sitecore Stream Brand Review failed ({resp.status_code}): {resp.text[:400]}"
            )
        data = resp.json()
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and isinstance(data.get("reviews"), list):
            return data["reviews"]
        return []
