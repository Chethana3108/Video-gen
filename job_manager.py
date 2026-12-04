from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict, Optional

_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}


def create_job(tool: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    now = time.time()
    job = {
        "job_id": job_id,
        "tool": tool,
        "status": "queued",
        "progress": 0,
        "message": "Queued...",
        "logs": [f"[{tool}] Job created"],
        "result": None,
        "error": None,
        "metadata": metadata or {},
        "created_at": now,
        "updated_at": now,
    }
    with _LOCK:
        _JOBS[job_id] = job
    return dict(job)


def update_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    message: Optional[str] = None,
    log: Optional[str] = None,
    result: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        if not job:
            return None
        if status is not None:
            job["status"] = status
        if progress is not None:
            job["progress"] = max(0, min(100, int(progress)))
        if message is not None:
            job["message"] = message
        if log:
            job["logs"].append(log)
            if len(job["logs"]) > 60:
                job["logs"] = job["logs"][-60:]
        if result is not None:
            job["result"] = result
        if error is not None:
            job["error"] = error
        job["updated_at"] = time.time()
        return dict(job)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def list_jobs(limit: int = 30) -> list[Dict[str, Any]]:
    with _LOCK:
        items = sorted(_JOBS.values(), key=lambda x: x["created_at"], reverse=True)
        return [dict(item) for item in items[:limit]]
