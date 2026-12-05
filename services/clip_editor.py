from __future__ import annotations

import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import PROCESSED_DIR
from core.scene_generator import generate_scene_frames
from core.video_utils import get_video_metadata
from job_manager import update_job


def _ffmpeg_trim(
    *,
    input_path: Path,
    output_path: Path,
    start_sec: float,
    duration_sec: float,
    fps: float,
    has_audio: bool,
) -> Path:
    """Frame-accurate re-encoding trim so cuts never produce corrupt B-frames or blank clips."""
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{max(0.1, duration_sec):.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{fps:.3f}",
        "-video_track_timescale",
        "90000",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(output_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"FFmpeg trim failed: {proc.stderr[-350:]}")
    return output_path


def _normalize_clip(
    *,
    input_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    target_has_audio: bool,
) -> Path:
    meta = get_video_metadata(input_path)
    src_has_audio = bool(meta.get("has_audio"))
    src_dur = max(0.2, float(meta.get("duration") or 1.0))

    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,"
        f"setsar=1,fps={fps:.3f},format=yuv420p"
    )

    if target_has_audio and not src_has_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-f",
            "lavfi",
            "-t",
            f"{src_dur:.3f}",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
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
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-shortest",
            str(output_path),
        ]
    elif target_has_audio and src_has_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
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
            "-video_track_timescale",
            "90000",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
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
            "-video_track_timescale",
            "90000",
            "-an",
            str(output_path),
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"Normalize clip failed: {proc.stderr[-350:]}")
    return output_path


def _ffmpeg_concat(
    *,
    clip_paths: List[Path],
    output_path: Path,
    width: int,
    height: int,
    fps: float,
) -> Path:
    """Normalize and concat clips with filter_complex so timestamps stay continuous with zero black gaps."""
    if not clip_paths:
        raise ValueError("No clips supplied to concat")
    if len(clip_paths) == 1:
        clip_paths[0].replace(output_path)
        return output_path

    metas = [get_video_metadata(p) for p in clip_paths]
    any_audio = any(bool(m.get("has_audio")) for m in metas)

    normalized: List[Path] = []
    temp_dir = output_path.parent
    token = uuid.uuid4().hex[:8]
    for idx, p in enumerate(clip_paths):
        norm_p = temp_dir / f"__norm_{token}_{idx}.mp4"
        _normalize_clip(
            input_path=p,
            output_path=norm_p,
            width=width,
            height=height,
            fps=fps,
            target_has_audio=any_audio,
        )
        normalized.append(norm_p)

    cmd = ["ffmpeg", "-y"]
    for p in normalized:
        cmd.extend(["-i", str(p)])

    stream_tags = "".join(
        f"[{i}:v][{i}:a]" if any_audio else f"[{i}:v]" for i in range(len(normalized))
    )
    a_flag = 1 if any_audio else 0
    filter_complex = f"{stream_tags}concat=n={len(normalized)}:v=1:a={a_flag}[outv]" + (
        "[outa]" if any_audio else ""
    )

    cmd.extend(["-filter_complex", filter_complex, "-map", "[outv]"])
    if any_audio:
        cmd.extend(["-map", "[outa]", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "160k"])
    else:
        cmd.append("-an")

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    for p in normalized:
        p.unlink(missing_ok=True)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"FFmpeg concat failed: {proc.stderr[-400:]}")
    return output_path


def run_trim_clip(
    *,
    job_id: str,
    video_path: str,
    start_time: float,
    end_time: float,
) -> None:
    try:
        src = Path(video_path)
        meta = get_video_metadata(src)
        duration = float(meta["duration"] or 5.0)
        fps = float(meta["fps"] or 30.0)
        has_audio = bool(meta["has_audio"])

        s = max(0.0, min(duration - 0.2, float(start_time)))
        e = max(s + 0.2, min(duration, float(end_time)))

        update_job(
            job_id,
            status="running",
            progress=30,
            message=f"Trimming clip ({s:.2f}s -> {e:.2f}s)...",
            log=f"Trimming {src.name} [{s:.2f}s .. {e:.2f}s]",
        )
        out_path = PROCESSED_DIR / f"{job_id}_trimmed.mp4"
        _ffmpeg_trim(
            input_path=src,
            output_path=out_path,
            start_sec=s,
            duration_sec=e - s,
            fps=fps,
            has_audio=has_audio,
        )
        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Trim complete",
            log=f"Saved {out_path.name}",
            result={
                "output_url": f"/api/files/processed/{out_path.name}",
                "download_url": f"/api/files/processed/{out_path.name}",
                "filename": out_path.name,
                "local_path": str(out_path),
                "metadata": get_video_metadata(out_path),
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


def run_replace_clip(
    *,
    job_id: str,
    video_path: str,
    start_time: float,
    end_time: float,
    replacement_mode: str = "ai_scene",  # "ai_scene" | "upload"
    prompt: str = "",
    replacement_video_path: Optional[str] = None,
) -> Dict[str, Any] | None:
    """Replace [start_time..end_time] with a Ken Burns Openverse/architectural scene or uploaded clip."""
    temp_files: List[Path] = []
    try:
        src = Path(video_path)
        meta = get_video_metadata(src)
        duration = float(meta["duration"] or 5.0)
        w = int(meta["width"] or 1280)
        h = int(meta["height"] or 720)
        w = max(2, w - (w % 2))
        h = max(2, h - (h % 2))
        fps = float(meta["fps"] or 30.0)
        has_audio = bool(meta["has_audio"])

        s = max(0.0, min(duration - 0.3, float(start_time)))
        e = max(s + 0.3, min(duration, float(end_time)))
        seg_dur = e - s

        update_job(
            job_id,
            status="running",
            progress=15,
            message="Building replacement segment...",
            log=f"Replacing [{s:.2f}s..{e:.2f}s] ({replacement_mode})",
        )

        # Build middle replacement clip
        mid_path = PROCESSED_DIR / f"__mid_{job_id}.mp4"
        temp_files.append(mid_path)

        if replacement_mode == "upload" and replacement_video_path:
            rep_src = Path(replacement_video_path)
            rep_meta = get_video_metadata(rep_src)
            rep_dur = float(rep_meta.get("duration") or seg_dur)
            raw_mid = PROCESSED_DIR / f"__mid_raw_{job_id}.mp4"
            temp_files.append(raw_mid)
            if rep_dur >= seg_dur:
                _ffmpeg_trim(
                    input_path=rep_src,
                    output_path=raw_mid,
                    start_sec=0.0,
                    duration_sec=seg_dur,
                    fps=fps,
                    has_audio=bool(rep_meta.get("has_audio")),
                )
            else:
                # Loop replacement clip cleanly if shorter than target slot
                cmd_loop = [
                    "ffmpeg",
                    "-y",
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(rep_src),
                    "-t",
                    f"{seg_dur:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-pix_fmt",
                    "yuv420p",
                    "-r",
                    f"{fps:.3f}",
                ]
                if rep_meta.get("has_audio"):
                    cmd_loop.extend(["-c:a", "aac", "-ar", "48000", "-ac", "2"])
                else:
                    cmd_loop.append("-an")
                cmd_loop.append(str(raw_mid))
                subprocess.run(cmd_loop, capture_output=True, check=True, timeout=120)

            _normalize_clip(
                input_path=raw_mid,
                output_path=mid_path,
                width=w,
                height=h,
                fps=fps,
                target_has_audio=False,
            )
            scene_source = "uploaded_clip"
        else:
            num_frames = max(12, int(round(seg_dur * fps)))
            scene_prompt = prompt.strip() or "modern architectural plaza at golden hour"
            scene_source, frame_iter = generate_scene_frames(scene_prompt, w, h, num_frames)

            update_job(
                job_id,
                progress=38,
                message=f"Rendering replacement scene ({scene_source})...",
                log=f"Scene keyframe source={scene_source}, frames={num_frames} ({w}x{h}@{fps}fps)",
            )

            # Pipe BGR24 raw frames directly into FFmpeg (fast, zero PNG intermediates)
            cmd_pipe = [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                "-an",
                str(mid_path),
            ]
            proc_pipe = subprocess.Popen(
                cmd_pipe,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            assert proc_pipe.stdin is not None
            try:
                for frame in frame_iter:
                    proc_pipe.stdin.write(frame.tobytes())
                proc_pipe.stdin.flush()
            except BrokenPipeError:
                pass
            finally:
                try:
                    proc_pipe.stdin.close()
                except Exception:
                    pass
                proc_pipe.stdin = None
            _, stderr_bytes = proc_pipe.communicate(timeout=180)
            if proc_pipe.returncode != 0 or not mid_path.exists():
                raise RuntimeError(f"Scene rawvideo encode failed: {stderr_bytes.decode(errors='ignore')[-350:]}")

        # Keep original audio from [s..e] if source video has audio so replacement never drops track alignment
        mid_final = mid_path
        if has_audio:
            mid_with_audio = PROCESSED_DIR / f"__mid_audio_{job_id}.mp4"
            temp_files.append(mid_with_audio)
            cmd_mux = [
                "ffmpeg",
                "-y",
                "-i",
                str(mid_path),
                "-ss",
                f"{s:.3f}",
                "-t",
                f"{seg_dur:.3f}",
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                str(mid_with_audio),
            ]
            proc_mux = subprocess.run(cmd_mux, capture_output=True, text=True, timeout=60)
            if proc_mux.returncode == 0 and mid_with_audio.exists():
                mid_final = mid_with_audio

        clips_to_stitch: List[Path] = []
        if s > 0.15:
            before_path = PROCESSED_DIR / f"__before_{job_id}.mp4"
            temp_files.append(before_path)
            _ffmpeg_trim(
                input_path=src,
                output_path=before_path,
                start_sec=0.0,
                duration_sec=s,
                fps=fps,
                has_audio=has_audio,
            )
            clips_to_stitch.append(before_path)

        clips_to_stitch.append(mid_final)

        if (duration - e) > 0.15:
            after_path = PROCESSED_DIR / f"__after_{job_id}.mp4"
            temp_files.append(after_path)
            _ffmpeg_trim(
                input_path=src,
                output_path=after_path,
                start_sec=e,
                duration_sec=duration - e,
                fps=fps,
                has_audio=has_audio,
            )
            clips_to_stitch.append(after_path)

        update_job(job_id, progress=76, message="Stitching timeline into final video...")
        out_path = PROCESSED_DIR / f"{job_id}_edited.mp4"
        _ffmpeg_concat(clip_paths=clips_to_stitch, output_path=out_path, width=w, height=h, fps=fps)

        result_payload = {
            "output_url": f"/api/files/processed/{out_path.name}",
            "download_url": f"/api/files/processed/{out_path.name}",
            "filename": out_path.name,
            "local_path": str(out_path),
            "scene_source": scene_source,
            "metadata": get_video_metadata(out_path),
        }
        update_job(
            job_id,
            status="completed",
            progress=100,
            message="Clip replacement complete",
            log=f"Saved {out_path.name} ({scene_source})",
            result=result_payload,
        )
        return result_payload
    except Exception as exc:
        update_job(
            job_id,
            status="failed",
            progress=100,
            message=f"Failed: {exc}",
            log=f"ERROR: {exc}",
            error=str(exc),
        )
        return None
    finally:
        for p in temp_files:
            p.unlink(missing_ok=True)
