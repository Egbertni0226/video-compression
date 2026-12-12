"""Output integrity verification and optional VMAF quality scoring."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from pydantic import BaseModel

from vcomp.deps import popen_group_kwargs, terminate_process_tree
from vcomp.encoders.ffmpeg_av1 import ProcessCallback
from vcomp.probe import VideoInfo, probe_video


class VerificationResult(BaseModel):
    """Result of validating a compressed video against its source."""

    valid: bool
    reason: str = ""
    output_info: VideoInfo | None = None
    vmaf_score: float | None = None


def _vmaf_subsample_for_duration(duration: float) -> int:
    """Use frame subsampling on long videos (>5m / >30m) for 3-5x faster verification with <0.05 drift."""
    if duration >= 1800.0:
        return 5
    if duration >= 300.0:
        return 3
    return 1


def compute_vmaf(
    distorted_path: Path,
    reference_path: Path,
    reference_fps: float | None = None,
    align_vfr: bool = False,
    n_subsample: int = 1,
    cancel_event: threading.Event | None = None,
    on_process: ProcessCallback | None = None,
) -> float:
    """Compute mean VMAF score using FFmpeg's built-in libvmaf filter with instant cancellation."""
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("任务已手动停止")

    threads = max(2, min(8, os.cpu_count() or 4))
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        log_path = Path(tmp.name)

    try:
        # Escape path characters for FFmpeg filtergraph
        safe_log = str(log_path).replace("\\", "/").replace(":", "\\:")
        if align_vfr and reference_fps and reference_fps > 0:
            dist_chain = f"[0:v]fps={reference_fps},settb=AVTB,setpts=N/(24*TB)[dist];"
            ref_chain = f"[1:v]fps={reference_fps},settb=AVTB,setpts=N/(24*TB)[ref];"
        else:
            # Use a shared constant synthetic frame clock (24fps) instead of per-stream FRAME_RATE,
            # preventing 2x/90kHz container r_frame_rate mismatches from desyncing identical frame sequences.
            dist_chain = "[0:v]settb=AVTB,setpts=N/(24*TB)[dist];"
            ref_chain = "[1:v]settb=AVTB,setpts=N/(24*TB)[ref];"
        sub_opt = f":n_subsample={n_subsample}" if n_subsample > 1 else ""
        lavfi = (
            f"{dist_chain}"
            f"{ref_chain}"
            f"[dist][ref]libvmaf=log_fmt=json:log_path='{safe_log}':n_threads={threads}{sub_opt}"
        )
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(distorted_path),
            "-i",
            str(reference_path),
            "-lavfi",
            lavfi,
            "-f",
            "null",
            "-",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            **popen_group_kwargs(),
        )
        if on_process is not None:
            on_process(proc)

        try:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    terminate_process_tree(proc)
                    raise InterruptedError("任务已手动停止")
                time.sleep(0.15)
            returncode = proc.wait()
        except InterruptedError:
            terminate_process_tree(proc)
            raise

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("任务已手动停止")

        if returncode != 0:
            err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            raise RuntimeError(f"VMAF computation failed: {err.strip()}")

        data = json.loads(log_path.read_text(encoding="utf-8"))
        score = data.get("pooled_metrics", {}).get("vmaf", {}).get("mean")
        if score is None:
            raise RuntimeError("VMAF JSON output missing pooled_metrics.vmaf.mean")
        return round(float(score), 2)
    finally:
        if log_path.exists():
            log_path.unlink()


def verify_output(
    original_info: VideoInfo,
    output_path: Path,
    run_vmaf: bool = False,
    cancel_event: threading.Event | None = None,
    on_process: ProcessCallback | None = None,
) -> VerificationResult:
    """Validate that output is readable, duration matches, and size actually shrank."""
    if not output_path.exists() or output_path.stat().st_size == 0:
        return VerificationResult(valid=False, reason="输出文件为空或不存在")

    try:
        out_info = probe_video(output_path)
    except Exception as exc:
        return VerificationResult(valid=False, reason=f"输出文件无法正常读取: {exc}")

    # Duration sanity check (allow 1.5s or 1% drift for container/VFR rounding)
    if original_info.duration > 0:
        tolerance = max(1.5, original_info.duration * 0.01)
        if abs(out_info.duration - original_info.duration) > tolerance:
            return VerificationResult(
                valid=False,
                reason=(
                    f"时长不一致 (原 {original_info.duration:.1f}s vs "
                    f"压制后 {out_info.duration:.1f}s)"
                ),
                output_info=out_info,
            )

    if out_info.size_bytes >= original_info.size_bytes:
        return VerificationResult(
            valid=False,
            reason=(
                f"压制后体积未缩小 ({out_info.size_mb:.2f} MB ≥ "
                f"原 {original_info.size_mb:.2f} MB)"
            ),
            output_info=out_info,
        )

    vmaf_score: float | None = None
    if run_vmaf:
        needs_vfr_align = out_info.is_vfr or (
            original_info.fps > 0
            and out_info.fps > 0
            and abs(out_info.fps - original_info.fps) / original_info.fps > 0.05
        )
        vmaf_score = compute_vmaf(
            output_path,
            original_info.path,
            reference_fps=original_info.fps,
            align_vfr=needs_vfr_align,
            n_subsample=_vmaf_subsample_for_duration(original_info.duration),
            cancel_event=cancel_event,
            on_process=on_process,
        )

    return VerificationResult(
        valid=True,
        output_info=out_info,
        vmaf_score=vmaf_score,
    )
