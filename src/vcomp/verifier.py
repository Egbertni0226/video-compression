"""Output integrity verification and optional VMAF quality scoring."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

from pydantic import BaseModel

from vcomp.probe import VideoInfo, probe_video


class VerificationResult(BaseModel):
    """Result of validating a compressed video against its source."""

    valid: bool
    reason: str = ""
    output_info: VideoInfo | None = None
    vmaf_score: float | None = None


def compute_vmaf(
    distorted_path: Path,
    reference_path: Path,
    reference_fps: float | None = None,
    align_vfr: bool = False,
) -> float:
    """Compute mean VMAF score using FFmpeg's built-in libvmaf filter."""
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
        lavfi = (
            f"{dist_chain}"
            f"{ref_chain}"
            f"[dist][ref]libvmaf=log_fmt=json:log_path='{safe_log}':n_threads={threads}"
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
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"VMAF computation failed: {result.stderr.strip()}")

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
        )

    return VerificationResult(
        valid=True,
        output_info=out_info,
        vmaf_score=vmaf_score,
    )
