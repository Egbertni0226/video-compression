"""Step 5: Closed-loop sample-based binary search for optimal CRF (Paradigm B)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vcomp.planner import AdaptivePlan, detect_system_ram_gb
from vcomp.probe import VideoInfo
from vcomp.profiles import build_svtav1_params, build_video_filter_args, format_ffmpeg_svtav1_params
from vcomp.triage import _sample_timestamps


class ProbePoint(BaseModel):
    """Single probe iteration outcome during CRF search."""

    crf: int
    score: float
    metric: Literal["xpsnr", "vmaf"]
    est_full_mb: float
    est_percent: float
    elapsed_seconds: float


class SearchResult(BaseModel):
    """Result of closed-loop sample-based CRF binary search."""

    best_crf: int
    best_score: float
    metric: Literal["xpsnr", "vmaf"]
    est_full_mb: float
    est_percent: float
    probes: list[ProbePoint]
    aborted_by_size_cap: bool = False


def compute_xpsnr(distorted_path: Path, reference_path: Path) -> float:
    """Compute weighted XPSNR ((4Y + U + V)/6) with 8-bit yuv420p alignment for FFmpeg 9.1 safety."""
    # NOTE: FFmpeg 9.1 on arm64 exhibits broken XPSNR values when fed yuv420p10le directly;
    # converting both inputs to yuv420p strictly for scoring produces accurate dB readings.
    lavfi = (
        "[0:v]setpts=PTS-STARTPTS,format=yuv420p[r];"
        "[1:v]setpts=PTS-STARTPTS,format=yuv420p[d];"
        "[r][d]xpsnr"
    )
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(reference_path),
        "-i",
        str(distorted_path),
        "-lavfi",
        lavfi,
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    matches = re.findall(
        r"XPSNR\s+y:\s*([0-9.]+)\s+u:\s*([0-9.]+)\s+v:\s*([0-9.]+)",
        res.stderr,
    )
    if not matches:
        raise RuntimeError(f"Failed to parse XPSNR output: {res.stderr[-300:]}")
    y, u, v = (float(x) for x in matches[-1])
    return round((4.0 * y + u + v) / 6.0, 2)


def _compute_sample_vmaf(distorted_path: Path, reference_path: Path, tmp_dir: Path) -> float:
    threads = max(2, min(8, os.cpu_count() or 4))
    log_path = tmp_dir / f"vmaf_{distorted_path.stem}.json"
    safe_log = str(log_path).replace("\\", "/").replace(":", "\\:")
    lavfi = (
        "[0:v]setpts=PTS-STARTPTS[d];"
        "[1:v]setpts=PTS-STARTPTS[r];"
        f"[d][r]libvmaf=log_fmt=json:log_path='{safe_log}':n_threads={threads}"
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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not log_path.exists():
        raise RuntimeError(f"Sample VMAF failed: {res.stderr.strip()}")
    data = json.loads(log_path.read_text(encoding="utf-8"))
    return round(float(data["pooled_metrics"]["vmaf"]["mean"]), 2)


def _estimate_audio_mb(info: VideoInfo, audio_kbps: int) -> float:
    if not info.has_audio or info.duration <= 0:
        return 0.0
    return (audio_kbps * 1000.0 / 8.0) * info.duration / (1024.0 * 1024.0)


def search_optimal_crf(
    info: VideoInfo,
    plan: AdaptivePlan,
    max_rounds: int = 4,
    sample_count: int = 3,
    sample_seconds: float = 5.0,
    on_probe: Callable[[ProbePoint], None] | None = None,
) -> SearchResult:
    """Run closed-loop binary search on distributed samples to find highest CRF meeting target."""
    cfg = plan.effective_config
    metric = cfg.search_metric
    target = plan.target_xpsnr if metric == "xpsnr" else plan.target_vmaf

    svt_params = format_ffmpeg_svtav1_params(build_svtav1_params(cfg, fps=info.fps))
    vf_args = build_video_filter_args(cfg, info=info)
    probe_preset = str(max(cfg.preset, 5))  # Use preset >= 5 during probing for fast convergence
    ram_gb = detect_system_ram_gb()
    probe_workers = cfg.resolved_probe_parallelism(ram_gb=ram_gb, pixels=info.pixels)

    timestamps = _sample_timestamps(info.duration, count=sample_count, segment_len=sample_seconds)
    total_sample_sec = len(timestamps) * sample_seconds
    est_audio_mb = _estimate_audio_mb(info, cfg.audio_bitrate_kbps)
    orig_mb = max(0.01, info.size_mb)

    low_crf = 18
    high_crf = 50
    probes: list[ProbePoint] = []
    tested: dict[int, ProbePoint] = {}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ref_clips: list[Path] = []
        for idx, ss in enumerate(timestamps):
            ref = td_path / f"ref_{idx}.mp4"
            extract_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                str(ss),
                "-t",
                str(sample_seconds),
                "-i",
                str(info.path),
                "-map",
                "0:v:0",
                *vf_args,
                "-c:v",
                "libx264",
                "-crf",
                "0",
                "-preset",
                "ultrafast",
                str(ref),
            ]
            subprocess.run(extract_cmd, check=True)
            ref_clips.append(ref)

        def eval_crf(crf_val: int) -> ProbePoint:
            if crf_val in tested:
                return tested[crf_val]
            t0 = time.perf_counter()

            def _run_one_sample(item: tuple[int, Path]) -> tuple[int, float]:
                idx, ref = item
                out = td_path / f"enc_{crf_val}_{idx}.mp4"
                enc_cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(ref),
                    "-c:v",
                    "libsvtav1",
                    "-pix_fmt",
                    "yuv420p10le",
                    "-preset",
                    probe_preset,
                    "-crf",
                    str(crf_val),
                    "-svtav1-params",
                    svt_params,
                    str(out),
                ]
                subprocess.run(enc_cmd, check=True)
                score = (
                    compute_xpsnr(out, ref)
                    if metric == "xpsnr"
                    else _compute_sample_vmaf(out, ref, td_path)
                )
                return out.stat().st_size, score

            indexed_refs = list(enumerate(ref_clips))
            if probe_workers > 1 and len(indexed_refs) > 1:
                with ThreadPoolExecutor(max_workers=probe_workers) as pool:
                    sample_results = list(pool.map(_run_one_sample, indexed_refs))
            else:
                sample_results = [_run_one_sample(item) for item in indexed_refs]

            total_bytes = sum(sz for sz, _ in sample_results)
            scores = [sc for _, sc in sample_results]

            avg_score = round(sum(scores) / len(scores), 2)
            est_vid_mb = (total_bytes / (1024.0 * 1024.0)) * (info.duration / total_sample_sec)
            est_full_mb = round(est_vid_mb + est_audio_mb, 2)
            est_pct = round((est_full_mb / orig_mb) * 100.0, 1)
            pt = ProbePoint(
                crf=crf_val,
                score=avg_score,
                metric=metric,
                est_full_mb=est_full_mb,
                est_percent=est_pct,
                elapsed_seconds=round(time.perf_counter() - t0, 1),
            )
            tested[crf_val] = pt
            probes.append(pt)
            if on_probe is not None:
                on_probe(pt)
            return pt

        # Binary search for the HIGHEST CRF whose score >= target
        best_passing: ProbePoint | None = None
        next_crf = max(low_crf, min(high_crf, cfg.crf))

        for _ in range(max_rounds):
            pt = eval_crf(next_crf)
            if pt.score >= target:
                if best_passing is None or pt.crf > best_passing.crf:
                    best_passing = pt
                low_crf = pt.crf + 1
            else:
                high_crf = pt.crf - 1

            if low_crf > high_crf:
                break
            next_crf = (low_crf + high_crf) // 2
            if next_crf in tested:
                break

    chosen = best_passing if best_passing is not None else min(probes, key=lambda p: abs(p.score - target))
    aborted = chosen.est_percent > cfg.max_encoded_percent

    return SearchResult(
        best_crf=chosen.crf,
        best_score=chosen.score,
        metric=metric,
        est_full_mb=chosen.est_full_mb,
        est_percent=chosen.est_percent,
        probes=probes,
        aborted_by_size_cap=aborted,
    )
