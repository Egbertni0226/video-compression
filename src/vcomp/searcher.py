"""Step 5: Closed-loop sample-based binary search for optimal CRF (Paradigm B)."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vcomp.deps import detect_system_ram_gb, popen_group_kwargs, terminate_process_tree
from vcomp.encoders.ffmpeg_av1 import ProcessCallback

from vcomp.planner import AdaptivePlan
from vcomp.probe import VideoInfo
from vcomp.profiles import (
    build_color_args,
    build_svtav1_params,
    build_video_filter_args,
    format_ffmpeg_svtav1_params,
)
from vcomp.triage import _sample_timestamps


class ProbePoint(BaseModel):
    """Single probe iteration outcome during CRF search."""

    crf: int
    score: float
    min_score: float | None = None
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
        "[0:v]settb=AVTB,setpts=N/(24*TB),format=yuv420p[r];"
        "[1:v]settb=AVTB,setpts=N/(24*TB),format=yuv420p[d];"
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


def _compute_sample_vmaf(
    distorted_path: Path,
    reference_path: Path,
    tmp_dir: Path,
    n_subsample: int = 2,
) -> float:
    threads = max(2, min(8, os.cpu_count() or 4))
    log_path = tmp_dir / f"vmaf_{distorted_path.stem}.json"
    safe_log = str(log_path).replace("\\", "/").replace(":", "\\:")
    lavfi = (
        "[0:v]settb=AVTB,setpts=N/(24*TB)[d];"
        "[1:v]settb=AVTB,setpts=N/(24*TB)[r];"
        f"[d][r]libvmaf=log_fmt=json:log_path='{safe_log}':n_threads={threads}:n_subsample={n_subsample}"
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
    vmaf_pool = data["pooled_metrics"]["vmaf"]
    # Prefer harmonic_mean to penalize localized frame-level quality dips
    return round(float(vmaf_pool.get("harmonic_mean", vmaf_pool["mean"])), 2)


def _aggregate_segment_scores(scores: list[float]) -> tuple[float, float]:
    """Return (harmonic_mean, min_score) across sampled segments to protect worst-case scenes."""
    if not scores:
        return 0.0, 0.0
    hmean = len(scores) / sum(1.0 / max(1.0, s) for s in scores)
    return round(hmean, 2), round(min(scores), 2)


def _estimate_audio_mb(info: VideoInfo, audio_kbps: int) -> float:
    if not info.has_audio or info.duration <= 0:
        return 0.0
    return (audio_kbps * 1000.0 / 8.0) * info.duration / (1024.0 * 1024.0)


def _score_transform(score: float, metric: Literal["xpsnr", "vmaf"]) -> float:
    """Transform VMAF to logit space for near-linear CRF interpolation; keep XPSNR linear."""
    if metric != "vmaf":
        return score
    p = max(0.01, min(0.995, score / 100.0))
    return math.log(p / (1.0 - p))


def _predict_next_crf_secant(
    probes: list[ProbePoint],
    target: float,
    metric: Literal["xpsnr", "vmaf"],
    low_crf: int,
    high_crf: int,
    max_extrap_step: int = 10,
) -> int:
    """Predict next CRF via bracketed Logit-Secant interpolation with extrapolation trust-region."""
    if len(probes) < 2:
        return (low_crf + high_crf) // 2

    # Prefer the tightest bracketing pair around target; otherwise use the 2 closest probes
    below = [p for p in probes if p.score < target]
    above = [p for p in probes if p.score >= target]
    bracketed = bool(below and above)
    if bracketed:
        p1 = min(above, key=lambda p: p.score - target)
        p2 = min(below, key=lambda p: target - p.score)
    else:
        ordered = sorted(probes, key=lambda p: abs(p.score - target))
        p1, p2 = ordered[0], ordered[1]

    y1 = _score_transform(p1.score, metric)
    y2 = _score_transform(p2.score, metric)
    yt = _score_transform(target, metric)
    if abs(y2 - y1) < 1e-6 or p1.crf == p2.crf:
        return (low_crf + high_crf) // 2

    est = p1.crf + (yt - y1) * (p2.crf - p1.crf) / (y2 - y1)
    if not bracketed:
        # Trust-region clamp prevents flat high-VMAF slopes from jumping wildly to CRF bounds
        delta = max(-float(max_extrap_step), min(float(max_extrap_step), est - p1.crf))
        est = p1.crf + delta
    return max(low_crf, min(high_crf, round(est)))


def search_optimal_crf(
    info: VideoInfo,
    plan: AdaptivePlan,
    max_rounds: int | None = None,
    sample_count: int | None = None,
    sample_seconds: float | None = None,
    on_probe: Callable[[ProbePoint], None] | None = None,
    cancel_event: threading.Event | None = None,
    on_process: ProcessCallback | None = None,
) -> SearchResult:
    """Run closed-loop Logit-Secant search on distributed samples to find highest CRF meeting target."""
    cfg = plan.effective_config
    metric = cfg.search_metric
    target = plan.target_xpsnr if metric == "xpsnr" else plan.target_vmaf

    # Honor Step 4 SearchBudget (GPF + duration-scaled + complexity-stratified timestamps)
    budget = plan.search_budget
    short_clip_mode = info.duration < 180.0
    if budget is not None:
        eff_samples = sample_count if sample_count is not None else budget.sample_count
        eff_seg_sec = sample_seconds if sample_seconds is not None else budget.sample_seconds
        eff_rounds = max_rounds if max_rounds is not None else budget.max_rounds
        probe_preset_int = max(cfg.preset, budget.probe_preset)
    else:
        default_samples = plan.recommended_samples or (2 if short_clip_mode else 4)
        eff_samples = sample_count if sample_count is not None else default_samples
        eff_seg_sec = sample_seconds if sample_seconds is not None else (4.0 if short_clip_mode else 6.0)
        eff_rounds = max_rounds if max_rounds is not None else (3 if short_clip_mode else 4)
        probe_preset_int = max(cfg.preset, 8 if short_clip_mode else 6)

    probe_preset = str(probe_preset_int)
    # Fast proxy presets (e.g. Preset 8/7/6 vs final Preset 4) produce slightly larger bitstreams
    preset_gap = probe_preset_int - cfg.preset
    proxy_size_factor = (
        0.90 if preset_gap >= 4 else (0.93 if preset_gap == 3 else (0.95 if preset_gap >= 2 else 1.0))
    )

    svt_params = format_ffmpeg_svtav1_params(
        build_svtav1_params(cfg, fps=info.fps, info=info)
    )
    vf_args = build_video_filter_args(cfg, info=info)
    color_args = build_color_args(info)
    ram_gb = detect_system_ram_gb()
    probe_workers = cfg.resolved_probe_parallelism(ram_gb=ram_gb, pixels=info.pixels)

    if (
        budget is not None
        and budget.timestamps
        and sample_count is None
        and sample_seconds is None
    ):
        timestamps = list(budget.timestamps)
    else:
        timestamps = _sample_timestamps(info.duration, count=eff_samples, segment_len=eff_seg_sec)
    total_sample_sec = len(timestamps) * eff_seg_sec
    est_audio_mb = _estimate_audio_mb(info, cfg.audio_bitrate_kbps)
    orig_mb = max(0.01, info.size_mb)

    low_crf = 18
    high_crf = 52
    probes: list[ProbePoint] = []
    tested: dict[int, ProbePoint] = {}

    custom_tmp = cfg.resolved_temp_dir()
    with tempfile.TemporaryDirectory(dir=str(custom_tmp) if custom_tmp is not None else None) as td:
        td_path = Path(td)
        ref_clips: list[Path] = []
        def _run_cancellable(cmd: list[str]) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已手动停止")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                **popen_group_kwargs(priority=cfg.process_priority),
            )
            if on_process is not None:
                on_process(proc)
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    terminate_process_tree(proc)
                    raise InterruptedError("任务已手动停止")
                time.sleep(0.15)
            rc = proc.wait()
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已手动停止")
            if rc != 0:
                err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                raise RuntimeError(f"Probe command failed (exit {rc}): {err.strip()}")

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
                str(eff_seg_sec),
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
            _run_cancellable(extract_cmd)
            ref_clips.append(ref)

        def eval_crf(crf_val: int) -> ProbePoint:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("任务已手动停止")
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
                    *color_args,
                    str(out),
                ]
                _run_cancellable(enc_cmd)
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("任务已手动停止")
                vmaf_sub = 3 if total_sample_sec >= 24.0 else 2
                score = (
                    compute_xpsnr(out, ref)
                    if metric == "xpsnr"
                    else _compute_sample_vmaf(out, ref, td_path, n_subsample=vmaf_sub)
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

            pooled_score, min_seg_score = _aggregate_segment_scores(scores)
            est_vid_mb = (
                (total_bytes / (1024.0 * 1024.0))
                * (info.duration / total_sample_sec)
                * proxy_size_factor
            )
            est_full_mb = round(est_vid_mb + est_audio_mb, 2)
            est_pct = round((est_full_mb / orig_mb) * 100.0, 1)
            pt = ProbePoint(
                crf=crf_val,
                score=pooled_score,
                min_score=min_seg_score,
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

        # Logit-Secant interpolation search for the HIGHEST CRF meeting target + worst-segment floor
        floor_margin = 3.5 if metric == "vmaf" else 2.0
        best_passing: ProbePoint | None = None
        next_crf = max(low_crf, min(high_crf, cfg.crf))

        for round_idx in range(eff_rounds):
            pt = eval_crf(next_crf)
            floor_ok = pt.min_score is None or pt.min_score >= target - floor_margin
            if pt.score >= target - 0.25 and floor_ok:
                if best_passing is None or pt.crf > best_passing.crf:
                    best_passing = pt
                # Early convergence stop: already within tight tolerance of target integer CRF
                tight_upper = target + (0.30 if metric == "vmaf" else 0.25)
                if pt.score <= tight_upper:
                    break
                low_crf = max(low_crf, pt.crf + 1)
            else:
                high_crf = min(high_crf, pt.crf - 1)

            if low_crf > high_crf:
                break

            if round_idx == 0:
                step = 6 if pt.score >= target else -6
                candidate = max(low_crf, min(high_crf, pt.crf + step))
            else:
                candidate = _predict_next_crf_secant(probes, target, metric, low_crf, high_crf)

            if candidate in tested:
                candidate = (low_crf + high_crf) // 2
            if candidate in tested:
                break
            next_crf = candidate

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
