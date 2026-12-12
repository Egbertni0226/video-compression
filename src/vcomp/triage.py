"""Step 2: Lightweight content triage (YDIF motion, cropdetect, scdet, Wavelet-MAD noise sigma)."""

from __future__ import annotations

import re
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from vcomp.probe import VideoInfo


class SegmentStat(BaseModel):
    """Per-anchor complexity snapshot captured during lightweight triage."""

    timestamp: float
    duration: float
    ydif_mean: float = 0.0
    yavg_mean: float = 128.0
    scene_cuts: int = 0


class TriageReport(BaseModel):
    """Structured content characteristics extracted in a lightweight pass."""

    ydif_mean: float = 0.0
    ydif_median: float = 0.0
    ydif_max: float = 0.0
    duplicate_ratio: float = 0.0
    scene_cuts_per_min: float = 0.0
    noise_sigma: float = 0.0
    spatial_energy: float = 0.0
    flat_ratio: float = 0.0
    sat_mean: float = 0.0
    yavg_mean: float = 128.0
    dark_frame_ratio: float = 0.0
    detected_crop: str | None = None
    black_bar_ratio: float = 0.0
    is_interlaced: bool = False
    interlace_scan_type: Literal["progressive", "tff", "bff", "unknown"] = "progressive"
    detected_content: Literal["screen", "anime", "low_motion", "live"] = "live"
    segment_stats: list[SegmentStat] = Field(default_factory=list)
    elapsed_seconds: float = 0.0


def _triage_anchor_plan(duration: float) -> tuple[int, float]:
    """Scale triage anchor count & window length by duration to map long-video complexity."""
    if duration <= 0:
        return 1, 3.0
    if duration < 45.0:
        return 3, min(10.0, max(3.0, duration))
    if duration < 180.0:
        return 4, 10.0
    if duration < 900.0:  # 3 - 15 min
        return 6, 8.0
    if duration < 2700.0:  # 15 - 45 min
        return 9, 7.0
    return 12, 6.0  # > 45 min (1 - 2.5h+)


def _sample_timestamps(duration: float, count: int, segment_len: float) -> list[float]:
    """Choose evenly spaced seek timestamps safely inside the video duration."""
    if duration <= segment_len * 1.5 or duration <= 0:
        return [0.0]
    usable = max(0.0, duration - segment_len)
    if count <= 1:
        return [round(usable * 0.5, 2)]
    fractions = [0.15 + 0.70 * (i / (count - 1)) for i in range(count)]
    return [round(usable * frac, 2) for frac in fractions]


def _parse_crop_dimensions(crop_expr: str) -> tuple[int, int] | None:
    parts = crop_expr.split(":")
    if len(parts) != 4:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _analyze_native_gray_frames(
    path: Path,
    width: int,
    height: int,
    duration: float,
    num_frames: int = 5,
    stride: int = 4,
) -> tuple[float, float, float]:
    """Extract active-region Wavelet-MAD noise sigma, spatial gradient energy, and flat-region ratio."""
    if width < 16 or height < 16:
        return 0.0, 0.0, 0.0

    timestamps = _sample_timestamps(duration, count=num_frames, segment_len=1.0)
    sigmas: list[float] = []
    grad_means: list[float] = []
    flat_ratios: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for idx, ss in enumerate(timestamps):
            raw_path = td_path / f"frame_{idx}.gray"
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                str(ss),
                "-i",
                str(path),
                "-vframes",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                str(raw_path),
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode != 0 or not raw_path.exists():
                continue

            buf = raw_path.read_bytes()
            if len(buf) < width * height:
                continue

            hh_all: list[float] = []
            hh_active: list[float] = []
            grads: list[float] = []
            flat_cnt = 0

            for y in range(1, height - 1, stride):
                r_prev = (y - 1) * width
                r0 = y * width
                r1 = (y + 1) * width
                for x in range(1, width - 1, stride):
                    p00 = buf[r0 + x]
                    p01 = buf[r0 + x + 1]
                    p10 = buf[r1 + x]
                    p11 = buf[r1 + x + 1]

                    # Spatial gradient (L1 central difference)
                    gx = abs(p01 - buf[r0 + x - 1])
                    gy = abs(p10 - buf[r_prev + x])
                    g = (gx + gy) * 0.5
                    grads.append(g)
                    if g <= 2.0:
                        flat_cnt += 1

                    # 2D Haar HH1 diagonal detail: ((I00 - I01) - (I10 - I11)) / 2
                    hh = abs(((p00 - p01) - (p10 - p11)) * 0.5)
                    hh_all.append(hh)
                    # Exclude dead DCT-quantized flat blocks (act==0) & hard object edges (act>24)
                    act = abs(p00 - p01) + abs(p00 - p10)
                    if 1 <= act <= 24:
                        hh_active.append(hh)

            if grads:
                grad_means.append(statistics.mean(grads))
                flat_ratios.append(flat_cnt / len(grads))

            sample_hh = hh_active if len(hh_active) >= 64 else hh_all
            if sample_hh:
                mad = statistics.median(sample_hh)
                sigmas.append(mad / 0.6745)

    sigma_val = round(statistics.median(sigmas), 2) if sigmas else 0.0
    spatial_val = round(statistics.mean(grad_means), 2) if grad_means else 0.0
    flat_val = round(statistics.mean(flat_ratios), 3) if flat_ratios else 0.0
    return sigma_val, spatial_val, flat_val


def estimate_wavelet_mad_sigma(
    path: Path,
    width: int,
    height: int,
    duration: float,
    num_frames: int = 5,
    stride: int = 4,
) -> float:
    """Estimate native-resolution luma noise sigma via 2D Haar diagonal subband (HH1) MAD."""
    sigma, _, _ = _analyze_native_gray_frames(
        path, width, height, duration, num_frames=num_frames, stride=stride
    )
    return sigma


def classify_content(
    ydif_mean: float,
    ydif_median: float,
    duplicate_ratio: float,
    *,
    flat_ratio: float = 0.0,
    spatial_energy: float = 0.0,
    sat_mean: float = 0.0,
    noise_sigma: float = 0.0,
) -> Literal["screen", "anime", "low_motion", "live"]:
    """Classify source into screen recording, 2D anime, low-motion static shot, or live-action."""
    if duplicate_ratio >= 0.50 and ydif_median < 0.5:
        return "screen"
    # 2D cel animation signature: large flat fills + crisp outlines + rich chroma + stepped 2s/3s cadence
    if (
        flat_ratio >= 0.68
        and spatial_energy >= 4.5
        and sat_mean >= 52.0
        and noise_sigma < 2.5
        and 0.12 <= duplicate_ratio < 0.65
    ):
        return "anime"
    if ydif_median < 1.5 and ydif_mean < 3.0:
        return "low_motion"
    return "live"


_INTERLACE_SUSPECT_EXTS = {".ts", ".avi", ".mkv", ".mov", ".m2ts", ".vob", ".mpg", ".mpeg"}


def _needs_idet_check(info: VideoInfo) -> bool:
    """Decide whether to piggyback FFmpeg idet filter on the triage pass."""
    if info.field_order in ("tt", "bb", "tb", "bt"):
        return True
    if info.field_order == "progressive":
        return False
    return info.path.suffix.lower() in _INTERLACE_SUSPECT_EXTS


def _parse_idet_counts(stderr_text: str) -> tuple[int, int, int]:
    """Parse Multi frame detection TFF/BFF/Progressive totals from FFmpeg idet stderr."""
    tff_total = 0
    bff_total = 0
    prog_total = 0
    for m in re.finditer(
        r"Multi frame detection:\s*TFF:\s*(\d+)\s+BFF:\s*(\d+)\s+Progressive:\s*(\d+)",
        stderr_text,
    ):
        tff_total += int(m.group(1))
        bff_total += int(m.group(2))
        prog_total += int(m.group(3))
    return tff_total, bff_total, prog_total


def run_triage(info: VideoInfo) -> TriageReport:
    """Run fast multi-anchor triage (YDIF, cropdetect, scdet, optional idet) + spatial/noise analysis."""
    t0 = time.perf_counter()

    anchor_count, seg_len = _triage_anchor_plan(info.duration)
    timestamps = _sample_timestamps(info.duration, count=anchor_count, segment_len=seg_len)

    ydifs: list[float] = []
    yavgs: list[float] = []
    sats: list[float] = []
    crops: list[str] = []
    segment_stats: list[SegmentStat] = []
    sc_count = 0
    sampled_seconds = 0.0
    run_idet = _needs_idet_check(info)
    idet_tff = 0
    idet_bff = 0
    idet_prog = 0

    vf_prefix = "idet,cropdetect=24:2:0," if run_idet else "cropdetect=24:2:0,"
    vf_chain = (
        f"{vf_prefix}fps=2,scale=640:-2,signalstats,"
        "metadata=print:key=lavfi.signalstats.YDIF,"
        "metadata=print:key=lavfi.signalstats.YAVG,"
        "metadata=print:key=lavfi.signalstats.SATAVG,scdet=threshold=10"
    )

    for ss in timestamps:
        actual_t = min(seg_len, max(1.0, info.duration - ss)) if info.duration > 0 else seg_len
        sampled_seconds += actual_t
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-ss",
            str(ss),
            "-t",
            str(round(actual_t, 2)),
            "-i",
            str(info.path),
            "-an",
            "-vf",
            vf_chain,
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        text = res.stderr
        seg_ydifs = [float(m) for m in re.findall(r"lavfi\.signalstats\.YDIF=([0-9.]+)", text)]
        # Drop the very first frame of each segment (signalstats emits YDIF=0.0 with no prior frame)
        if len(seg_ydifs) > 1 and seg_ydifs[0] == 0.0:
            seg_ydifs = seg_ydifs[1:]
        seg_yavgs = [float(m) for m in re.findall(r"lavfi\.signalstats\.YAVG=([0-9.]+)", text)]
        seg_sats = [float(m) for m in re.findall(r"lavfi\.signalstats\.SATAVG=([0-9.]+)", text)]
        seg_sc = len(re.findall(r"lavfi\.scd\.score:\s*([0-9.]+)", text))

        ydifs.extend(seg_ydifs)
        yavgs.extend(seg_yavgs)
        sats.extend(seg_sats)
        crops.extend(re.findall(r"crop=([0-9]+:[0-9]+:[0-9]+:[0-9]+)", text))
        sc_count += seg_sc
        segment_stats.append(
            SegmentStat(
                timestamp=ss,
                duration=round(actual_t, 2),
                ydif_mean=round(statistics.mean(seg_ydifs), 2) if seg_ydifs else 0.0,
                yavg_mean=round(statistics.mean(seg_yavgs), 1) if seg_yavgs else 128.0,
                scene_cuts=seg_sc,
            )
        )
        if run_idet:
            tff_c, bff_c, prog_c = _parse_idet_counts(text)
            idet_tff += tff_c
            idet_bff += bff_c
            idet_prog += prog_c

    # Interlacing verdict: combine idet visual scan with ffprobe field_order hint
    interlaced_frames = idet_tff + idet_bff
    is_interlaced = False
    interlace_scan_type: Literal["progressive", "tff", "bff", "unknown"] = "progressive"
    if run_idet and interlaced_frames >= 10 and interlaced_frames > idet_prog:
        is_interlaced = True
        interlace_scan_type = "tff" if idet_tff >= idet_bff else "bff"
    elif info.field_order in ("tt", "tb", "bb", "bt") and idet_prog <= interlaced_frames * 2:
        is_interlaced = True
        interlace_scan_type = "tff" if info.field_order in ("tt", "tb") else "bff"

    # Drop the very first YDIF=0 per segment if needed, compute robust stats
    ydif_mean = round(statistics.mean(ydifs), 2) if ydifs else 0.0
    ydif_median = round(statistics.median(ydifs), 2) if ydifs else 0.0
    ydif_max = round(max(ydifs), 2) if ydifs else 0.0
    yavg_mean = round(statistics.mean(yavgs), 1) if yavgs else 128.0
    dark_frame_ratio = (
        round(sum(1 for y in yavgs if y < 75.0) / len(yavgs), 3) if yavgs else 0.0
    )
    dup_ratio = (
        round(sum(1 for y in ydifs if y < 0.08) / len(ydifs), 3) if ydifs else 0.0
    )
    cuts_per_min = (
        round(sc_count / (sampled_seconds / 60.0), 2) if sampled_seconds > 0 else 0.0
    )

    # Conservative multi-point black bar crop consensus (>= 85% agreement & >= 5% bar area)
    # Use display dimensions because FFmpeg auto-rotates frames before -vf cropdetect.
    eff_w, eff_h = info.display_width, info.display_height
    detected_crop: str | None = None
    black_bar_ratio = 0.0
    if crops and eff_w > 0 and eff_h > 0:
        top_crop, top_cnt = Counter(crops).most_common(1)[0]
        agreement = top_cnt / len(crops)
        dims = _parse_crop_dimensions(top_crop)
        if agreement >= 0.85 and dims is not None:
            cw, ch = dims
            if cw > 0 and ch > 0 and (cw < eff_w or ch < eff_h):
                area_ratio = 1.0 - (cw * ch) / (eff_w * eff_h)
                black_bar_ratio = round(max(0.0, area_ratio), 3)
                if black_bar_ratio >= 0.05:
                    detected_crop = top_crop

    sat_mean = round(statistics.mean(sats), 1) if sats else 0.0
    noise_sigma, spatial_energy, flat_ratio = _analyze_native_gray_frames(
        info.path, eff_w, eff_h, info.duration
    )
    detected_content = classify_content(
        ydif_mean,
        ydif_median,
        dup_ratio,
        flat_ratio=flat_ratio,
        spatial_energy=spatial_energy,
        sat_mean=sat_mean,
        noise_sigma=noise_sigma,
    )

    return TriageReport(
        ydif_mean=ydif_mean,
        ydif_median=ydif_median,
        ydif_max=ydif_max,
        duplicate_ratio=dup_ratio,
        scene_cuts_per_min=cuts_per_min,
        noise_sigma=noise_sigma,
        spatial_energy=spatial_energy,
        flat_ratio=flat_ratio,
        sat_mean=sat_mean,
        yavg_mean=yavg_mean,
        dark_frame_ratio=dark_frame_ratio,
        detected_crop=detected_crop,
        black_bar_ratio=black_bar_ratio,
        is_interlaced=is_interlaced,
        interlace_scan_type=interlace_scan_type,
        detected_content=detected_content,
        segment_stats=segment_stats,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
