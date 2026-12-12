"""Steps 3 & 4: Modular 4-Layer Parameter Planner with DecisionTrace + Paradigm Router."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from pathlib import Path
import subprocess
import sys
from typing import Literal

from pydantic import BaseModel, Field

from vcomp.config import ContainerFormat, ContentType, QualityTier, VcompConfig
from vcomp.probe import VideoInfo
from vcomp.triage import SegmentStat, TriageReport

DecisionOwner = Literal["encoder_native", "vcomp_table", "vcomp_heuristic", "user_override"]
Paradigm = Literal["A_heuristic", "B_sample_search", "C_av1an"]


class DecisionEntry(BaseModel):
    """Explainable trace record for a single locked parameter."""

    knob: str
    value: str
    owner: DecisionOwner
    layer: str
    reason: str


class SearchBudget(BaseModel):
    """Step 4 search budget passed to Step 5 Paradigm B closed-loop CRF search."""

    sample_count: int
    sample_seconds: float
    probe_preset: int
    max_rounds: int
    timestamps: list[float] = Field(default_factory=list)
    strategy: Literal["stratified", "uniform"] = "uniform"


class AdaptivePlan(BaseModel):
    """Complete Step 3 & 4 output ready for Step 5 search or Step 6 encode."""

    paradigm: Paradigm
    paradigm_reason: str
    target_vmaf: float
    target_xpsnr: float
    recommended_samples: int | None = None
    search_budget: SearchBudget | None = None
    effective_config: VcompConfig
    traces: list[DecisionEntry]


# Layer 2 declarative quality tier table (base_crf calibrated at tune=0; tune=5 adds perceptual offset)
QUALITY_TIER_TABLE: dict[QualityTier, dict[str, float | int]] = {
    QualityTier.ARCHIVAL: {
        "base_crf": 26,
        "tune5_offset": 0,
        "preset": 4,
        "audio_kbps": 128,
        "target_vmaf": 95.0,
        "target_xpsnr": 41.0,
    },
    QualityTier.BALANCED: {
        "base_crf": 34,
        "tune5_offset": 4,
        "preset": 4,
        "audio_kbps": 64,
        "target_vmaf": 93.5,
        "target_xpsnr": 39.5,
    },
    QualityTier.COMPACT: {
        "base_crf": 38,
        "tune5_offset": 4,
        "preset": 4,
        "audio_kbps": 64,
        "target_vmaf": 92.0,
        "target_xpsnr": 37.5,
    },
    QualityTier.EXTREME: {
        "base_crf": 42,
        "tune5_offset": 3,
        "preset": 5,
        "audio_kbps": 48,
        "target_vmaf": 89.5,
        "target_xpsnr": 35.5,
    },
}


@dataclass
class _PlanContext:
    """Mutable planning state threaded cleanly through Layer 1 -> Layer 4."""

    info: VideoInfo
    triage: TriageReport
    base_config: VcompConfig
    overrides: set[str]
    ram_gb: float | None
    updates: dict[str, object] = field(default_factory=dict)
    traces: list[DecisionEntry] = field(default_factory=list)
    content_type: ContentType = ContentType.LIVE
    chosen_tune: int = 0
    base_crf: int = 34
    tune5_offset: int = 0
    base_audio_kbps: int = 64
    target_vmaf: float = 93.5
    target_xpsnr: float = 39.5
    enable_vb: bool = False

    def record(
        self,
        knob: str,
        value: str,
        owner: DecisionOwner,
        layer: str,
        reason: str,
    ) -> None:
        self.traces.append(
            DecisionEntry(knob=knob, value=value, owner=owner, layer=layer, reason=reason)
        )


def detect_system_ram_gb() -> float | None:
    """Detect total physical RAM in GB across macOS, Windows, and Linux."""
    if sys.platform == "darwin":
        res = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return round(int(res.stdout.strip()) / (1024**3), 1)
    elif sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return round(status.ullTotalPhys / (1024**3), 1)
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024**2), 1)
    return None


def _apply_layer1_pareto_defaults(ctx: _PlanContext) -> None:
    """Layer 1: Universal zero-cost Pareto compression wins built into SVT-AV1 4.x."""
    ctx.updates["scm"] = 2
    ctx.updates["enable_qm"] = True
    ctx.updates["tf_strength"] = 2
    ctx.record(
        knob="scm / aq-mode / qm / tf",
        value="scm=2, aq-mode=2, qm-min=2/4, tf-strength=2, 32帧金字塔",
        owner="encoder_native",
        layer="Layer 1",
        reason="开启自适应量化矩阵(QM)与轻度时域滤波(TF=2)，保持闭合GOP 32帧金字塔零耗时白捡压缩率",
    )


def _apply_layer2_tier_profile(ctx: _PlanContext) -> None:
    """Layer 2: Declarative quality tier & coarse content-class strategy table."""
    tier_spec = QUALITY_TIER_TABLE[ctx.base_config.quality_tier]
    ctx.base_crf = int(tier_spec["base_crf"])
    ctx.tune5_offset = int(tier_spec["tune5_offset"])
    base_preset = int(tier_spec["preset"])
    ctx.base_audio_kbps = int(tier_spec["audio_kbps"])
    ctx.target_vmaf = float(tier_spec["target_vmaf"])
    ctx.target_xpsnr = float(tier_spec["target_xpsnr"])

    if "content_type" in ctx.overrides:
        ctx.content_type = ctx.base_config.content_type
        ctx.record(
            knob="content_type",
            value=ctx.content_type.value,
            owner="user_override",
            layer="Layer 4",
            reason="用户显式指定片源类型",
        )
    else:
        if ctx.triage.detected_content == "screen":
            ctx.content_type = ContentType.SCREEN
        elif ctx.triage.detected_content == "anime":
            ctx.content_type = ContentType.ANIME
        else:
            ctx.content_type = ContentType.LIVE
        ctx.updates["content_type"] = ctx.content_type
        ctx.record(
            knob="content_type",
            value=f"{ctx.content_type.value} (体检: {ctx.triage.detected_content})",
            owner="vcomp_table",
            layer="Layer 2",
            reason=(
                f"YDIF中位={ctx.triage.ydif_median}, 重复帧={ctx.triage.duplicate_ratio*100:.0f}%, "
                f"空间梯度={ctx.triage.spatial_energy:.1f}, 平坦区={ctx.triage.flat_ratio*100:.0f}%"
            ),
        )

    if "tune" in ctx.overrides:
        ctx.chosen_tune = ctx.base_config.tune
    elif ctx.base_config.quality_tier == QualityTier.ARCHIVAL or ctx.content_type in (
        ContentType.ANIME,
        ContentType.SCREEN,
    ):
        ctx.chosen_tune = 0
    else:
        ctx.chosen_tune = 5

    ctx.updates["preset"] = base_preset
    ctx.updates["tune"] = ctx.chosen_tune
    tune_desc = (
        "tune=5 (VMAF 感知锐化省流，同 VMAF 省 ~28%)"
        if ctx.chosen_tune == 5
        else "tune=0 (VQ 原味保真，零锐化预处理)"
    )
    ctx.record(
        knob="pix_fmt / tune / preset",
        value=f"yuv420p10le, {tune_desc}, preset={base_preset}",
        owner="vcomp_table",
        layer="Layer 2",
        reason=f"档位 {ctx.base_config.quality_tier.value} 策略表（10-bit 防色带省 5-12%）",
    )


def _plan_psychovisual_and_integrity(ctx: _PlanContext) -> None:
    """Layer 3a-3c: Film grain, variance boost, HDR/color, interlace, crop, VFR, and streams."""
    info, tr = ctx.info, ctx.triage

    # 3a. Wavelet-MAD noise sigma -> film-grain & film-grain-denoise
    if ctx.content_type in (ContentType.ANIME, ContentType.SCREEN):
        fg, fg_denoise = 0, 0
        fg_reason = f"{ctx.content_type.value} 片源关闭颗粒合成保护锐利线条/文字"
    elif tr.noise_sigma < 4.0:
        fg, fg_denoise = 0, 0
        fg_reason = (
            f"实测 Wavelet-MAD σ={tr.noise_sigma:.2f} < 4.0"
            "（现代干净数码源，关闭 FGS 同 VMAF 省 ~6% 且提速 ~44%）"
        )
    elif tr.noise_sigma <= 7.0:
        fg, fg_denoise = 6, 1
        fg_reason = f"实测 Wavelet-MAD σ={tr.noise_sigma:.2f}（中度颗粒，轻度 FGS + 滤噪）"
    else:
        fg, fg_denoise = 12, 1
        fg_reason = f"实测 Wavelet-MAD σ={tr.noise_sigma:.2f} > 7.0（高噪/胶片源，启用 FGS 降噪省 15-30%）"

    ctx.updates["film_grain"] = fg
    ctx.updates["film_grain_denoise"] = fg_denoise
    ctx.record("film-grain / denoise", f"film-grain={fg}, denoise={fg_denoise}", "vcomp_heuristic", "Layer 3", fg_reason)

    # 3b. Variance-boost for archival, anime, HDR, or dark/low-light scenes
    is_dark_scene = tr.dark_frame_ratio >= 0.30 or tr.yavg_mean < 85.0
    if (
        ctx.base_config.quality_tier == QualityTier.ARCHIVAL
        or ctx.content_type == ContentType.ANIME
        or info.is_hdr
        or is_dark_scene
    ):
        ctx.enable_vb = True
        if info.is_hdr:
            vb_reason = "HDR 宽动态范围码值跨度大，强制开启 variance-boost 防止暗部色带"
        elif is_dark_scene:
            vb_reason = f"暗场占比 {tr.dark_frame_ratio*100:.0f}% / 平均亮度 {tr.yavg_mean:.0f}"
        else:
            vb_reason = f"{ctx.base_config.quality_tier.value}/{ctx.content_type.value} 保护暗部与渐变防色带"
    else:
        ctx.enable_vb = False
        vb_reason = (
            f"亮度充足 (YAVG={tr.yavg_mean:.0f}, 暗帧={tr.dark_frame_ratio*100:.0f}%)，"
            "关闭 variance-boost 同 VMAF 省 ~10% 体积且提速 25%"
        )
    ctx.updates["enable_variance_boost"] = ctx.enable_vb
    ctx.record("variance-boost", "开启 (1)" if ctx.enable_vb else "关闭 (0)", "vcomp_heuristic", "Layer 3", vb_reason)

    # 3c-1. Color / HDR signaling & rotation geometry trace
    if info.is_hdr or info.color_primaries or info.color_transfer or info.color_space or info.color_range:
        color_parts = [p for p in (info.color_primaries, info.color_transfer, info.color_space, info.color_range) if p]
        hdr_extra = []
        if info.mastering_display:
            hdr_extra.append("MDCV")
        if info.content_light:
            hdr_extra.append(f"CLL={info.content_light}")
        color_desc = " / ".join(color_parts) if color_parts else "HDR"
        if hdr_extra:
            color_desc += f" + {', '.join(hdr_extra)}"
        ctx.record(
            "color / HDR",
            color_desc,
            "vcomp_heuristic",
            "Layer 3",
            "完整透传源片色彩空间与 HDR 静态元数据，防止压后发灰或偏色",
        )

    if info.rotation or info.is_anamorphic:
        geom_parts = []
        if info.rotation:
            geom_parts.append(f"旋转={info.rotation}° ({info.display_width}x{info.display_height})")
        if info.is_anamorphic:
            geom_parts.append(f"变形SAR={info.sar}")
        ctx.record(
            "geometry",
            ", ".join(geom_parts),
            "vcomp_heuristic",
            "Layer 3",
            "按旋转后有效显示尺寸规划缩放、黑边与复杂度",
        )

    # 3c-2. Deinterlace protection
    if tr.is_interlaced:
        ctx.updates["deinterlace"] = True
        ctx.record(
            "deinterlace",
            f"bwdif ({tr.interlace_scan_type.upper()})",
            "vcomp_heuristic",
            "Layer 3",
            "检出隔行扫描片源，AV1 不支持隔行编码，前置 bwdif 去隔行防拉丝",
        )
    else:
        ctx.updates["deinterlace"] = False

    # 3c-3. Auto-crop black bars
    if ctx.base_config.auto_crop and tr.detected_crop:
        ctx.updates["crop_filter"] = tr.detected_crop
        ctx.record(
            "crop",
            tr.detected_crop,
            "vcomp_heuristic",
            "Layer 3",
            f"多点 cropdetect 一致检测到 {tr.black_bar_ratio*100:.1f}% 黑边，自动裁切",
        )
    else:
        ctx.updates["crop_filter"] = None
        ctx.record("crop", "不裁切", "vcomp_heuristic", "Layer 3", "无显著黑边（< 5%）或已关闭自动裁切")

    # 3c-4. Screen VFR deduplication / genuine VFR timestamp preservation
    if ctx.content_type == ContentType.SCREEN and tr.duplicate_ratio >= 0.50 and info.duration >= 15.0:
        ctx.updates["screen_vfr"] = True
        ctx.updates["preserve_vfr"] = False
        ctx.updates["scm"] = 1
        ctx.record(
            "screen_vfr / scm",
            "保守阈值 mpdecimate VFR + scm=1",
            "vcomp_heuristic",
            "Layer 3",
            f"重复帧占比 {tr.duplicate_ratio*100:.0f}% ≥ 50%，仅剔除纯静态重复帧并开启屏幕模式",
        )
    else:
        ctx.updates["screen_vfr"] = False
        if info.is_vfr:
            ctx.updates["preserve_vfr"] = True
            ctx.record(
                "vfr",
                "-fps_mode passthrough",
                "vcomp_heuristic",
                "Layer 3",
                f"检测到真实可变帧率源 (avg={info.fps} vs r={info.r_fps} fps)，透传时间戳防音画漂移",
            )
        else:
            ctx.updates["preserve_vfr"] = False

    # 3c-5. Subtitles & chapters preservation notice
    if info.subtitle_streams or info.has_chapters:
        kept = []
        if info.subtitle_streams and ctx.base_config.container == ContainerFormat.MKV:
            kept.append(f"字幕x{len(info.subtitle_streams)} ({','.join(info.subtitle_streams)})")
        if info.has_chapters:
            kept.append("章节")
        if kept:
            ctx.record("streams", "保留 " + " + ".join(kept), "vcomp_heuristic", "Layer 3", "无损复制容器附加轨道")


def _plan_audio(ctx: _PlanContext) -> None:
    """Layer 3d: Channel-aware, silence-aware, anti-upsampling Opus audio planner."""
    info = ctx.info
    if not info.has_audio:
        ctx.updates["audio_mono_voip"] = False
        ctx.record("audio", "无音轨 (-an)", "vcomp_heuristic", "Layer 3", "源视频不包含音频流")
        return

    if ctx.content_type == ContentType.SCREEN:
        ctx.updates["audio_mono_voip"] = True
        ctx.updates["audio_bitrate_kbps"] = 32
        ctx.record("audio", "libopus 32k 单声道 voip", "vcomp_heuristic", "Layer 3", "录屏/网课人声优先，单声道 VOIP 极省空间")
        return

    ctx.updates["audio_mono_voip"] = False

    # Near-empty / digital silence audio stream (e.g. 2-8 kbps AAC silence) -> avoid bloating to 32-64k
    if 0 < info.audio_bitrate_kbps <= 12.0:
        ctx.updates["audio_bitrate_kbps"] = 16
        ctx.record(
            "audio",
            f"libopus 16k 静音/极低码保护 (原 {info.audio_bitrate_kbps:.0f}k {info.audio_codec})",
            "vcomp_heuristic",
            "Layer 3",
            "检测到近似静音极低码音轨，限制在 16k 防止反向膨胀",
        )
        return

    # 1-channel mono sources need ~62.5% of stereo bitrate for identical per-channel perceptual quality
    is_mono_src = info.audio_channels == 1
    target_abr = max(28, round(ctx.base_audio_kbps * 0.625)) if is_mono_src else ctx.base_audio_kbps
    floor_abr = 24 if is_mono_src else 32

    if info.audio_bitrate_kbps > 0:
        capped_abr = max(floor_abr, min(target_abr, int(info.audio_bitrate_kbps)))
    else:
        capped_abr = target_abr

    ctx.updates["audio_bitrate_kbps"] = capped_abr
    ch_label = "单声道" if is_mono_src else "立体声"
    if info.audio_codec == "opus" and 0 < info.audio_bitrate_kbps <= capped_abr + 16:
        audio_desc = f"copy (原片已是 {info.audio_bitrate_kbps:.0f}k Opus)"
    else:
        audio_desc = f"libopus {capped_abr}k {ch_label} (原 {info.audio_bitrate_kbps:.0f}k {info.audio_codec})"

    reason = (
        "单声道源按声道自适应折算码率且严禁升码"
        if is_mono_src
        else "按质量档位分档且严格禁止音频升码"
    )
    ctx.record("audio", audio_desc, "vcomp_heuristic", "Layer 3", reason)


def _plan_rate_and_quality_targets(ctx: _PlanContext) -> None:
    """Layer 3e: Input-quality-aware VMAF target + multi-factor calibrated initial CRF."""
    info, tr = ctx.info, ctx.triage
    bpp = info.bpp

    # Input-quality-aware target relaxation for already heavily compressed low-BPP UGC sources
    # (prevents wasting 20%+ bitrate reproducing prior H.264 macroblocks or aborting at 80% size cap)
    if (
        0 < bpp < 0.036
        and not info.is_hw_bloated
        and ctx.base_config.quality_tier != QualityTier.ARCHIVAL
        and ctx.content_type == ContentType.LIVE
    ):
        relax = 1.2 if bpp < 0.022 else 0.8
        ctx.target_vmaf = round(max(88.0, ctx.target_vmaf - relax), 2)
        ctx.target_xpsnr = round(max(34.5, ctx.target_xpsnr - relax * 0.7), 2)
        ctx.record(
            "source_quality",
            f"低 BPP 源 ({bpp:.4f}) → 目标 VMAF {ctx.target_vmaf}",
            "vcomp_heuristic",
            "Layer 3",
            "源片已高度压缩，适度放宽参考目标避免浪费码率复刻原片压缩伪影",
        )
    elif info.is_hw_bloated and bpp >= 0.12:
        ctx.record(
            "source_quality",
            f"硬编高码源 (Hw=1, BPP={bpp:.3f})",
            "vcomp_heuristic",
            "Layer 3",
            "识别为剪映/硬件高码导出，保持标准画质目标大幅挤出冗余水分",
        )

    # Multi-factor initial CRF calibrated against SVT-AV1 4.x real encodes
    crf_adj = 0
    adj_notes: list[str] = []

    if ctx.chosen_tune == 5:
        crf_adj += ctx.tune5_offset
        if ctx.tune5_offset:
            adj_notes.append(f"tune5+{ctx.tune5_offset}")

    if info.display_width > 0 and info.display_height > 0:
        short_edge = min(info.display_width, info.display_height)
        if short_edge <= 400:
            crf_adj += 5
            adj_notes.append("≤400p+5")
        elif short_edge <= 600:
            crf_adj += 3
            adj_notes.append("≤600p+3")
        elif short_edge <= 800:
            crf_adj += 2
            adj_notes.append("≤800p+2")
        elif short_edge >= 1440:
            crf_adj -= 2
            adj_notes.append("≥1440p-2")

    if info.fps >= 50.0 and ctx.content_type == ContentType.LIVE:
        crf_adj += 2
        adj_notes.append("高帧率+2")

    if ctx.content_type == ContentType.LIVE and bpp > 0:
        if bpp < 0.025:
            crf_adj += 5
            adj_notes.append("极低BPP+5")
        elif bpp < 0.045:
            crf_adj += 2
            adj_notes.append("低BPP+2")

    # Content & spatial-temporal masking adjustments
    if tr.detected_content == "screen":
        crf_adj += 2
        adj_notes.append("录屏+2")
    elif tr.detected_content == "low_motion" and tr.spatial_energy < 10.0:
        crf_adj += 3
        adj_notes.append("低动态+3")
    elif ctx.content_type == ContentType.LIVE:
        if tr.flat_ratio >= 0.75 and tr.ydif_median >= 15.0:
            # Smooth/flat regions moving fast lack texture masking and smear easily
            crf_adj -= 5
            adj_notes.append("高动平滑区-5")
        elif tr.flat_ratio >= 0.60 and 0 < tr.spatial_energy < 3.5:
            crf_adj -= 2
            adj_notes.append("低纹理平滑-2")
        elif tr.spatial_energy >= 12.0 and 0 < tr.flat_ratio < 0.35:
            # Busy texture provides strong spatial masking
            crf_adj += 2
            adj_notes.append("高纹理掩蔽+2")
        elif tr.ydif_median > 24.0 and tr.spatial_energy < 8.0:
            crf_adj -= 2
            adj_notes.append("剧烈运动-2")

    if ctx.enable_vb:
        crf_adj += 2
        adj_notes.append("VB补偿+2")

    heuristic_crf = max(18, min(50, ctx.base_crf + crf_adj))
    ctx.updates["crf"] = heuristic_crf
    note_str = ", ".join(adj_notes) if adj_notes else "基准直出"
    ctx.record(
        "initial_crf",
        f"CRF {heuristic_crf} (基准 {ctx.base_crf}: {note_str})",
        "vcomp_heuristic",
        "Layer 3",
        "融合 tune 偏移、显示分辨率、帧率、源 BPP 与空间纹理掩蔽标定起手 CRF",
    )

    # Match search_metric to tune=5 (XPSNR penalizes USM pre-filter; VMAF matches tune=5)
    if ctx.chosen_tune == 5 and "search_metric" not in ctx.overrides:
        ctx.updates["search_metric"] = "vmaf"


def _compute_gpf(info: VideoInfo) -> float:
    """Compute total Giga-Pixel-Frames (width * height * fps * duration / 1e9) as encoding workload."""
    if info.pixels <= 0 or info.fps <= 0 or info.duration <= 0:
        return 0.0
    return (info.pixels * info.fps * info.duration) / 1e9


def _select_stratified_timestamps(
    segment_stats: list[SegmentStat],
    count: int,
    duration: float,
    seg_sec: float,
) -> list[float]:
    """Select complexity-stratified timestamps (calm + median + high-motion + darkest) from triage anchors."""
    if count <= 0 or len(segment_stats) < count:
        return []

    by_motion = sorted(segment_stats, key=lambda s: s.ydif_mean)
    n = len(by_motion)
    if count == 1:
        chosen = [by_motion[n // 2]]
    else:
        idxs = sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})
        # Top up if rounding caused fewer than count distinct indices
        cursor = 0
        while len(idxs) < count and cursor < n:
            if cursor not in idxs:
                idxs.append(cursor)
            cursor += 1
        idxs.sort()
        chosen = [by_motion[i] for i in idxs[:count]]

    # Dark-scene guardrail: ensure the darkest anchor (YAVG < 85) is always represented in >=3 samples
    dark_candidates = [s for s in segment_stats if s.yavg_mean < 85.0]
    if dark_candidates and count >= 3:
        darkest = min(dark_candidates, key=lambda s: s.yavg_mean)
        if darkest not in chosen:
            # Replace an interior slot (preserve calmest chosen[0] and busiest chosen[-1])
            chosen[count // 2] = darkest

    max_ss = max(0.0, duration - seg_sec) if duration > 0 else 0.0
    clamped = sorted({round(min(max(0.0, s.timestamp), max_ss), 2) for s in chosen})
    return clamped if len(clamped) == count else []


def _route_paradigm(ctx: _PlanContext) -> tuple[Paradigm, str, SearchBudget | None]:
    """Step 4: Workload (GPF) + duration-scaled + complexity-stratified Paradigm A/B router.

    Note: Av1an (Paradigm C) is intentionally reserved for explicit manual `--mode ultimate`.
    """
    info, tr = ctx.info, ctx.triage
    eff_metric = str(ctx.updates.get("search_metric", ctx.base_config.search_metric))
    target_val = ctx.target_vmaf if eff_metric == "vmaf" else ctx.target_xpsnr
    heuristic_crf = int(ctx.updates.get("crf", ctx.base_config.crf))
    gpf = _compute_gpf(info)

    if "crf" in ctx.overrides:
        return (
            "A_heuristic",
            f"用户显式锁定 --crf {ctx.base_config.crf}，跳过抽样搜索直接压制",
            None,
        )

    if info.duration < 20.0:
        return (
            "A_heuristic",
            f"极短片 ({info.duration:.0f}s < 20s) 走范式 A：采用多维标定规则直接锁定 CRF {heuristic_crf}",
            None,
        )

    if gpf > 0.0 and gpf < 0.8 and info.size_mb < 8.0:
        return (
            "A_heuristic",
            (
                f"极轻算力小片 ({gpf:.2f} GPF, {info.size_mb:.1f} MB) 走范式 A："
                f"直接正片压制比试压更快，采用标定 CRF {heuristic_crf}"
            ),
            None,
        )

    high_variance = (
        tr.scene_cuts_per_min >= 12.0
        or tr.ydif_median >= 22.0
        or (tr.ydif_median > 0 and tr.ydif_max > max(35.0, tr.ydif_median * 3.5))
    )

    # Duration-scaled sampling ladder (long videos use 6-8s windows to match 10s GOP steady-state)
    if info.duration < 180.0:  # 20s - 3 min
        samples = 3 if (high_variance and info.duration >= 40.0) else 2
        seg_sec = 4.0
        max_rounds = 3
        probe_preset = 6 if gpf >= 12.0 else 8
        tier_label = "短片精细寻优" if probe_preset == 6 else "短片快速代理寻优"
    elif info.duration < 900.0:  # 3 - 15 min
        samples = 5 if high_variance else 4
        seg_sec = 6.0
        max_rounds = 4
        probe_preset = 7
        tier_label = "中片标准寻优"
    elif info.duration < 2700.0:  # 15 - 45 min
        samples = 7 if high_variance else 6
        seg_sec = 7.0
        max_rounds = 4
        probe_preset = 7
        tier_label = "长片宽覆盖寻优"
    else:  # > 45 min (1 - 2.5h+)
        samples = 8
        seg_sec = 8.0
        max_rounds = 4
        probe_preset = 7
        tier_label = "超长片全周期寻优"

    stratified_ts = _select_stratified_timestamps(tr.segment_stats, samples, info.duration, seg_sec)
    strategy: Literal["stratified", "uniform"] = "stratified" if stratified_ts else "uniform"
    budget = SearchBudget(
        sample_count=samples,
        sample_seconds=seg_sec,
        probe_preset=probe_preset,
        max_rounds=max_rounds,
        timestamps=stratified_ts,
        strategy=strategy,
    )

    total_sample_sec = int(samples * seg_sec)
    strat_note = "体检分层选点" if strategy == "stratified" else "等距分布抽样"
    dur_str = f"{info.duration/60:.1f} 分钟" if info.duration >= 180.0 else f"{info.duration:.0f}s"
    gpf_note = f", {gpf:.1f} GPF" if gpf > 0 else ""
    reason = (
        f"{tier_label} ({dur_str}{gpf_note}) 走范式 B（{strat_note}）："
        f"{samples}×{seg_sec:.0f}s (共 {total_sample_sec}s) + Preset {probe_preset} + "
        f"Logit-Secant 最多 {max_rounds} 步锁死 {eff_metric.upper()} ≥ {target_val}"
    )
    return "B_sample_search", reason, budget


def _apply_layer4_user_overrides(ctx: _PlanContext) -> None:
    """Layer 4: Explicit user CLI / UI overrides always hold highest precedence."""
    override_keys = [
        "crf",
        "preset",
        "tune",
        "audio_bitrate_kbps",
        "film_grain",
        "film_grain_denoise",
        "scm",
    ]
    for key in override_keys:
        if key in ctx.overrides:
            val = getattr(ctx.base_config, key)
            ctx.updates[key] = val
            ctx.record(
                knob=key,
                value=str(val),
                owner="user_override",
                layer="Layer 4",
                reason="用户显式传入参数，覆盖自动决策",
            )


def build_adaptive_plan(
    info: VideoInfo,
    triage: TriageReport,
    base_config: VcompConfig,
    user_overrides: set[str] | None = None,
    system_ram_gb: float | None = None,
) -> AdaptivePlan:
    """Build a 4-layer adaptive encoding plan + paradigm route with full DecisionTrace."""
    ctx = _PlanContext(
        info=info,
        triage=triage,
        base_config=base_config,
        overrides=user_overrides or set(),
        ram_gb=system_ram_gb if system_ram_gb is not None else detect_system_ram_gb(),
    )

    _apply_layer1_pareto_defaults(ctx)
    _apply_layer2_tier_profile(ctx)
    _plan_psychovisual_and_integrity(ctx)
    _plan_audio(ctx)
    _plan_rate_and_quality_targets(ctx)
    paradigm, paradigm_reason, search_budget = _route_paradigm(ctx)
    _apply_layer4_user_overrides(ctx)

    effective_cfg = base_config.model_copy(update=ctx.updates)
    return AdaptivePlan(
        paradigm=paradigm,
        paradigm_reason=paradigm_reason,
        target_vmaf=ctx.target_vmaf,
        target_xpsnr=ctx.target_xpsnr,
        recommended_samples=search_budget.sample_count if search_budget else None,
        search_budget=search_budget,
        effective_config=effective_cfg,
        traces=ctx.traces,
    )
