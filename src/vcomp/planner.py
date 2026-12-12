"""Steps 3 & 4: 4-Layer Parameter Planner with DecisionTrace + Paradigm Router."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vcomp.config import ContentType, QualityTier, VcompConfig
from vcomp.probe import VideoInfo
from vcomp.triage import TriageReport

DecisionOwner = Literal["encoder_native", "vcomp_table", "vcomp_heuristic", "user_override"]
Paradigm = Literal["A_heuristic", "B_sample_search", "C_av1an"]


class DecisionEntry(BaseModel):
    """Explainable trace record for a single locked parameter."""

    knob: str
    value: str
    owner: DecisionOwner
    layer: str
    reason: str


class AdaptivePlan(BaseModel):
    """Complete Step 3 & 4 output ready for Step 5 search or Step 6 encode."""

    paradigm: Paradigm
    paradigm_reason: str
    target_vmaf: float
    target_xpsnr: float
    effective_config: VcompConfig
    traces: list[DecisionEntry]


# Layer 2 declarative quality tier table
QUALITY_TIER_TABLE: dict[QualityTier, dict[str, float | int]] = {
    QualityTier.ARCHIVAL: {
        "base_crf": 26,
        "preset": 4,
        "audio_kbps": 128,
        "target_vmaf": 95.0,
        "target_xpsnr": 41.0,
    },
    QualityTier.BALANCED: {
        "base_crf": 34,
        "preset": 4,
        "audio_kbps": 64,
        "target_vmaf": 93.5,
        "target_xpsnr": 39.5,
    },
    QualityTier.COMPACT: {
        "base_crf": 38,
        "preset": 4,
        "audio_kbps": 64,
        "target_vmaf": 92.0,
        "target_xpsnr": 37.5,
    },
    QualityTier.EXTREME: {
        "base_crf": 42,
        "preset": 5,
        "audio_kbps": 48,
        "target_vmaf": 89.5,
        "target_xpsnr": 35.5,
    },
}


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


def build_adaptive_plan(
    info: VideoInfo,
    triage: TriageReport,
    base_config: VcompConfig,
    user_overrides: set[str] | None = None,
    system_ram_gb: float | None = None,
) -> AdaptivePlan:
    """Build a 4-layer adaptive encoding plan + paradigm route with full DecisionTrace."""
    overrides = user_overrides or set()
    ram_gb = system_ram_gb if system_ram_gb is not None else detect_system_ram_gb()
    traces: list[DecisionEntry] = []

    tier_spec = QUALITY_TIER_TABLE[base_config.quality_tier]
    updates: dict[str, object] = {}

    # ── Layer 1: SVT-AV1 4.x built-in self-adaptive + QM/TF Pareto defaults ──
    updates["scm"] = 2
    updates["enable_qm"] = True
    updates["tf_strength"] = 2
    traces.append(
        DecisionEntry(
            knob="scm / aq-mode / qm / tf",
            value="scm=2, aq-mode=2, qm-min=2/4, tf-strength=2, 32帧金字塔",
            owner="encoder_native",
            layer="Layer 1",
            reason="开启自适应量化矩阵(QM)与轻度时域滤波(TF=2)，保持闭合GOP 32帧金字塔零耗时白捡压缩率",
        )
    )

    # ── Layer 2: Declarative profile table ──
    base_crf = int(tier_spec["base_crf"])
    base_preset = int(tier_spec["preset"])
    base_audio_kbps = int(tier_spec["audio_kbps"])
    target_vmaf = float(tier_spec["target_vmaf"])
    target_xpsnr = float(tier_spec["target_xpsnr"])

    # Map detected content to ContentType unless user forced content_type
    if "content_type" in overrides:
        content_type = base_config.content_type
        traces.append(
            DecisionEntry(
                knob="content_type",
                value=content_type.value,
                owner="user_override",
                layer="Layer 4",
                reason="用户显式指定片源类型",
            )
        )
    else:
        content_type = (
            ContentType.SCREEN
            if triage.detected_content == "screen"
            else ContentType.LIVE
        )
        updates["content_type"] = content_type
        traces.append(
            DecisionEntry(
                knob="content_type",
                value=f"{content_type.value} (体检: {triage.detected_content})",
                owner="vcomp_table",
                layer="Layer 2",
                reason=f"YDIF中位={triage.ydif_median}, 重复帧={triage.duplicate_ratio*100:.0f}%",
            )
        )

    # Select SVT-AV1 tune: archival/anime/screen stay faithful VQ (tune=0);
    # daily/compact/extreme live-action use tune=5 (VMAF, ~28% smaller at iso-VMAF).
    if "tune" in overrides:
        chosen_tune = base_config.tune
    elif base_config.quality_tier == QualityTier.ARCHIVAL or content_type in (
        ContentType.ANIME,
        ContentType.SCREEN,
    ):
        chosen_tune = 0
    else:
        chosen_tune = 5

    updates["preset"] = base_preset
    updates["tune"] = chosen_tune
    tune_desc = (
        "tune=5 (VMAF 感知锐化省流，同 VMAF 省 ~28%)"
        if chosen_tune == 5
        else "tune=0 (VQ 原味保真，零锐化预处理)"
    )
    traces.append(
        DecisionEntry(
            knob="pix_fmt / tune / preset",
            value=f"yuv420p10le, {tune_desc}, preset={base_preset}",
            owner="vcomp_table",
            layer="Layer 2",
            reason=f"档位 {base_config.quality_tier.value} 策略表（10-bit 防色带省 5-12%）",
        )
    )

    # ── Layer 3: Bounded heuristic modifiers ──
    # 3a. Wavelet-MAD noise sigma -> film-grain & film-grain-denoise (calibrated by ablation)
    if content_type in (ContentType.ANIME, ContentType.SCREEN):
        fg, fg_denoise = 0, 0
        fg_reason = f"{content_type.value} 片源关闭颗粒合成保护锐利线条/文字"
    elif triage.noise_sigma < 4.0:
        fg, fg_denoise = 0, 0
        fg_reason = (
            f"实测 Wavelet-MAD σ={triage.noise_sigma:.2f} < 4.0"
            "（现代干净数码源，关闭 FGS 同 VMAF 省 ~6% 且提速 ~44%）"
        )
    elif triage.noise_sigma <= 7.0:
        fg, fg_denoise = 6, 1
        fg_reason = f"实测 Wavelet-MAD σ={triage.noise_sigma:.2f}（中度颗粒，轻度 FGS + 滤噪）"
    else:
        fg, fg_denoise = 12, 1
        fg_reason = f"实测 Wavelet-MAD σ={triage.noise_sigma:.2f} > 7.0（高噪/胶片源，启用 FGS 降噪省 15-30%）"

    updates["film_grain"] = fg
    updates["film_grain_denoise"] = fg_denoise
    traces.append(
        DecisionEntry(
            knob="film-grain / denoise",
            value=f"film-grain={fg}, denoise={fg_denoise}",
            owner="vcomp_heuristic",
            layer="Layer 3",
            reason=fg_reason,
        )
    )

    # 3a-2. Data-driven variance-boost: enable for archival, anime, HDR, or dark/low-light scenes
    is_dark_scene = triage.dark_frame_ratio >= 0.30 or triage.yavg_mean < 85.0
    if (
        base_config.quality_tier == QualityTier.ARCHIVAL
        or content_type == ContentType.ANIME
        or info.is_hdr
        or is_dark_scene
    ):
        enable_vb = True
        if info.is_hdr:
            vb_reason = "HDR 宽动态范围码值跨度大，强制开启 variance-boost 防止暗部色带"
        elif is_dark_scene:
            vb_reason = f"暗场占比 {triage.dark_frame_ratio*100:.0f}% / 平均亮度 {triage.yavg_mean:.0f}"
        else:
            vb_reason = f"{base_config.quality_tier.value}/{content_type.value} 保护暗部与渐变防色带"
    else:
        enable_vb = False
        vb_reason = (
            f"亮度充足 (YAVG={triage.yavg_mean:.0f}, 暗帧={triage.dark_frame_ratio*100:.0f}%)，"
            "关闭 variance-boost 同 VMAF 省 ~10% 体积且提速 25%"
        )
    updates["enable_variance_boost"] = enable_vb
    traces.append(
        DecisionEntry(
            knob="variance-boost",
            value="开启 (1)" if enable_vb else "关闭 (0)",
            owner="vcomp_heuristic",
            layer="Layer 3",
            reason=vb_reason,
        )
    )

    # 3a-3. Color / HDR metadata passthrough trace
    if info.is_hdr or info.color_primaries or info.color_transfer or info.color_space or info.color_range:
        color_parts = [
            p
            for p in (
                info.color_primaries,
                info.color_transfer,
                info.color_space,
                info.color_range,
            )
            if p
        ]
        hdr_extra = []
        if info.mastering_display:
            hdr_extra.append("MDCV")
        if info.content_light:
            hdr_extra.append(f"CLL={info.content_light}")
        color_desc = " / ".join(color_parts) if color_parts else "HDR"
        if hdr_extra:
            color_desc += f" + {', '.join(hdr_extra)}"
        traces.append(
            DecisionEntry(
                knob="color / HDR",
                value=color_desc,
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="完整透传源片色彩空间与 HDR 静态元数据，防止压后发灰或偏色",
            )
        )

    # 3a-4. Interlacing protection (AV1 only supports progressive frames)
    if triage.is_interlaced:
        updates["deinterlace"] = True
        traces.append(
            DecisionEntry(
                knob="deinterlace",
                value=f"bwdif ({triage.interlace_scan_type.upper()})",
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="检出隔行扫描片源，AV1 不支持隔行编码，前置 bwdif 去隔行防拉丝",
            )
        )
    else:
        updates["deinterlace"] = False

    # 3b. Auto-crop black bars
    if base_config.auto_crop and triage.detected_crop:
        updates["crop_filter"] = triage.detected_crop
        traces.append(
            DecisionEntry(
                knob="crop",
                value=triage.detected_crop,
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason=f"多点 cropdetect 一致检测到 {triage.black_bar_ratio*100:.1f}% 黑边，自动裁切",
            )
        )
    else:
        updates["crop_filter"] = None
        traces.append(
            DecisionEntry(
                knob="crop",
                value="不裁切",
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="无显著黑边（< 5%）或已关闭自动裁切",
            )
        )

    # 3c. Screen VFR deduplication / source VFR timestamp preservation
    if content_type == ContentType.SCREEN and triage.duplicate_ratio >= 0.50:
        updates["screen_vfr"] = True
        updates["preserve_vfr"] = False
        updates["scm"] = 1
        traces.append(
            DecisionEntry(
                knob="screen_vfr / scm",
                value="mpdecimate VFR + scm=1",
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason=f"重复帧占比 {triage.duplicate_ratio*100:.0f}% ≥ 50%，启用 VFR 抽帧与屏幕模式",
            )
        )
    else:
        updates["screen_vfr"] = False
        if info.is_vfr:
            updates["preserve_vfr"] = True
            traces.append(
                DecisionEntry(
                    knob="vfr",
                    value="-fps_mode passthrough",
                    owner="vcomp_heuristic",
                    layer="Layer 3",
                    reason=f"检测到可变帧率源 (avg={info.fps} vs r={info.r_fps} fps)，透传时间戳防音画漂移",
                )
            )
        else:
            updates["preserve_vfr"] = False

    # 3d. Audio tier & anti-upsampling guardrail
    if not info.has_audio:
        updates["audio_mono_voip"] = False
        traces.append(
            DecisionEntry(
                knob="audio",
                value="无音轨 (-an)",
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="源视频不包含音频流",
            )
        )
    elif content_type == ContentType.SCREEN:
        updates["audio_mono_voip"] = True
        updates["audio_bitrate_kbps"] = 32
        traces.append(
            DecisionEntry(
                knob="audio",
                value="libopus 32k 单声道 voip",
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="录屏/网课人声优先，单声道 VOIP 极省空间",
            )
        )
    else:
        updates["audio_mono_voip"] = False
        # Never upsample audio above source bitrate
        if info.audio_bitrate_kbps > 0:
            capped_abr = max(32, min(base_audio_kbps, int(info.audio_bitrate_kbps)))
        else:
            capped_abr = base_audio_kbps
        updates["audio_bitrate_kbps"] = capped_abr
        if info.audio_codec == "opus" and info.audio_bitrate_kbps <= capped_abr + 16:
            audio_desc = f"copy (原片已是 {info.audio_bitrate_kbps:.0f}k Opus)"
        else:
            audio_desc = f"libopus {capped_abr}k 立体声 (原 {info.audio_bitrate_kbps:.0f}k {info.audio_codec})"
        traces.append(
            DecisionEntry(
                knob="audio",
                value=audio_desc,
                owner="vcomp_heuristic",
                layer="Layer 3",
                reason="按质量档位分档且严格禁止音频升码",
            )
        )

    # 3e. Resolution-aware + content-aware initial CRF estimate (using display dimensions)
    crf_adj = 0
    if info.display_width > 0 and info.display_height > 0:
        short_edge = min(info.display_width, info.display_height)
        if short_edge <= 600:
            crf_adj += 4
        elif short_edge <= 800:
            crf_adj += 2
        elif short_edge >= 1440:
            crf_adj -= 2

    if triage.detected_content == "low_motion":
        crf_adj += 4
    elif triage.detected_content == "screen":
        crf_adj += 6
    elif triage.ydif_median > 20.0:
        crf_adj -= 2

    if enable_vb:
        crf_adj += 2

    heuristic_crf = max(18, min(50, base_crf + crf_adj))
    updates["crf"] = heuristic_crf

    # Match search_metric to tune=5 (XPSNR penalizes USM pre-filter; VMAF matches tune=5)
    effective_metric = base_config.search_metric
    if chosen_tune == 5 and "search_metric" not in overrides:
        effective_metric = "vmaf"
        updates["search_metric"] = "vmaf"

    # ── Step 4: Paradigm routing ──
    if "crf" in overrides:
        paradigm: Paradigm = "A_heuristic"
        paradigm_reason = f"用户显式锁定 --crf {base_config.crf}，跳过抽样搜索直接压制"
    elif info.duration < 30.0:
        paradigm = "A_heuristic"
        paradigm_reason = (
            f"极短片 ({info.duration:.0f}s < 30s) 走范式 A：直接采用分辨率感知规则 CRF {heuristic_crf}"
        )
    elif info.duration < 300.0:
        paradigm = "B_sample_search"
        paradigm_reason = (
            f"短片 ({info.duration:.0f}s) 走范式 B 快速代理寻优："
            f"2×3s 抽样 + Preset 8 + Logit-Secant 3 步锁死 {effective_metric.upper()} ≥ {target_vmaf if effective_metric == 'vmaf' else target_xpsnr}（约 12s）"
        )
    else:
        paradigm = "B_sample_search"
        ram_note = f"，本机 {ram_gb:.0f} GB 内存单进程低开销" if ram_gb else ""
        paradigm_reason = (
            f"中长片 ({info.duration/60:.1f} 分钟 ≥ 5 分钟{ram_note}) 走范式 B："
            f"3×5s 抽样闭环 Logit-Secant 搜 CRF (目标 {effective_metric.upper()})"
        )

    # ── Layer 4: Explicit user CLI overrides always win ──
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
        if key in overrides:
            val = getattr(base_config, key)
            updates[key] = val
            traces.append(
                DecisionEntry(
                    knob=key,
                    value=str(val),
                    owner="user_override",
                    layer="Layer 4",
                    reason="用户显式传入参数，覆盖自动决策",
                )
            )

    effective_cfg = base_config.model_copy(update=updates)
    return AdaptivePlan(
        paradigm=paradigm,
        paradigm_reason=paradigm_reason,
        target_vmaf=target_vmaf,
        target_xpsnr=target_xpsnr,
        effective_config=effective_cfg,
        traces=traces,
    )
