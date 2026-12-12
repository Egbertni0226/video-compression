"""Configuration models and TOML persistence for vcomp."""

from __future__ import annotations

import os
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class CompressionMode(StrEnum):
    """Selectable AV1 compression modes."""

    AUTO = "auto"  # 7-step content-adaptive engine (triage -> 4-layer planner -> route -> search)
    PRACTICAL = "practical"  # Daily practical: FFmpeg SVT-AV1 10-bit CRF
    ULTIMATE = "ultimate"  # Ultimate ceiling: Av1an per-shot target quality (VMAF)


class QualityTier(StrEnum):
    """High-level quality vs. space trade-off tier for auto mode."""

    ARCHIVAL = "archival"  # Visually lossless archival (VMAF ~95 / XPSNR ~41 dB)
    BALANCED = "balanced"  # Daily sweet spot (VMAF ~94 / XPSNR ~39.5 dB)
    COMPACT = "compact"  # Space-saver (VMAF ~92 / XPSNR ~37.5 dB)
    EXTREME = "extreme"  # Maximum space reduction (VMAF ~89 / XPSNR ~35.5 dB)


class ContainerFormat(StrEnum):
    """Output container format."""

    MKV = "mkv"
    MP4 = "mp4"


class ContentType(StrEnum):
    """Source content type for encoder psychovisual tuning."""

    LIVE = "live"  # Real-world footage / film
    ANIME = "anime"  # 2D animation (no FGS, clean gradients)
    SCREEN = "screen"  # Screen recording / slides (screen content mode, optional VFR)


class VcompConfig(BaseModel):
    """User-configurable settings for video compression."""

    mode: CompressionMode = Field(
        default=CompressionMode.AUTO,
        description="Compression mode: auto (content-adaptive), practical (FFmpeg SVT-AV1), or ultimate (Av1an)",
    )
    quality_tier: QualityTier = Field(
        default=QualityTier.BALANCED,
        description="Quality tier for auto mode: archival, balanced, compact, or extreme",
    )
    container: ContainerFormat = Field(
        default=ContainerFormat.MP4,
        description="Output container format: mp4 or mkv",
    )
    content_type: ContentType = Field(
        default=ContentType.LIVE,
        description="Source content type: live, anime, or screen",
    )

    # Practical / auto mode (FFmpeg SVT-AV1) tuning
    crf: int = Field(default=28, ge=10, le=55, description="SVT-AV1 CRF value")
    preset: int = Field(default=4, ge=0, le=12, description="SVT-AV1 preset (lower = slower/smaller)")

    # Auto mode closed-loop sample search
    search_metric: Literal["xpsnr", "vmaf"] = Field(
        default="xpsnr",
        description="Perceptual metric for Paradigm B sample CRF search: xpsnr (fast) or vmaf",
    )
    max_encoded_percent: float = Field(
        default=80.0,
        ge=10.0,
        le=99.0,
        description="Guardrail: abort sample search if predicted size exceeds this % of source",
    )
    auto_crop: bool = Field(
        default=True,
        description="Automatically crop detected black bars (>= 5% frame area) in auto mode",
    )

    # Ultimate mode (Av1an) tuning
    target_vmaf: float = Field(
        default=95.0,
        ge=80.0,
        le=99.0,
        description="Target VMAF score per shot in ultimate mode",
    )
    av1an_workers: int = Field(
        default=0,
        ge=0,
        le=64,
        description="Number of Av1an workers (0 = auto based on CPU cores & RAM)",
    )
    av1an_chunk_method: str = Field(
        default="hybrid",
        description="Av1an chunk method: hybrid (FFmpeg-based, zero VS plugin setup) or lsmash/bestsource",
    )

    # Psychovisual, filter & audio tuning
    film_grain: int = Field(
        default=0,
        ge=0,
        le=50,
        description="SVT-AV1 film-grain level (0 = off; auto mode derives from Wavelet-MAD sigma)",
    )
    film_grain_denoise: int = Field(
        default=0,
        ge=0,
        le=1,
        description="SVT-AV1 internal FGS denoiser (0 = off, 1 = denoise before encoding)",
    )
    enable_variance_boost: bool = Field(
        default=False,
        description="Enable SVT-AV1 variance boost to protect dark/low-light/anime regions",
    )
    tune: int = Field(
        default=0,
        ge=0,
        le=5,
        description="SVT-AV1 tune mode (0=VQ faithful, 5=VMAF perceptual sharp/compact)",
    )
    enable_qm: bool = Field(
        default=True,
        description="Enable SVT-AV1 adaptive quantization matrices (qm-min=2, chroma-qm-min=4)",
    )
    tf_strength: int = Field(
        default=2,
        ge=0,
        le=4,
        description="Temporal filtering strength (2=balanced detail+compression, 3=encoder default)",
    )
    scm: int = Field(
        default=2,
        ge=0,
        le=3,
        description="SVT-AV1 screen content mode (0=off, 1=on, 2=content-adaptive, 3=anti-alias aware)",
    )
    crop_filter: str | None = Field(
        default=None,
        description="Optional FFmpeg crop expression (e.g. '1920:800:0:140')",
    )
    max_resolution: Literal["orig", "1080", "720", "540"] = Field(
        default="orig",
        description="Maximum short-edge resolution cap without upscaling: orig, 1080, 720, 540",
    )
    max_fps: Literal["orig", "60", "30"] = Field(
        default="orig",
        description="Maximum frame rate cap without upsampling: orig, 60, 30",
    )
    audio_bitrate_kbps: int = Field(
        default=96,
        ge=0,
        le=320,
        description="Opus audio target bitrate in kbps (0 = mute / strip audio)",
    )
    audio_mono_voip: bool = Field(
        default=False,
        description="Encode audio as mono Opus VOIP (24-32k) for pure speech/screen recordings",
    )
    screen_vfr: bool = Field(
        default=False,
        description="Drop duplicate frames with mpdecimate VFR when content_type is screen",
    )
    deinterlace: bool = Field(
        default=False,
        description="Apply bwdif deinterlacing before encoding interlaced sources",
    )
    preserve_vfr: bool = Field(
        default=False,
        description="Preserve source VFR timestamps via -fps_mode passthrough",
    )

    # Workflow / safety options
    output_dir: str | None = Field(
        default=None,
        description="Output directory (None = create '<source_dir>/compressed' next to input)",
    )
    replace_original: bool = Field(
        default=False,
        description="Replace original file in-place after verification succeeds",
    )
    verify_vmaf: bool = Field(
        default=False,
        description="Compute full VMAF score after encoding to verify visual quality",
    )
    force: bool = Field(
        default=False,
        description="Force re-encoding even if source is already low-bitrate AV1/HEVC",
    )
    keep_temp: bool = Field(
        default=False,
        description="Keep Av1an temporary working directory after completion",
    )
    batch_concurrency: int = Field(
        default=0,
        ge=0,
        le=4,
        description="Concurrent videos in batch queue (0 = auto based on RAM & CPU)",
    )

    def resolved_workers(self, ram_gb: float | None = None, pixels: int = 0) -> int:
        """Compute safe Av1an worker count from CPU cores, system RAM, and resolution."""
        if self.av1an_workers > 0:
            return self.av1an_workers
        cpu_count = os.cpu_count() or 4
        by_cpu = max(2, min(8, cpu_count // 2))
        if ram_gb is None:
            return min(4, by_cpu)
        per_worker_gb = 6.0 if pixels > 2_500_000 else (2.5 if pixels > 1_000_000 else 1.5)
        reserve_gb = max(3.0, ram_gb * 0.25)
        by_ram = max(1, int((ram_gb - reserve_gb) // per_worker_gb))
        return max(1, min(by_cpu, by_ram))

    def resolved_probe_parallelism(self, ram_gb: float | None = None, pixels: int = 0) -> int:
        """Compute parallel sample probe count during Paradigm B CRF search."""
        if ram_gb is None or ram_gb < 14.0:
            return 1
        if ram_gb >= 24.0:
            return 2 if pixels > 2_500_000 else 3
        return 1 if pixels > 2_500_000 else 2

    def resolved_batch_concurrency(self, ram_gb: float | None = None) -> int:
        """Compute concurrent video jobs in Web batch queue (0 = auto)."""
        if self.batch_concurrency > 0:
            return self.batch_concurrency
        if self.mode == CompressionMode.ULTIMATE:
            return 1
        cpu_count = os.cpu_count() or 4
        if ram_gb is not None and ram_gb >= 24.0 and cpu_count >= 12:
            return 2
        return 1


DEFAULT_CONFIG_FILENAME = "vcomp.toml"


def get_default_config_path() -> Path:
    """Return local project vcomp.toml if present, otherwise ~/.config/vcomp/config.toml."""
    local_cfg = Path.cwd() / DEFAULT_CONFIG_FILENAME
    if local_cfg.exists():
        return local_cfg
    return Path.home() / ".config" / "vcomp" / "config.toml"


def load_config(path: Path | None = None) -> VcompConfig:
    """Load VcompConfig from TOML file if it exists, else return defaults."""
    cfg_path = path or get_default_config_path()
    if not cfg_path.exists():
        return VcompConfig()
    with cfg_path.open("rb") as f:
        data = tomllib.load(f)
    return VcompConfig.model_validate(data)


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, StrEnum):
        return f'"{value.value}"'
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, (int, float)):
        return str(value)
    raise TypeError(f"Unsupported TOML value type: {type(value)}")


def save_config(config: VcompConfig, path: Path | None = None) -> Path:
    """Persist VcompConfig to a clean TOML file."""
    cfg_path = path or (Path.cwd() / DEFAULT_CONFIG_FILENAME)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# vcomp default configuration", ""]
    for key, value in config.model_dump().items():
        if value is None:
            lines.append(f"# {key} = ")
        else:
            lines.append(f"{key} = {_format_toml_value(value)}")
    lines.append("")
    cfg_path.write_text("\n".join(lines), encoding="utf-8")
    return cfg_path
