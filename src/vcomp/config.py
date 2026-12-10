"""Configuration models and TOML persistence for vcomp."""

from __future__ import annotations

import os
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class CompressionMode(StrEnum):
    """Two selectable Option-1 AV1 compression modes."""

    PRACTICAL = "practical"  # Daily practical: FFmpeg SVT-AV1 10-bit CRF
    ULTIMATE = "ultimate"  # Ultimate ceiling: Av1an per-shot target quality (VMAF)


class ContainerFormat(StrEnum):
    """Output container format."""

    MKV = "mkv"
    MP4 = "mp4"


class ContentType(StrEnum):
    """Source content type for encoder psychovisual tuning."""

    LIVE = "live"  # Real-world footage / film (light FGS grain preservation)
    ANIME = "anime"  # 2D animation (no FGS, clean gradients)
    SCREEN = "screen"  # Screen recording / slides (screen content mode, optional VFR)


class VcompConfig(BaseModel):
    """User-configurable settings for video compression."""

    mode: CompressionMode = Field(
        default=CompressionMode.PRACTICAL,
        description="Compression mode: practical (FFmpeg SVT-AV1) or ultimate (Av1an VMAF target quality)",
    )
    container: ContainerFormat = Field(
        default=ContainerFormat.MP4,
        description="Output container format: mp4 or mkv",
    )
    content_type: ContentType = Field(
        default=ContentType.LIVE,
        description="Source content type: live, anime, or screen",
    )

    # Practical mode (FFmpeg SVT-AV1) tuning
    crf: int = Field(default=22, ge=10, le=50, description="SVT-AV1 CRF value for practical mode")
    preset: int = Field(default=4, ge=0, le=12, description="SVT-AV1 preset (lower = slower/smaller)")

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
        description="Number of Av1an workers (0 = auto based on CPU cores)",
    )
    av1an_chunk_method: str = Field(
        default="hybrid",
        description="Av1an chunk method: hybrid (FFmpeg-based, zero VS plugin setup) or lsmash/bestsource",
    )

    # Psychovisual / audio tuning
    film_grain: int = Field(
        default=10,
        ge=0,
        le=50,
        description="SVT-AV1 film-grain level for live content (ignored for anime/screen)",
    )
    audio_bitrate_kbps: int = Field(
        default=128,
        ge=32,
        le=320,
        description="Opus audio target bitrate in kbps",
    )
    screen_vfr: bool = Field(
        default=False,
        description="Drop duplicate frames with mpdecimate VFR when content_type is screen",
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

    def resolved_workers(self) -> int:
        if self.av1an_workers > 0:
            return self.av1an_workers
        cpu_count = os.cpu_count() or 4
        # On Apple Silicon, half of logical cores (clamped 2..6) gives good throughput without RAM thrashing
        return max(2, min(6, cpu_count // 2))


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
