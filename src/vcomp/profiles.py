"""Encoding parameter builders for practical (FFmpeg) and ultimate (Av1an) modes."""

from __future__ import annotations

from vcomp.config import ContentType, VcompConfig
from vcomp.probe import VideoInfo


def compute_keyint_frames(fps: float) -> int:
    """Compute ~10s keyframe interval in frames, clamped to a safe range."""
    if fps <= 0:
        return 240
    return max(120, min(600, round(fps * 10)))


def build_svtav1_params(config: VcompConfig, fps: float = 24.0) -> dict[str, str]:
    """Build SVT-AV1 encoder parameters tailored to content_type."""
    keyint = str(compute_keyint_frames(fps))
    params: dict[str, str] = {
        "tune": "0",  # VQ (psychovisual quality)
        "keyint": keyint,
        "enable-overlays": "1",
        "scd": "1",
    }

    if config.content_type == ContentType.LIVE:
        if config.film_grain > 0:
            params["film-grain"] = str(config.film_grain)
            params["film-grain-denoise"] = "0"
    elif config.content_type == ContentType.ANIME:
        params["film-grain"] = "0"
    elif config.content_type == ContentType.SCREEN:
        params["film-grain"] = "0"
        params["scm"] = "1"

    return params


def format_ffmpeg_svtav1_params(params: dict[str, str]) -> str:
    """Format parameters for FFmpeg's -svtav1-params option."""
    return ":".join(f"{k}={v}" for k, v in params.items())


def format_av1an_svtav1_params(config: VcompConfig, fps: float = 24.0) -> str:
    """Format CLI flags for SvtAv1EncApp inside Av1an's --video-params."""
    params = build_svtav1_params(config, fps=fps)
    parts = [f"--preset {config.preset}"]
    for key, value in params.items():
        parts.append(f"--{key} {value}")
    return " ".join(parts)


def build_video_filter_args(config: VcompConfig) -> list[str]:
    """Build optional video filter arguments (e.g., VFR deduplication for screen recordings)."""
    if config.content_type == ContentType.SCREEN and config.screen_vfr:
        return ["-vf", "mpdecimate", "-fps_mode", "vfr"]
    return []


def build_audio_args(info: VideoInfo, config: VcompConfig) -> list[str]:
    """Build FFmpeg audio encoding arguments, copying Opus if already compact."""
    if not info.has_audio:
        return ["-an"]

    if (
        info.audio_codec == "opus"
        and info.audio_bitrate_kbps > 0
        and info.audio_bitrate_kbps <= config.audio_bitrate_kbps + 16
    ):
        return ["-c:a", "copy"]

    return ["-c:a", "libopus", "-b:a", f"{config.audio_bitrate_kbps}k"]
