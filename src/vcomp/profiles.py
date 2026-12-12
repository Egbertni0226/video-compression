"""Encoding parameter builders for auto, practical (FFmpeg), and ultimate (Av1an) modes."""

from __future__ import annotations

from vcomp.config import ContentType, VcompConfig
from vcomp.probe import VideoInfo


def compute_keyint_frames(fps: float) -> int:
    """Compute ~10s keyframe interval in frames, clamped to a safe range."""
    if fps <= 0:
        return 240
    return max(120, min(600, round(fps * 10)))


def build_svtav1_params(config: VcompConfig, fps: float = 24.0) -> dict[str, str]:
    """Build SVT-AV1 encoder parameters honoring Layer 1-4 settings."""
    keyint = str(compute_keyint_frames(fps))
    params: dict[str, str] = {
        "tune": str(config.tune),
        "keyint": keyint,
        "scm": str(config.scm),
        "aq-mode": "2",
        "enable-overlays": "1",
        "scd": "1",
        "enable-tf": "1",
        "tf-strength": str(config.tf_strength),
    }

    if config.enable_qm:
        params["enable-qm"] = "1"
        params["qm-min"] = "2"
        params["qm-max"] = "15"
        params["chroma-qm-min"] = "4"
        params["chroma-qm-max"] = "15"

    if config.enable_variance_boost:
        params["enable-variance-boost"] = "1"
    else:
        params["enable-variance-boost"] = "0"

    if config.content_type == ContentType.LIVE:
        if config.film_grain > 0:
            params["film-grain"] = str(config.film_grain)
            params["film-grain-denoise"] = str(config.film_grain_denoise)
        else:
            params["film-grain"] = "0"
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


def build_video_filter_args(config: VcompConfig, info: VideoInfo | None = None) -> list[str]:
    """Build optional video filter arguments (auto-crop, no-upscale downscale, screen VFR, max fps)."""
    filters: list[str] = []
    if config.crop_filter:
        filters.append(f"crop={config.crop_filter}")

    if config.max_resolution != "orig":
        cap = int(config.max_resolution)
        if info is not None and info.width > 0 and info.height > 0:
            short_edge = min(info.width, info.height)
            if short_edge > cap:
                if info.width >= info.height:
                    filters.append(f"scale=-2:{cap}:flags=lanczos")
                else:
                    filters.append(f"scale={cap}:-2:flags=lanczos")
        else:
            filters.append(f"scale='min({cap},iw)':'min({cap},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos")

    if config.content_type == ContentType.SCREEN and config.screen_vfr:
        filters.append("mpdecimate")

    args: list[str] = []
    if filters:
        args.extend(["-vf", ",".join(filters)])
    if config.content_type == ContentType.SCREEN and config.screen_vfr:
        args.extend(["-fps_mode", "vfr"])
    if config.max_fps != "orig":
        cap_fps = float(config.max_fps)
        if info is None or info.fps <= 0 or info.fps > cap_fps + 0.5:
            args.extend(["-fpsmax", config.max_fps])
    return args


def build_audio_args(info: VideoInfo, config: VcompConfig) -> list[str]:
    """Build FFmpeg audio encoding arguments, copying Opus if already compact."""
    if not info.has_audio or config.audio_bitrate_kbps == 0:
        return ["-an"]

    if config.audio_mono_voip:
        return [
            "-c:a",
            "libopus",
            "-ac",
            "1",
            "-application",
            "voip",
            "-b:a",
            f"{config.audio_bitrate_kbps}k",
            "-frame_duration",
            "60",
        ]

    if (
        info.audio_codec == "opus"
        and info.audio_bitrate_kbps > 0
        and info.audio_bitrate_kbps <= config.audio_bitrate_kbps + 16
    ):
        return ["-c:a", "copy"]

    return ["-c:a", "libopus", "-b:a", f"{config.audio_bitrate_kbps}k"]
