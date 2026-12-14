"""Encoding parameter builders for auto, practical (FFmpeg), and ultimate (Av1an) modes."""

from __future__ import annotations

from vcomp.config import ContentType, VcompConfig
from vcomp.probe import VideoInfo


_SVT_COLOR_PRIMARIES: dict[str, str] = {
    "bt709": "1",
    "bt470m": "4",
    "bt470bg": "5",
    "smpte170m": "6",
    "smpte240m": "7",
    "film": "8",
    "bt2020": "9",
    "smpte428": "10",
    "smpte431": "11",
    "smpte432": "12",
}

_SVT_COLOR_TRANSFER: dict[str, str] = {
    "bt709": "1",
    "gamma22": "4",
    "gamma28": "5",
    "smpte170m": "6",
    "smpte240m": "7",
    "linear": "8",
    "iec61966-2-4": "11",
    "bt1361e": "12",
    "iec61966-2-1": "13",
    "bt2020-10": "14",
    "bt2020-12": "15",
    "smpte2084": "16",
    "smpte428": "17",
    "arib-std-b67": "18",
}

_SVT_MATRIX_COEFFS: dict[str, str] = {
    "gbr": "0",
    "bt709": "1",
    "fcc": "4",
    "bt470bg": "5",
    "smpte170m": "6",
    "smpte240m": "7",
    "ycgco": "8",
    "bt2020nc": "9",
    "bt2020c": "10",
    "smpte2085": "11",
}

_SVT_COLOR_RANGE: dict[str, str] = {
    "tv": "0",
    "mpeg": "0",
    "pc": "1",
    "jpeg": "1",
}


def compute_keyint_frames(fps: float) -> int:
    """Compute ~10s keyframe interval in frames, clamped to a safe range."""
    if fps <= 0:
        return 240
    return max(120, min(600, round(fps * 10)))


def build_color_args(info: VideoInfo | None) -> list[str]:
    """Build FFmpeg stream-level color metadata flags to preserve SDR/HDR signaling."""
    if info is None:
        return []
    args: list[str] = []
    if info.color_primaries:
        args.extend(["-color_primaries", info.color_primaries])
    if info.color_transfer:
        args.extend(["-color_trc", info.color_transfer])
    if info.color_space:
        args.extend(["-colorspace", info.color_space])
    if info.color_range:
        args.extend(["-color_range", info.color_range])
    return args


def build_svtav1_params(
    config: VcompConfig,
    fps: float = 24.0,
    info: VideoInfo | None = None,
) -> dict[str, str]:
    """Build SVT-AV1 encoder parameters honoring Layer 1-4 settings and color/HDR metadata."""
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

    cpu_threads = config.resolved_cpu_threads()
    if cpu_threads is not None:
        params["lp"] = str(cpu_threads)
    if config.low_memory_mode:
        params["lookahead"] = "33"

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

    if info is not None:
        if info.color_primaries in _SVT_COLOR_PRIMARIES:
            params["color-primaries"] = _SVT_COLOR_PRIMARIES[info.color_primaries]
        if info.color_transfer in _SVT_COLOR_TRANSFER:
            params["transfer-characteristics"] = _SVT_COLOR_TRANSFER[info.color_transfer]
        if info.color_space in _SVT_MATRIX_COEFFS:
            params["matrix-coefficients"] = _SVT_MATRIX_COEFFS[info.color_space]
        if info.color_range in _SVT_COLOR_RANGE:
            params["color-range"] = _SVT_COLOR_RANGE[info.color_range]
        if info.mastering_display:
            params["mastering-display"] = info.mastering_display
        if info.content_light:
            params["content-light"] = info.content_light

    return params


def format_ffmpeg_svtav1_params(params: dict[str, str]) -> str:
    """Format parameters for FFmpeg's -svtav1-params option."""
    return ":".join(f"{k}={v}" for k, v in params.items())


def format_av1an_svtav1_params(
    config: VcompConfig,
    fps: float = 24.0,
    info: VideoInfo | None = None,
) -> str:
    """Format CLI flags for SvtAv1EncApp inside Av1an's --video-params."""
    params = build_svtav1_params(config, fps=fps, info=info)
    parts = [f"--preset {config.preset}"]
    for key, value in params.items():
        parts.append(f"--{key} {value}")
    return " ".join(parts)


def build_video_filter_args(config: VcompConfig, info: VideoInfo | None = None) -> list[str]:
    """Build optional video filter arguments (deinterlace, auto-crop, downscale, VFR, max fps)."""
    filters: list[str] = []
    if config.deinterlace:
        filters.append("bwdif=mode=send_frame")
    if config.crop_filter:
        filters.append(f"crop={config.crop_filter}")

    if config.max_resolution != "orig":
        cap = int(config.max_resolution)
        if info is not None and info.display_width > 0 and info.display_height > 0:
            short_edge = min(info.display_width, info.display_height)
            if short_edge > cap:
                if info.display_width >= info.display_height:
                    filters.append(f"scale=-2:{cap}:flags=lanczos")
                else:
                    filters.append(f"scale={cap}:-2:flags=lanczos")
        else:
            filters.append(f"scale='min({cap},iw)':'min({cap},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos")

    if config.content_type == ContentType.SCREEN and config.screen_vfr:
        # Strict duplicate-only threshold + max=12 heartbeat so subtle motion & player seek stay intact
        filters.append("mpdecimate=max=12:hi=64*2:lo=64*1:frac=0.05")

    args: list[str] = []
    if filters:
        args.extend(["-vf", ",".join(filters)])
    if config.content_type == ContentType.SCREEN and config.screen_vfr:
        args.extend(["-fps_mode", "vfr"])
    elif config.preserve_vfr and config.max_fps == "orig":
        args.extend(["-fps_mode", "passthrough"])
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

    if info.audio_channels == 1:
        return ["-c:a", "libopus", "-ac", "1", "-b:a", f"{config.audio_bitrate_kbps}k"]

    return ["-c:a", "libopus", "-b:a", f"{config.audio_bitrate_kbps}k"]
