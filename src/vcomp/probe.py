"""Media probing, video discovery, and smart skip rules via ffprobe."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v"}


class VideoInfo(BaseModel):
    """Metadata extracted from a video file via ffprobe."""

    path: Path
    size_bytes: int
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    video_bitrate_kbps: float
    pix_fmt: str = ""
    has_audio: bool = False
    audio_codec: str = ""
    audio_bitrate_kbps: float = 0.0
    audio_channels: int = 0
    is_hw_bloated: bool = False
    is_hdr: bool = False
    encoder_tag: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def pixels(self) -> int:
        return self.width * self.height


def _parse_fraction(val: str | None) -> float:
    if not val or val in ("0/0", "N/A"):
        return 0.0
    if "/" in val:
        num_s, den_s = val.split("/", 1)
        try:
            den = float(den_s)
            return float(num_s) / den if den != 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or val == "N/A":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def probe_video(path: Path) -> VideoInfo:
    """Run ffprobe on a video file and return structured VideoInfo."""
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path.name}: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {path.name}")

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    size_bytes = int(_safe_float(fmt.get("size"), float(path.stat().st_size)))
    duration = _safe_float(fmt.get("duration")) or _safe_float(v_stream.get("duration"))
    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    fps = _parse_fraction(v_stream.get("avg_frame_rate")) or _parse_fraction(
        v_stream.get("r_frame_rate")
    )

    total_bitrate_bps = _safe_float(fmt.get("bit_rate"))
    if total_bitrate_bps <= 0 and duration > 0:
        total_bitrate_bps = (size_bytes * 8.0) / duration

    a_bitrate_bps = _safe_float(a_stream.get("bit_rate")) if a_stream else 0.0
    v_bitrate_bps = _safe_float(v_stream.get("bit_rate"))
    if v_bitrate_bps <= 0:
        v_bitrate_bps = max(0.0, total_bitrate_bps - a_bitrate_bps)

    tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
    is_hw_bloated = tags.get("hw") == "1" or tags.get("te_is_reencode") == "1"
    color_transfer = str(v_stream.get("color_transfer", "")).lower()
    color_primaries = str(v_stream.get("color_primaries", "")).lower()
    is_hdr = color_transfer in ("smpte2084", "arib-std-b67") or color_primaries == "bt2020"

    return VideoInfo(
        path=path,
        size_bytes=size_bytes,
        duration=duration,
        width=width,
        height=height,
        fps=round(fps, 3),
        video_codec=str(v_stream.get("codec_name", "")).lower(),
        video_bitrate_kbps=round(v_bitrate_bps / 1000.0, 1),
        pix_fmt=str(v_stream.get("pix_fmt", "")),
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name", "")).lower() if a_stream else "",
        audio_bitrate_kbps=round(a_bitrate_bps / 1000.0, 1),
        audio_channels=int(a_stream.get("channels", 0)) if a_stream else 0,
        is_hw_bloated=is_hw_bloated,
        is_hdr=is_hdr,
        encoder_tag=tags.get("encoder", ""),
    )


def _av1_skip_threshold_kbps(pixels: int) -> float:
    """Bitrate threshold below which an AV1 stream is already compact."""
    if pixels <= 550_000:  # <= 540p
        return 600.0
    if pixels <= 1_000_000:  # <= 720p
        return 1200.0
    if pixels <= 2_200_000:  # <= 1080p
        return 2500.0
    return 5000.0  # 1440p / 4K+


def should_skip(info: VideoInfo, force: bool = False) -> tuple[bool, str]:
    """Decide whether to skip a video to avoid pointless re-encoding."""
    if force:
        return False, ""

    threshold = _av1_skip_threshold_kbps(info.pixels)

    if info.video_codec == "av1" and info.video_bitrate_kbps <= threshold:
        return (
            True,
            f"已是低码率 AV1 ({info.video_bitrate_kbps:.0f} kbps ≤ {threshold:.0f} kbps)",
        )

    if info.video_codec == "hevc" and info.video_bitrate_kbps <= threshold * 0.8:
        return (
            True,
            f"已是高压缩比 HEVC ({info.video_bitrate_kbps:.0f} kbps ≤ {threshold * 0.8:.0f} kbps)",
        )

    return False, ""


def discover_videos(target: Path, recursive: bool = True) -> list[Path]:
    """Find video files from a single file path or directory."""
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Path not found: {target}")

    iterator = target.rglob("*") if recursive else target.glob("*")
    files: list[Path] = []
    for p in iterator:
        if not p.is_file():
            continue
        if p.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        # Skip hidden files, temporary files, and default output folders
        if any(
            part.startswith(".") or part in ("compressed", ".vcomp_tmp")
            for part in p.relative_to(target).parts
        ):
            continue
        files.append(p)

    return sorted(files)
