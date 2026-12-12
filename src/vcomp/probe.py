"""Media probing, video discovery, and smart skip rules via ffprobe."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts", ".m4v"}


class VideoInfo(BaseModel):
    """Metadata extracted from a video file via ffprobe."""

    path: Path
    size_bytes: int
    duration: float
    width: int
    height: int
    fps: float
    r_fps: float = 0.0
    is_vfr: bool = False
    video_codec: str
    video_bitrate_kbps: float
    pix_fmt: str = ""
    color_primaries: str = ""
    color_transfer: str = ""
    color_space: str = ""
    color_range: str = ""
    mastering_display: str = ""
    content_light: str = ""
    rotation: int = 0
    sar: str = "1:1"
    field_order: str = ""
    has_audio: bool = False
    audio_codec: str = ""
    audio_bitrate_kbps: float = 0.0
    audio_channels: int = 0
    audio_stream_count: int = 0
    subtitle_streams: list[str] = Field(default_factory=list)
    has_chapters: bool = False
    is_hw_bloated: bool = False
    is_hdr: bool = False
    encoder_tag: str = ""

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def display_width(self) -> int:
        return self.height if self.rotation in (90, 270) else self.width

    @property
    def display_height(self) -> int:
        return self.width if self.rotation in (90, 270) else self.height

    @property
    def is_anamorphic(self) -> bool:
        if not self.sar or ":" not in self.sar:
            return False
        parts = self.sar.split(":", 1)
        try:
            num, den = int(parts[0]), int(parts[1])
            if num <= 0 or den <= 0 or num == den:
                return False
            # Ignore sub-2% macroblock alignment rounding (e.g. 608x1080 SAR 1215:1216)
            return abs((num / den) - 1.0) >= 0.02
        except ValueError:
            return False

    @property
    def bpp(self) -> float:
        if self.pixels <= 0 or self.fps <= 0 or self.video_bitrate_kbps <= 0:
            return 0.0
        return (self.video_bitrate_kbps * 1000.0) / (self.pixels * self.fps)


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


def _normalize_color_tag(val: object) -> str:
    s = str(val or "").strip().lower()
    if s in ("", "unknown", "unspecified", "reserved"):
        return ""
    return s


def _detect_true_vfr(avg_fps: float, r_fps: float, field_order: str) -> bool:
    """Distinguish genuine variable frame rate from 90kHz container clocks or 2x field timebases."""
    if avg_fps <= 0.0 or r_fps <= 0.0:
        return False
    # Ignore raw muxer clock timebases (e.g. 1000/1 or 90000/1 in TS/MP4)
    if r_fps > 240.0:
        return False
    # Ignore H.264 progressive streams storing 2x field tick rate in r_frame_rate (e.g. 29.97 vs 59.94)
    if field_order in ("", "progressive") and abs(r_fps - 2.0 * avg_fps) / (2.0 * avg_fps) < 0.02:
        return False
    return abs(r_fps - avg_fps) / max(r_fps, avg_fps) > 0.05
def _normalize_sar(val: object) -> str:
    s = str(val or "").strip()
    if not s or s in ("N/A", "0:1", "0:0"):
        return "1:1"
    return s


def _parse_side_data(
    v_stream: dict[str, object],
) -> tuple[int, str, str]:
    """Extract displaymatrix rotation, HDR10 mastering-display, and content-light from side_data_list."""
    rotation = 0
    mastering_display = ""
    content_light = ""

    side_data = v_stream.get("side_data_list")
    if isinstance(side_data, list):
        for entry in side_data:
            if not isinstance(entry, dict):
                continue
            sd_type = str(entry.get("side_data_type", "")).lower()
            if "display matrix" in sd_type and "rotation" in entry:
                rot_val = _safe_float(entry.get("rotation"))
                rotation = int(round(rot_val)) % 360
            elif "mastering display" in sd_type:
                gx = _parse_fraction(str(entry.get("green_x", "")))
                gy = _parse_fraction(str(entry.get("green_y", "")))
                bx = _parse_fraction(str(entry.get("blue_x", "")))
                by = _parse_fraction(str(entry.get("blue_y", "")))
                rx = _parse_fraction(str(entry.get("red_x", "")))
                ry = _parse_fraction(str(entry.get("red_y", "")))
                wpx = _parse_fraction(str(entry.get("white_point_x", "")))
                wpy = _parse_fraction(str(entry.get("white_point_y", "")))
                lmax = _parse_fraction(str(entry.get("max_luminance", "")))
                lmin = _parse_fraction(str(entry.get("min_luminance", "")))
                if lmax > 0 and gx > 0 and rx > 0:
                    mastering_display = (
                        f"G({gx:.4f},{gy:.4f})B({bx:.4f},{by:.4f})"
                        f"R({rx:.4f},{ry:.4f})WP({wpx:.4f},{wpy:.4f})"
                        f"L({lmax:.4f},{lmin:.4f})"
                    )
            elif "content light level" in sd_type:
                max_cll = int(_safe_float(entry.get("max_content")))
                max_fall = int(_safe_float(entry.get("max_average")))
                if max_cll > 0 or max_fall > 0:
                    content_light = f"{max_cll},{max_fall}"

    # Fallback to legacy stream tag "rotate" if Display Matrix was absent
    if rotation == 0:
        stream_tags = v_stream.get("tags")
        if isinstance(stream_tags, dict) and "rotate" in stream_tags:
            rotation = int(round(_safe_float(stream_tags.get("rotate")))) % 360

    return rotation, mastering_display, content_light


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
        "-show_chapters",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path.name}: {result.stderr.strip()}")

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})
    chapters = data.get("chapters") or []

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError(f"No video stream found in {path.name}")

    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    a_stream = audio_streams[0] if audio_streams else None
    subtitle_streams = [
        str(s.get("codec_name", "")).lower()
        for s in streams
        if s.get("codec_type") == "subtitle"
    ]

    size_bytes = int(_safe_float(fmt.get("size"), float(path.stat().st_size)))
    duration = _safe_float(fmt.get("duration")) or _safe_float(v_stream.get("duration"))
    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    avg_fps = _parse_fraction(v_stream.get("avg_frame_rate"))
    r_fps = _parse_fraction(v_stream.get("r_frame_rate"))
    fps = avg_fps or (r_fps if r_fps <= 240.0 else 0.0)
    field_order = _normalize_color_tag(v_stream.get("field_order"))
    is_vfr = _detect_true_vfr(avg_fps, r_fps, field_order)

    total_bitrate_bps = _safe_float(fmt.get("bit_rate"))
    if total_bitrate_bps <= 0 and duration > 0:
        total_bitrate_bps = (size_bytes * 8.0) / duration

    a_bitrate_bps = _safe_float(a_stream.get("bit_rate")) if a_stream else 0.0
    v_bitrate_bps = _safe_float(v_stream.get("bit_rate"))
    if v_bitrate_bps <= 0:
        v_bitrate_bps = max(0.0, total_bitrate_bps - a_bitrate_bps)

    tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
    is_hw_bloated = tags.get("hw") == "1" or tags.get("te_is_reencode") == "1"
    color_transfer = _normalize_color_tag(v_stream.get("color_transfer"))
    color_primaries = _normalize_color_tag(v_stream.get("color_primaries"))
    color_space = _normalize_color_tag(v_stream.get("color_space"))
    color_range = _normalize_color_tag(v_stream.get("color_range"))
    is_hdr = color_transfer in ("smpte2084", "arib-std-b67") or color_primaries == "bt2020"
    rotation, mastering_display, content_light = _parse_side_data(v_stream)
    sar = _normalize_sar(v_stream.get("sample_aspect_ratio"))

    return VideoInfo(
        path=path,
        size_bytes=size_bytes,
        duration=duration,
        width=width,
        height=height,
        fps=round(fps, 3),
        r_fps=round(r_fps, 3),
        is_vfr=is_vfr,
        video_codec=str(v_stream.get("codec_name", "")).lower(),
        video_bitrate_kbps=round(v_bitrate_bps / 1000.0, 1),
        pix_fmt=str(v_stream.get("pix_fmt", "")),
        color_primaries=color_primaries,
        color_transfer=color_transfer,
        color_space=color_space,
        color_range=color_range,
        mastering_display=mastering_display,
        content_light=content_light,
        rotation=rotation,
        sar=sar,
        field_order=field_order,
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name", "")).lower() if a_stream else "",
        audio_bitrate_kbps=round(a_bitrate_bps / 1000.0, 1),
        audio_channels=int(a_stream.get("channels", 0)) if a_stream else 0,
        audio_stream_count=len(audio_streams),
        subtitle_streams=subtitle_streams,
        has_chapters=len(chapters) > 0,
        is_hw_bloated=is_hw_bloated,
        is_hdr=is_hdr,
        encoder_tag=tags.get("encoder", ""),
    )


def _av1_skip_threshold_kbps(pixels: int, fps: float = 30.0) -> float:
    """Bitrate threshold below which an AV1 stream is already compact (scaled modestly for HFR)."""
    fps_scale = 1.35 if fps >= 50.0 else 1.0
    if pixels <= 550_000:  # <= 540p
        base = 600.0
    elif pixels <= 1_000_000:  # <= 720p
        base = 1200.0
    elif pixels <= 2_200_000:  # <= 1080p
        base = 2500.0
    else:
        base = 5000.0  # 1440p / 4K+
    return base * fps_scale


def should_skip(info: VideoInfo, force: bool = False) -> tuple[bool, str]:
    """Decide whether to skip a video to avoid pointless re-encoding."""
    if force:
        return False, ""

    threshold = _av1_skip_threshold_kbps(info.pixels, fps=info.fps)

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
