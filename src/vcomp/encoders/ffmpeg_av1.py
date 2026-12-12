"""Practical mode encoder: single-pass FFmpeg SVT-AV1 10-bit + Opus."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from vcomp.config import ContainerFormat, VcompConfig
from vcomp.probe import VideoInfo
from vcomp.profiles import (
    build_audio_args,
    build_svtav1_params,
    build_video_filter_args,
    format_ffmpeg_svtav1_params,
)

ProgressCallback = Callable[[float], None]


def build_ffmpeg_command(
    input_path: Path,
    output_path: Path,
    info: VideoInfo,
    config: VcompConfig,
) -> list[str]:
    """Construct the FFmpeg command for practical SVT-AV1 10-bit encoding."""
    svtav1_params = format_ffmpeg_svtav1_params(build_svtav1_params(config, fps=info.fps))
    vf_args = build_video_filter_args(config, info=info)
    audio_args = build_audio_args(info, config)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
    ]
    if info.has_audio:
        cmd.extend(["-map", "0:a:0?"])

    cmd.extend(vf_args)
    cmd.extend(
        [
            "-c:v",
            "libsvtav1",
            "-pix_fmt",
            "yuv420p10le",
            "-preset",
            str(config.preset),
            "-crf",
            str(config.crf),
            "-svtav1-params",
            svtav1_params,
        ]
    )
    cmd.extend(audio_args)

    if config.container == ContainerFormat.MP4:
        cmd.extend(["-movflags", "+faststart"])

    cmd.append(str(output_path))
    return cmd


def encode_practical(
    input_path: Path,
    output_path: Path,
    info: VideoInfo,
    config: VcompConfig,
    on_progress: ProgressCallback | None = None,
) -> None:
    """Run FFmpeg SVT-AV1 10-bit encoding with live progress reporting."""
    cmd = build_ffmpeg_command(input_path, output_path, info, config)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    assert proc.stdout is not None
    assert proc.stderr is not None

    duration = info.duration
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("out_time_us=") and duration > 0 and on_progress is not None:
            raw = line.split("=", 1)[1]
            if raw.isdigit():
                pct = min(100.0, (int(raw) / 1_000_000.0) / duration * 100.0)
                on_progress(pct)
        elif line == "progress=end" and on_progress is not None:
            on_progress(100.0)

    stderr_output = proc.stderr.read()
    returncode = proc.wait()
    if returncode != 0:
        raise RuntimeError(
            f"FFmpeg encoding failed (exit {returncode}): {stderr_output.strip()}"
        )
