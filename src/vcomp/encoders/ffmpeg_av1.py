"""Practical mode encoder: single-pass FFmpeg SVT-AV1 10-bit + Opus."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from vcomp.config import ContainerFormat, VcompConfig
from vcomp.probe import VideoInfo
from vcomp.profiles import (
    build_audio_args,
    build_color_args,
    build_svtav1_params,
    build_video_filter_args,
    format_ffmpeg_svtav1_params,
)

ProgressCallback = Callable[[float], None]
ProcessCallback = Callable[[subprocess.Popen[Any]], None]


def popen_group_kwargs() -> dict[str, Any]:
    """Return cross-platform Popen kwargs to isolate subprocess in its own process group."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Force-terminate a subprocess and all of its child workers on macOS, Linux, and Windows."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
            )
            try:
                proc.terminate()
            except OSError:
                pass
        else:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except Exception:
        try:
            proc.kill()
        except OSError:
            pass


def build_ffmpeg_command(
    input_path: Path,
    output_path: Path,
    info: VideoInfo,
    config: VcompConfig,
) -> list[str]:
    """Construct the FFmpeg command for practical SVT-AV1 10-bit encoding."""
    svtav1_params = format_ffmpeg_svtav1_params(
        build_svtav1_params(config, fps=info.fps, info=info)
    )
    vf_args = build_video_filter_args(config, info=info)
    color_args = build_color_args(info)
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
    if config.container == ContainerFormat.MKV and info.subtitle_streams:
        cmd.extend(["-map", "0:s?"])
    if info.has_chapters:
        cmd.extend(["-map_chapters", "0"])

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
    cmd.extend(color_args)
    cmd.extend(audio_args)
    if config.container == ContainerFormat.MKV and info.subtitle_streams:
        cmd.extend(["-c:s", "copy"])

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
    cancel_event: threading.Event | None = None,
    on_process: ProcessCallback | None = None,
) -> None:
    """Run FFmpeg SVT-AV1 10-bit encoding with live progress reporting and instant cancellation."""
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("任务已手动停止")

    cmd = build_ffmpeg_command(input_path, output_path, info, config)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        **popen_group_kwargs(),
    )
    if on_process is not None:
        on_process(proc)

    assert proc.stdout is not None
    assert proc.stderr is not None

    duration = info.duration
    try:
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                terminate_process_tree(proc)
                raise InterruptedError("任务已手动停止")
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
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("任务已手动停止")
        if returncode != 0:
            raise RuntimeError(
                f"FFmpeg encoding failed (exit {returncode}): {stderr_output.strip()}"
            )
    except InterruptedError:
        terminate_process_tree(proc)
        raise
