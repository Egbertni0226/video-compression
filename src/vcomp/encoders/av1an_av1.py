"""Ultimate mode encoder: Av1an per-shot target quality (VMAF) + SVT-AV1 10-bit."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

from vcomp.config import ContainerFormat, VcompConfig
from vcomp.deps import detect_system_ram_gb, popen_group_kwargs, terminate_process_tree
from vcomp.encoders.ffmpeg_av1 import ProcessCallback
from vcomp.probe import VideoInfo
from vcomp.profiles import build_audio_args, format_av1an_svtav1_params


def _create_ffmpeg_compat_shim(real_ffmpeg: str, shim_dir: Path) -> Path:
    """Create a cross-platform ffmpeg shim stripping legacy input -thread_queue_size for FFmpeg 9+."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    py_body = f"""import os, subprocess, sys

real_ffmpeg = {real_ffmpeg!r}
args = sys.argv[1:]
last_input_idx = max((idx for idx, a in enumerate(args) if a == "-i"), default=-1)
filtered = []
i = 0
while i < len(args):
    # FFmpeg 9+ removed -thread_queue_size as an input option; av1an 0.6.0 still passes it before -i
    if i < last_input_idx and args[i] == "-thread_queue_size" and i + 1 < len(args):
        i += 2
        continue
    filtered.append(args[i])
    i += 1

if sys.platform == "win32":
    raise SystemExit(subprocess.call([real_ffmpeg, *filtered]))
os.execv(real_ffmpeg, [real_ffmpeg, *filtered])
"""
    if sys.platform == "win32":
        shim_py = shim_dir / "_ffmpeg_shim.py"
        shim_py.write_text(py_body, encoding="utf-8")
        shim_cmd = shim_dir / "ffmpeg.cmd"
        shim_cmd.write_text(f'@echo off\r\n"{sys.executable}" "{shim_py}" %*\r\n', encoding="utf-8")
        return shim_dir

    shim_path = shim_dir / "ffmpeg"
    shim_path.write_text(f"#!{sys.executable}\n{py_body}", encoding="utf-8")
    shim_path.chmod(shim_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim_dir


def build_av1an_command(
    input_path: Path,
    mkv_output_path: Path,
    temp_dir: Path,
    info: VideoInfo,
    config: VcompConfig,
) -> list[str]:
    """Construct the Av1an command for per-shot target quality AV1 encoding."""
    video_params = format_av1an_svtav1_params(config, fps=info.fps, info=info)
    audio_args_str = " ".join(build_audio_args(info, config))

    cmd = [
        "av1an",
        "-i",
        str(input_path),
        "--encoder",
        "svt-av1",
        "--pix-format",
        "yuv420p10le",
        "--target-quality",
        str(config.target_vmaf),
        "--video-params",
        video_params,
        "--chunk-method",
        config.av1an_chunk_method,
        "--workers",
        str(config.resolved_workers(ram_gb=detect_system_ram_gb(), pixels=info.pixels)),
        "--temp",
        str(temp_dir),
        "--resume",
        "-y",
        "-a",
        audio_args_str,
        "-o",
        str(mkv_output_path),
    ]
    if shutil.which("mkvmerge") is None:
        cmd.extend(["--concat", "ffmpeg"])
    if config.keep_temp:
        cmd.append("--keep")
    return cmd


def remux_mkv_to_mp4(mkv_path: Path, mp4_path: Path) -> None:
    """Losslessly remux an Av1an MKV output to MP4 with +faststart."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mkv_path),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(mp4_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Remux MKV -> MP4 failed: {result.stderr.strip()}")


def encode_ultimate(
    input_path: Path,
    output_path: Path,
    info: VideoInfo,
    config: VcompConfig,
    cancel_event: threading.Event | None = None,
    on_process: ProcessCallback | None = None,
) -> None:
    """Run Av1an per-shot target quality encoding, remuxing to MP4 if requested."""
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("任务已手动停止")
    if shutil.which("av1an") is None:
        raise RuntimeError(
            "未检测到 av1an，无法运行极致天花板模式。请先执行 `brew install av1an`。"
        )
    if shutil.which("SvtAv1EncApp") is None:
        raise RuntimeError(
            "未检测到 SvtAv1EncApp，无法运行极致天花板模式。请先执行 `brew install svt-av1`。"
        )

    custom_tmp = config.resolved_temp_dir()
    base_tmp = custom_tmp if custom_tmp is not None else (output_path.parent / ".vcomp_tmp")
    temp_dir = base_tmp / f"{input_path.stem}_av1an"
    temp_dir.mkdir(parents=True, exist_ok=True)

    needs_remux = config.container == ContainerFormat.MP4
    av1an_out = (
        output_path.with_suffix(".av1an.tmp.mkv") if needs_remux else output_path
    )

    cmd = build_av1an_command(input_path, av1an_out, temp_dir, info, config)
    env = os.environ.copy()
    real_ffmpeg = shutil.which("ffmpeg")
    if real_ffmpeg:
        shim_dir = _create_ffmpeg_compat_shim(real_ffmpeg, temp_dir / "_compat_bin")
        env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"

    proc = subprocess.Popen(cmd, env=env, **popen_group_kwargs(priority=config.process_priority))
    if on_process is not None:
        on_process(proc)

    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                terminate_process_tree(proc)
                raise InterruptedError("任务已手动停止")
            time.sleep(0.2)
        returncode = proc.wait()
    except InterruptedError:
        terminate_process_tree(proc)
        if av1an_out.exists():
            av1an_out.unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    if cancel_event is not None and cancel_event.is_set():
        if av1an_out.exists():
            av1an_out.unlink(missing_ok=True)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise InterruptedError("任务已手动停止")

    if returncode != 0:
        raise RuntimeError(f"Av1an encoding failed with exit code {returncode}")

    if needs_remux:
        try:
            remux_mkv_to_mp4(av1an_out, output_path)
        finally:
            if av1an_out.exists():
                av1an_out.unlink()

    if not config.keep_temp and temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
        parent_tmp = temp_dir.parent
        if parent_tmp.exists() and not any(parent_tmp.iterdir()):
            parent_tmp.rmdir()
