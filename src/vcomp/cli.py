"""Command-line and interactive interface for vcomp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import questionary
import typer
from rich.console import Console
from rich.table import Table

from vcomp import __version__
from vcomp.config import (
    CompressionMode,
    ContainerFormat,
    ContentType,
    VcompConfig,
    get_default_config_path,
    load_config,
    save_config,
)
from vcomp.runner import compress_batch

app = typer.Typer(
    name="vcomp",
    help="画质几乎无损的 AV1 视频压缩工具（支持日常最实用 FFmpeg 与极致天花板 Av1an 双模式）",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _run_interactive_wizard(base: VcompConfig) -> tuple[VcompConfig, bool]:
    """Prompt the user interactively for mode, container, content type, and options."""
    mode_val = questionary.select(
        "请选择压缩模式:",
        choices=[
            questionary.Choice(
                "日常最实用 — FFmpeg SVT-AV1 10-bit (速度快，视觉透明)",
                value=CompressionMode.PRACTICAL,
            ),
            questionary.Choice(
                "极致天花板 — Av1an 分镜目标质量 VMAF (再省 15%-30%，耗时 3-5x)",
                value=CompressionMode.ULTIMATE,
            ),
        ],
        default=base.mode,
    ).ask()
    if mode_val is None:
        raise typer.Abort()

    container_val = questionary.select(
        "请选择输出容器格式:",
        choices=[
            questionary.Choice("MP4 (.mp4 + faststart，兼容性更广)", value=ContainerFormat.MP4),
            questionary.Choice("MKV (.mkv，AV1 + Opus 原生归档最稳)", value=ContainerFormat.MKV),
        ],
        default=base.container,
    ).ask()
    if container_val is None:
        raise typer.Abort()

    content_val = questionary.select(
        "请选择片源类型:",
        choices=[
            questionary.Choice("实拍 / 影视 / 短视频 (开启轻度颗粒保护防蜡像感)", value=ContentType.LIVE),
            questionary.Choice("动漫 / 2D 动画 (关闭颗粒合成，保护平滑渐变)", value=ContentType.ANIME),
            questionary.Choice("录屏 / 网课 / PPT (启用屏幕内容模式)", value=ContentType.SCREEN),
        ],
        default=base.content_type,
    ).ask()
    if content_val is None:
        raise typer.Abort()

    crf = base.crf
    target_vmaf = base.target_vmaf
    if mode_val == CompressionMode.PRACTICAL:
        crf_str = questionary.text(
            "SVT-AV1 CRF 值 (推荐 20-24，越小画质越高):",
            default=str(base.crf),
        ).ask()
        if crf_str is None:
            raise typer.Abort()
        crf = int(crf_str.strip())
    else:
        vmaf_str = questionary.text(
            "Av1an 分镜目标 VMAF (推荐 93-96，95 为视觉透明):",
            default=str(base.target_vmaf),
        ).ask()
        if vmaf_str is None:
            raise typer.Abort()
        target_vmaf = float(vmaf_str.strip())

    verify_vmaf = questionary.confirm(
        "压制完成后计算 VMAF 画质得分进行验收？",
        default=base.verify_vmaf,
    ).ask()
    if verify_vmaf is None:
        raise typer.Abort()

    save_as_default = questionary.confirm(
        "是否将以上设置保存为本地默认配置 (vcomp.toml)？",
        default=False,
    ).ask()
    if save_as_default is None:
        raise typer.Abort()

    updated = base.model_copy(
        update={
            "mode": mode_val,
            "container": container_val,
            "content_type": content_val,
            "crf": crf,
            "target_vmaf": target_vmaf,
            "verify_vmaf": verify_vmaf,
        }
    )
    return updated, save_as_default


@app.command()
def compress(
    target: Annotated[Path, typer.Argument(help="待压缩的视频文件或目录路径", exists=True)],
    mode: Annotated[
        Optional[CompressionMode],
        typer.Option("--mode", "-m", help="压缩模式: practical (日常最实用) | ultimate (极致天花板)"),
    ] = None,
    container: Annotated[
        Optional[ContainerFormat],
        typer.Option("--container", "-c", help="输出容器格式: mp4 | mkv"),
    ] = None,
    content_type: Annotated[
        Optional[ContentType],
        typer.Option("--content", help="片源类型: live | anime | screen"),
    ] = None,
    crf: Annotated[
        Optional[int],
        typer.Option("--crf", min=10, max=50, help="practical 模式 CRF 值 (默认 22)"),
    ] = None,
    preset: Annotated[
        Optional[int],
        typer.Option("--preset", min=0, max=12, help="SVT-AV1 preset (默认 4)"),
    ] = None,
    target_vmaf: Annotated[
        Optional[float],
        typer.Option("--target-vmaf", min=80.0, max=99.0, help="ultimate 模式目标 VMAF (默认 95)"),
    ] = None,
    workers: Annotated[
        Optional[int],
        typer.Option("--workers", "-w", min=0, max=64, help="Av1an 并发 worker 数 (0=自动)"),
    ] = None,
    audio_bitrate: Annotated[
        Optional[int],
        typer.Option("--audio-bitrate", min=32, max=320, help="Opus 音频码率 kbps (默认 128)"),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option("--output-dir", "-o", help="指定输出目录 (默认在原目录下生成 compressed/)"),
    ] = None,
    replace: Annotated[
        Optional[bool],
        typer.Option("--replace", help="验收通过后替换原文件（默认不删除原片）"),
    ] = None,
    verify: Annotated[
        Optional[bool],
        typer.Option("--verify", help="压制后计算 VMAF 画质得分"),
    ] = None,
    force: Annotated[
        Optional[bool],
        typer.Option("--force", "-f", help="强制重压（不跳过已是低码率 AV1/HEVC 的文件）"),
    ] = None,
    recursive: Annotated[
        bool,
        typer.Option("--recursive/--no-recursive", help="扫描目录时是否递归子目录"),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="仅扫描预览，不实际执行压缩"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="跳过交互式菜单，直接使用配置文件和命令行参数"),
    ] = False,
) -> None:
    """压缩单个视频文件或整个目录。未指定 --mode 且在终端运行时会弹出交互式选择。"""
    cfg = load_config()

    # Apply explicit CLI overrides
    overrides: dict[str, object] = {}
    if mode is not None:
        overrides["mode"] = mode
    if container is not None:
        overrides["container"] = container
    if content_type is not None:
        overrides["content_type"] = content_type
    if crf is not None:
        overrides["crf"] = crf
    if preset is not None:
        overrides["preset"] = preset
    if target_vmaf is not None:
        overrides["target_vmaf"] = target_vmaf
    if workers is not None:
        overrides["av1an_workers"] = workers
    if audio_bitrate is not None:
        overrides["audio_bitrate_kbps"] = audio_bitrate
    if output_dir is not None:
        overrides["output_dir"] = str(output_dir)
    if replace is not None:
        overrides["replace_original"] = replace
    if verify is not None:
        overrides["verify_vmaf"] = verify
    if force is not None:
        overrides["force"] = force

    cfg = cfg.model_copy(update=overrides)

    # Launch interactive wizard if user didn't pass --mode or -y and is in a TTY
    if mode is None and not yes and sys.stdin.isatty():
        cfg, should_save = _run_interactive_wizard(cfg)
        if should_save:
            saved_path = save_config(cfg)
            console.print(f"[green]已保存默认配置到 {saved_path}[/green]")

    results = compress_batch(
        target.expanduser().resolve(),
        cfg,
        console=console,
        recursive=recursive,
        dry_run=dry_run,
    )
    if any(r.status == "failed" for r in results):
        raise typer.Exit(code=1)


@app.command()
def config(
    show: Annotated[bool, typer.Option("--show", help="显示当前生效的配置")] = False,
    edit: Annotated[bool, typer.Option("--edit", help="交互式修改并保存默认配置到 vcomp.toml")] = False,
) -> None:
    """查看或交互式修改默认配置 (vcomp.toml)。"""
    cfg = load_config()
    cfg_path = get_default_config_path()

    if edit or not show:
        if edit:
            updated, _ = _run_interactive_wizard(cfg)
            saved = save_config(updated)
            console.print(f"[green]配置已保存至 {saved}[/green]")
            return

    table = Table(title=f"当前配置 ({cfg_path})")
    table.add_column("配置项", style="cyan")
    table.add_column("当前值", style="bold")
    for k, v in cfg.model_dump().items():
        table.add_row(k, str(v))
    console.print(table)


def _check_ffmpeg_feature(flag: str, keyword: str) -> bool:
    if shutil.which("ffmpeg") is None:
        return False
    res = subprocess.run(["ffmpeg", "-hide_banner", flag], capture_output=True, text=True, check=False)
    return res.returncode == 0 and keyword in res.stdout


@app.command()
def doctor() -> None:
    """一键自检本机编码器与画质验证环境。"""
    checks = [
        ("ffmpeg", shutil.which("ffmpeg") is not None, "日常模式与 VMAF 必需"),
        ("ffprobe", shutil.which("ffprobe") is not None, "视频探测必需"),
        ("libsvtav1 (FFmpeg)", _check_ffmpeg_feature("-encoders", "libsvtav1"), "日常最实用模式必需"),
        ("libopus (FFmpeg)", _check_ffmpeg_feature("-encoders", "libopus"), "透明音频压缩必需"),
        ("libvmaf (FFmpeg)", _check_ffmpeg_feature("-filters", "libvmaf"), "VMAF 画质验证必需"),
        ("SvtAv1EncApp", shutil.which("SvtAv1EncApp") is not None, "极致天花板模式必需"),
        ("av1an", shutil.which("av1an") is not None, "极致天花板模式必需 (brew install av1an)"),
    ]

    table = Table(title=f"vcomp v{__version__} 环境自检")
    table.add_column("组件", style="bold")
    table.add_column("状态", justify="center")
    table.add_column("用途")

    all_ok = True
    for name, ok, desc in checks:
        status = "[green]✓ 可用[/green]" if ok else "[red]✗ 缺失[/red]"
        if not ok:
            all_ok = False
        table.add_row(name, status, desc)

    console.print(table)
    if all_ok:
        console.print("[bold green]全部组件就绪！日常最实用与极致天花板两种模式均可直接运行。[/bold green]")
    else:
        console.print("[yellow]存在缺失组件，请根据提示补装后再使用对应模式。[/yellow]")
        raise typer.Exit(code=1)


def main() -> None:
    app()
