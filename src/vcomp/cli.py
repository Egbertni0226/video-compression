"""Command-line and interactive interface for vcomp."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional

import questionary
import typer
from rich.console import Console
from rich.table import Table

from vcomp import __version__
from vcomp.config import (
    CompressionMode,
    ContainerFormat,
    ContentType,
    QualityTier,
    VcompConfig,
    get_default_config_path,
    load_config,
    save_config,
)
from vcomp.deps import ensure_local_bin_on_path, install_missing_dependencies, run_doctor
from vcomp.runner import compress_batch

app = typer.Typer(
    name="vcomp",
    help="自适应 AV1 视频压缩工具（支持智能自适应 auto / 日常实用 practical / 极致分镜 ultimate）",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _run_interactive_wizard(base: VcompConfig) -> tuple[VcompConfig, bool]:
    """Prompt the user interactively for mode, quality tier, container, and options."""
    mode_val = questionary.select(
        "请选择压缩模式:",
        choices=[
            questionary.Choice(
                "智能自适应 (推荐) — 自动体检 + 四层锁参数 + 抽样闭环搜最佳 CRF",
                value=CompressionMode.AUTO,
            ),
            questionary.Choice(
                "日常最实用 — 手动指定 FFmpeg SVT-AV1 10-bit CRF",
                value=CompressionMode.PRACTICAL,
            ),
            questionary.Choice(
                "极致天花板 — Av1an 分镜目标质量 VMAF (耗时 3-5x)",
                value=CompressionMode.ULTIMATE,
            ),
        ],
        default=base.mode,
    ).ask()
    if mode_val is None:
        raise typer.Abort()

    quality_tier = base.quality_tier
    if mode_val == CompressionMode.AUTO:
        quality_tier = questionary.select(
            "请选择画质/空间取舍档位:",
            choices=[
                questionary.Choice("均衡无损感 (推荐) — VMAF ~94 / XPSNR ~39.5 dB", value=QualityTier.BALANCED),
                questionary.Choice("收藏透明档 — VMAF ~95 / XPSNR ~41.0 dB", value=QualityTier.ARCHIVAL),
                questionary.Choice("省空间档 — VMAF ~92 / XPSNR ~37.5 dB", value=QualityTier.COMPACT),
                questionary.Choice("极限瘦身档 — VMAF ~89 / XPSNR ~35.5 dB", value=QualityTier.EXTREME),
            ],
            default=base.quality_tier,
        ).ask()
        if quality_tier is None:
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

    content_val = base.content_type
    crf = base.crf
    target_vmaf = base.target_vmaf

    if mode_val != CompressionMode.AUTO:
        content_val = questionary.select(
            "请选择片源类型:",
            choices=[
                questionary.Choice("实拍 / 影视 / 短视频", value=ContentType.LIVE),
                questionary.Choice("动漫 / 2D 动画 (关闭颗粒合成)", value=ContentType.ANIME),
                questionary.Choice("录屏 / 网课 / PPT (启用屏幕模式)", value=ContentType.SCREEN),
            ],
            default=base.content_type,
        ).ask()
        if content_val is None:
            raise typer.Abort()

        if mode_val == CompressionMode.PRACTICAL:
            crf_str = questionary.text(
                "SVT-AV1 CRF 值 (推荐 26-36，越小画质越高):",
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
        "压制完成后计算全片 VMAF 画质得分进行验收？",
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
            "quality_tier": quality_tier,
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
        typer.Option("--mode", "-m", help="压缩模式: auto (智能自适应) | practical | ultimate"),
    ] = None,
    quality: Annotated[
        Optional[QualityTier],
        typer.Option("--quality", "-q", help="auto 模式画质档位: archival | balanced | compact | extreme"),
    ] = None,
    metric: Annotated[
        Optional[Literal["xpsnr", "vmaf"]],
        typer.Option("--metric", help="auto 抽样搜 CRF 指标: xpsnr (快) | vmaf"),
    ] = None,
    container: Annotated[
        Optional[ContainerFormat],
        typer.Option("--container", "-c", help="输出容器格式: mp4 | mkv"),
    ] = None,
    content_type: Annotated[
        Optional[ContentType],
        typer.Option("--content", help="手动覆盖片源类型: live | anime | screen"),
    ] = None,
    crf: Annotated[
        Optional[int],
        typer.Option("--crf", min=10, max=55, help="手动锁定 SVT-AV1 CRF 值"),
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
        typer.Option("--audio-bitrate", min=24, max=320, help="手动覆盖 Opus 音频码率 kbps"),
    ] = None,
    auto_crop: Annotated[
        Optional[bool],
        typer.Option("--auto-crop/--no-auto-crop", help="auto 模式是否自动裁切检测到的黑边"),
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
        typer.Option("--verify", help="压制后计算全片 VMAF 画质得分"),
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
        typer.Option("--dry-run", help="仅运行体检与参数规划预览，不实际压制"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="跳过交互式菜单，直接使用配置文件和命令行参数"),
    ] = False,
) -> None:
    """压缩单个视频文件或整个目录。支持 7 步智能自适应 (--mode auto)。"""
    cfg = load_config()

    overrides: dict[str, object] = {}
    explicit_keys: set[str] = set()

    if mode is not None:
        overrides["mode"] = mode
    if quality is not None:
        overrides["quality_tier"] = quality
    if metric is not None:
        overrides["search_metric"] = metric
    if container is not None:
        overrides["container"] = container
    if content_type is not None:
        overrides["content_type"] = content_type
        explicit_keys.add("content_type")
    if crf is not None:
        overrides["crf"] = crf
        explicit_keys.add("crf")
    if preset is not None:
        overrides["preset"] = preset
        explicit_keys.add("preset")
    if target_vmaf is not None:
        overrides["target_vmaf"] = target_vmaf
    if workers is not None:
        overrides["av1an_workers"] = workers
    if audio_bitrate is not None:
        overrides["audio_bitrate_kbps"] = audio_bitrate
        explicit_keys.add("audio_bitrate_kbps")
    if auto_crop is not None:
        overrides["auto_crop"] = auto_crop
    if output_dir is not None:
        overrides["output_dir"] = str(output_dir)
    if replace is not None:
        overrides["replace_original"] = replace
    if verify is not None:
        overrides["verify_vmaf"] = verify
    if force is not None:
        overrides["force"] = force

    cfg = cfg.model_copy(update=overrides)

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
        user_overrides=explicit_keys,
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


@app.command()
def doctor() -> None:
    """一键自检本机编码器、体检滤镜与画质验证环境。"""
    report = run_doctor()

    table = Table(title=f"vcomp v{__version__} 环境自检")
    table.add_column("组件", style="bold")
    table.add_column("状态", justify="center")
    table.add_column("用途")

    for item in report["items"]:
        status = "[green]✓ 可用[/green]" if item["ok"] else "[red]✗ 缺失[/red]"
        table.add_row(item["name"], status, item["purpose"])

    console.print(table)
    if report["all_ok"]:
        console.print("[bold green]全部组件就绪！auto / practical / ultimate 三种模式均可直接运行。[/bold green]")
    elif report["core_ok"]:
        console.print("[yellow]核心组件已就绪 (auto / practical 可用)，仅缺少可选的 ultimate 分镜组件。[/yellow]")
    else:
        console.print("[yellow]存在缺失核心组件，请根据提示补装后再使用。[/yellow]")
        raise typer.Exit(code=1)


@app.command()
def setup(
    all_tools: Annotated[
        bool,
        typer.Option("--all", help="同时安装 ultimate 分镜模式所需的 av1an 与 SvtAv1EncApp"),
    ] = False,
) -> None:
    """一键自动下载并配置缺失的底层音视频组件（支持 Windows 与 macOS，免改系统 PATH）。"""
    ensure_local_bin_on_path()
    try:
        res = install_missing_dependencies(
            include_ultimate=all_tools,
            on_progress=lambda msg: console.print(f"[cyan]•[/cyan] {msg}"),
        )
    except Exception as exc:
        console.print(f"[bold red]安装失败:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if res["ok"]:
        console.print(f"[bold green]依赖已全部就绪！[/bold green] (本地工具目录: {res['bin_dir']})")
    else:
        console.print(
            f"[yellow]仍有未自动装齐的可选组件: {', '.join(res['still_missing'])}[/yellow]"
        )
    doctor()


@app.command()
def history(
    limit: Annotated[int, typer.Option("--limit", "-n", help="显示最近 N 条执行记录")] = 20,
    status: Annotated[str | None, typer.Option("--status", help="按状态过滤: compressed/skipped/failed/cancelled")] = None,
) -> None:
    """查看 SQLite 中记录的历史压缩执行数据。"""
    from vcomp.history import get_history_db_path, list_compression_runs

    db_path = get_history_db_path()
    runs = list_compression_runs(limit=limit, status=status)
    console.print(f"[dim]数据库路径: {db_path}[/dim]")
    if not runs:
        console.print("[yellow]暂无历史压缩记录。[/yellow]")
        return

    table = Table(title=f"vcomp 执行历史（最近 {len(runs)} 条）")
    table.add_column("ID", justify="right", style="dim")
    table.add_column("时间", style="dim")
    table.add_column("文件", style="bold")
    table.add_column("状态", justify="center")
    table.add_column("原→压后", justify="right")
    table.add_column("缩减", justify="right")
    table.add_column("CRF", justify="right")
    table.add_column("VMAF", justify="right")
    table.add_column("耗时", justify="right")

    for r in runs:
        orig_mb = (r["original_size_bytes"] or 0) / (1024 * 1024)
        comp_mb = (r["compressed_size_bytes"] or 0) / (1024 * 1024)
        size_str = f"{orig_mb:.1f}→{comp_mb:.1f}M" if comp_mb > 0 else f"{orig_mb:.1f}M"
        red_str = f"-{r['reduction_pct']:.1f}%" if r["reduction_pct"] > 0 else "-"
        crf_str = str(r["final_crf"]) if r["final_crf"] is not None else "-"
        vmaf_str = f"{r['vmaf_score']:.2f}" if r["vmaf_score"] is not None else "-"
        created = str(r["created_at"])[5:16].replace("T", " ")
        table.add_row(
            str(r["id"]),
            created,
            str(r["input_name"]),
            str(r["status"]),
            size_str,
            red_str,
            crf_str,
            vmaf_str,
            f"{r['elapsed_seconds']:.1f}s",
        )
    console.print(table)


@app.command()
def ui(
    host: Annotated[str, typer.Option("--host", help="监听地址")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="监听端口")] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="启动时不自动打开浏览器")] = False,
) -> None:
    """启动本地 vcomp Studio 可视化 Web 工作台。"""
    import threading
    import webbrowser
    import uvicorn
    from vcomp.web.app import create_app

    url = f"http://{host}:{port}"
    console.print(f"[bold cyan]vcomp Studio[/bold cyan] 已启动：[link={url}]{url}[/link]")
    if not no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


def main() -> None:
    ensure_local_bin_on_path()
    app()
