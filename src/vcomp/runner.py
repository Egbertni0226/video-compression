"""Batch CLI orchestration and Rich reporting powered by the shared 7-step pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from vcomp.config import CompressionMode, VcompConfig
from vcomp.pipeline import PipelineCallbacks, execute_video_pipeline
from vcomp.planner import AdaptivePlan
from vcomp.probe import discover_videos
from vcomp.searcher import ProbePoint, SearchResult
from vcomp.triage import TriageReport


class TaskResult(BaseModel):
    """Outcome of processing a single video file."""

    input_path: Path
    output_path: Path | None = None
    status: Literal["compressed", "skipped", "failed", "dry_run", "cancelled"]
    reason: str = ""
    original_size_bytes: int = 0
    compressed_size_bytes: int = 0
    elapsed_seconds: float = 0.0
    vmaf_score: float | None = None

    @property
    def reduction_pct(self) -> float:
        if self.original_size_bytes <= 0 or self.compressed_size_bytes <= 0:
            return 0.0
        return (1.0 - self.compressed_size_bytes / self.original_size_bytes) * 100.0


def resolve_output_path(
    input_path: Path,
    root_dir: Path | None,
    config: VcompConfig,
) -> Path:
    """Compute final output path based on config output_dir / replace_original settings."""
    ext = f".{config.container.value}"
    if config.output_dir:
        out_root = Path(config.output_dir).expanduser().resolve()
        if root_dir is not None:
            rel = input_path.relative_to(root_dir)
            return (out_root / rel).with_suffix(ext)
        return out_root / f"{input_path.stem}{ext}"

    if config.replace_original:
        return input_path.with_suffix(ext)

    if root_dir is not None:
        rel = input_path.relative_to(root_dir)
        return (root_dir / "compressed" / rel).with_suffix(ext)

    return input_path.parent / "compressed" / f"{input_path.stem}{ext}"


def _print_decision_trace(plan: AdaptivePlan, console: Console) -> None:
    owner_labels = {
        "encoder_native": "[green]编码器原生[/green]",
        "vcomp_table": "[magenta]自研策略表[/magenta]",
        "vcomp_heuristic": "[cyan]自研启发式[/cyan]",
        "user_override": "[yellow]用户覆盖[/yellow]",
    }
    table = Table(title="③ 四层参数决策追踪单 (DecisionTrace)", show_lines=False)
    table.add_column("参数项", style="bold")
    table.add_column("锁定值", style="cyan")
    table.add_column("负责方", justify="center")
    table.add_column("层级", justify="center")
    table.add_column("依据说明", overflow="fold")

    for entry in plan.traces:
        table.add_row(
            entry.knob,
            entry.value,
            owner_labels[entry.owner],
            entry.layer,
            entry.reason,
        )
    console.print(table)
    console.print(f"[bold yellow]④ 范式路由:[/bold yellow] {plan.paradigm_reason}")


def compress_single(
    input_path: Path,
    output_path: Path,
    config: VcompConfig,
    console: Console,
    dry_run: bool = False,
    user_overrides: set[str] | None = None,
) -> TaskResult:
    """Execute the shared 7-step compression pipeline with Rich terminal output."""
    progress: Progress | None = None
    task_id: TaskID | None = None

    def _stop_progress() -> None:
        nonlocal progress, task_id
        if progress is not None:
            progress.stop()
            progress = None
            task_id = None

    def _on_triage_start(_info: object) -> None:
        console.print("[dim]  ② 正在执行轻量体检 (YDIF / 黑边 / Wavelet-MAD 噪点 σ)...[/dim]")

    def _on_triage_done(triage: TriageReport) -> None:
        console.print(
            f"[dim]     完成 ({triage.elapsed_seconds:.2f}s): "
            f"YDIF中位={triage.ydif_median}, 空间梯度={triage.spatial_energy}, "
            f"平坦区={triage.flat_ratio*100:.0f}%, 噪点σ={triage.noise_sigma}, "
            f"切镜={triage.scene_cuts_per_min}/m, 画像={triage.detected_content}[/dim]"
        )

    def _on_plan_done(plan: AdaptivePlan) -> None:
        _print_decision_trace(plan, console)

    def _on_search_start(plan: AdaptivePlan, eff_cfg: VcompConfig) -> None:
        target_val = plan.target_xpsnr if eff_cfg.search_metric == "xpsnr" else plan.target_vmaf
        console.print(
            f"[bold cyan]⑤ 抽样闭环二分搜 CRF[/bold cyan] "
            f"(目标 {eff_cfg.search_metric.upper()} ≥ {target_val})..."
        )

    def _on_probe(pt: ProbePoint) -> None:
        min_part = f" (最差段={pt.min_score:.2f})" if pt.min_score is not None else ""
        console.print(
            f"[dim]     探针 CRF {pt.crf:2d} → {pt.metric.upper()}={pt.score:.2f}{min_part} | "
            f"外推全片 {pt.est_full_mb:.1f} MB ({pt.est_percent:.1f}%) | {pt.elapsed_seconds:.1f}s[/dim]"
        )

    def _on_search_done(sr: SearchResult) -> None:
        console.print(
            f"[bold green]     ★ 锁定 CRF {sr.best_crf}[/bold green] "
            f"({sr.metric.upper()}={sr.best_score:.2f}, 预计 {sr.est_full_mb:.1f} MB)"
        )

    def _on_encode_start(_cmd: list[str], eff_cfg: VcompConfig, plan: AdaptivePlan | None) -> None:
        nonlocal progress, task_id
        use_ultimate = eff_cfg.mode == CompressionMode.ULTIMATE or (
            plan is not None and plan.paradigm == "C_av1an"
        )
        if use_ultimate:
            console.print(
                f"[bold magenta]▶ Av1an 极致压制[/bold magenta] {input_path.name} "
                f"(目标 VMAF {eff_cfg.target_vmaf}, workers={eff_cfg.resolved_workers()})"
            )
        else:
            progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
                transient=True,
            )
            progress.start()
            task_id = progress.add_task(f"⑥ 压制 {input_path.name} (CRF {eff_cfg.crf})", total=100.0)

    def _on_encode_progress(pct: float) -> None:
        if progress is not None and task_id is not None:
            progress.update(task_id, completed=pct)

    def _on_verify_start(eff_cfg: VcompConfig) -> None:
        _stop_progress()
        if eff_cfg.verify_vmaf:
            console.print(f"[dim]  ⑦ 正在计算 VMAF 画质得分: {input_path.name}...[/dim]")

    try:
        outcome = execute_video_pipeline(
            input_path,
            output_path,
            config,
            user_overrides=user_overrides,
            dry_run=dry_run,
            callbacks=PipelineCallbacks(
                on_triage_start=_on_triage_start,
                on_triage_done=_on_triage_done,
                on_plan_done=_on_plan_done,
                on_search_start=_on_search_start,
                on_probe=_on_probe,
                on_search_done=_on_search_done,
                on_encode_start=_on_encode_start,
                on_encode_progress=_on_encode_progress,
                on_verify_start=_on_verify_start,
            ),
        )
    finally:
        _stop_progress()

    return TaskResult(
        input_path=outcome.input_path,
        output_path=outcome.output_path,
        status=outcome.status,
        reason=outcome.reason,
        original_size_bytes=outcome.original_size_bytes,
        compressed_size_bytes=outcome.compressed_size_bytes,
        elapsed_seconds=outcome.elapsed_seconds,
        vmaf_score=outcome.vmaf_score,
    )


def _format_mb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.2f} MB" if size_bytes > 0 else "-"


def _format_duration(seconds: float) -> str:
    if seconds <= 0:
        return "-"
    mins, secs = divmod(int(seconds), 60)
    if mins > 0:
        return f"{mins}m{secs:02d}s"
    return f"{seconds:.1f}s"


def print_summary_table(results: list[TaskResult], console: Console) -> None:
    """Render a Rich summary table of batch compression outcomes."""
    table = Table(title="压缩结果汇总", show_lines=False)
    table.add_column("文件", style="bold", overflow="fold")
    table.add_column("状态", justify="center")
    table.add_column("原体积", justify="right")
    table.add_column("压制后", justify="right")
    table.add_column("缩减", justify="right")
    table.add_column("耗时", justify="right")
    table.add_column("VMAF", justify="right")
    table.add_column("说明", overflow="fold")

    status_styles = {
        "compressed": "[green]完成[/green]",
        "skipped": "[yellow]跳过[/yellow]",
        "failed": "[red]失败[/red]",
        "dry_run": "[cyan]预览[/cyan]",
        "cancelled": "[yellow]已取消[/yellow]",
    }

    total_orig = 0
    total_comp = 0
    for r in results:
        if r.status == "compressed":
            total_orig += r.original_size_bytes
            total_comp += r.compressed_size_bytes

        vmaf_str = f"{r.vmaf_score:.2f}" if r.vmaf_score is not None else "-"
        red_str = f"-{r.reduction_pct:.1f}%" if r.status == "compressed" else "-"
        note = str(r.output_path.name) if r.status == "compressed" and r.output_path else r.reason

        table.add_row(
            r.input_path.name,
            status_styles[r.status],
            _format_mb(r.original_size_bytes),
            _format_mb(r.compressed_size_bytes),
            red_str,
            _format_duration(r.elapsed_seconds),
            vmaf_str,
            note,
        )

    console.print(table)

    if total_orig > 0 and total_comp > 0:
        saved_mb = (total_orig - total_comp) / (1024 * 1024)
        saved_pct = (1.0 - total_comp / total_orig) * 100.0
        console.print(
            f"[bold green]总计节省 {saved_mb:.2f} MB (-{saved_pct:.1f}%)[/bold green] "
            f"({_format_mb(total_orig)} → {_format_mb(total_comp)})"
        )


def compress_batch(
    target: Path,
    config: VcompConfig,
    console: Console,
    recursive: bool = True,
    dry_run: bool = False,
    user_overrides: set[str] | None = None,
) -> list[TaskResult]:
    """Discover and process a single video or directory of videos."""
    videos = discover_videos(target, recursive=recursive)
    if not videos:
        console.print(f"[yellow]未在 {target} 找到可处理的视频文件。[/yellow]")
        return []

    root_dir = target if target.is_dir() else None
    tier_info = f" | 档位: [bold]{config.quality_tier.value}[/bold]" if config.mode == CompressionMode.AUTO else ""
    console.print(
        f"共发现 [bold]{len(videos)}[/bold] 个视频 | "
        f"模式: [bold cyan]{config.mode.value}[/bold cyan]{tier_info} | "
        f"容器: [bold].{config.container.value}[/bold]"
    )

    results: list[TaskResult] = []
    for idx, video_path in enumerate(videos, start=1):
        out_path = resolve_output_path(video_path, root_dir, config)
        console.print(f"\n[dim][{idx}/{len(videos)}][/dim] {video_path.name}")
        res = compress_single(
            video_path,
            out_path,
            config,
            console,
            dry_run=dry_run,
            user_overrides=user_overrides,
        )
        results.append(res)

    console.print()
    print_summary_table(results, console)
    return results
