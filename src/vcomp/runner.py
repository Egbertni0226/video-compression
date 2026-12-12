"""Batch orchestration, 7-step auto pipeline, safe atomic placement, and Rich reporting."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from vcomp.config import CompressionMode, VcompConfig
from vcomp.encoders.av1an_av1 import encode_ultimate
from vcomp.encoders.ffmpeg_av1 import encode_practical
from vcomp.planner import AdaptivePlan, build_adaptive_plan
from vcomp.probe import discover_videos, probe_video, should_skip
from vcomp.searcher import search_optimal_crf
from vcomp.triage import run_triage
from vcomp.verifier import verify_output


class TaskResult(BaseModel):
    """Outcome of processing a single video file."""

    input_path: Path
    output_path: Path | None = None
    status: Literal["compressed", "skipped", "failed", "dry_run"]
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


def _preserve_timestamps(src: Path, dst: Path) -> None:
    st = src.stat()
    os.utime(dst, (st.st_atime, st.st_mtime))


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
    """Probe, (optionally triage/plan/search), encode, verify, and atomically finalize."""
    try:
        info = probe_video(input_path)
    except Exception as exc:
        return TaskResult(
            input_path=input_path,
            status="failed",
            reason=f"探测失败: {exc}",
        )

    skip, skip_reason = should_skip(info, force=config.force)
    if skip:
        return TaskResult(
            input_path=input_path,
            status="skipped",
            reason=skip_reason,
            original_size_bytes=info.size_bytes,
        )

    effective_cfg = config
    plan: AdaptivePlan | None = None

    if config.mode == CompressionMode.AUTO:
        console.print(f"[dim]  ② 正在执行轻量体检 (YDIF / 黑边 / Wavelet-MAD 噪点 σ)...[/dim]")
        triage = run_triage(info)
        console.print(
            f"[dim]     完成 ({triage.elapsed_seconds:.2f}s): "
            f"YDIF中位={triage.ydif_median}, 空间梯度={triage.spatial_energy}, "
            f"平坦区={triage.flat_ratio*100:.0f}%, 噪点σ={triage.noise_sigma}, "
            f"切镜={triage.scene_cuts_per_min}/m, 画像={triage.detected_content}[/dim]"
        )
        plan = build_adaptive_plan(info, triage, config, user_overrides=user_overrides)
        _print_decision_trace(plan, console)
        effective_cfg = plan.effective_config

    if dry_run:
        note = (
            f"范式={plan.paradigm}, 预设CRF={effective_cfg.crf}, fgs={effective_cfg.film_grain}"
            if plan is not None
            else f"{info.video_codec} {info.width}x{info.height} {info.video_bitrate_kbps:.0f} kbps"
        )
        return TaskResult(
            input_path=input_path,
            output_path=output_path,
            status="dry_run",
            reason=note,
            original_size_bytes=info.size_bytes,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(
        f".{output_path.stem}.vcomp_tmp.{effective_cfg.container.value}"
    )

    t0 = time.perf_counter()
    try:
        # Step 5: Paradigm B closed-loop sample CRF search
        if plan is not None and plan.paradigm == "B_sample_search":
            target_val = (
                plan.target_xpsnr if effective_cfg.search_metric == "xpsnr" else plan.target_vmaf
            )
            console.print(
                f"[bold cyan]⑤ 抽样闭环二分搜 CRF[/bold cyan] "
                f"(目标 {effective_cfg.search_metric.upper()} ≥ {target_val})..."
            )
            search_res = search_optimal_crf(
                info,
                plan,
                on_probe=lambda pt: console.print(
                    f"[dim]     探针 CRF {pt.crf:2d} → {pt.metric.upper()}={pt.score:.2f} | "
                    f"外推全片 {pt.est_full_mb:.1f} MB ({pt.est_percent:.1f}%) | {pt.elapsed_seconds:.1f}s[/dim]"
                ),
            )
            if search_res.aborted_by_size_cap:
                return TaskResult(
                    input_path=input_path,
                    status="skipped",
                    reason=(
                        f"抽样预测体积 {search_res.est_full_mb:.1f} MB "
                        f"({search_res.est_percent:.1f}% > 上限 {effective_cfg.max_encoded_percent:.0f}%)，已中止"
                    ),
                    original_size_bytes=info.size_bytes,
                    elapsed_seconds=time.perf_counter() - t0,
                )
            effective_cfg = effective_cfg.model_copy(update={"crf": search_res.best_crf})
            console.print(
                f"[bold green]     ★ 锁定 CRF {search_res.best_crf}[/bold green] "
                f"({search_res.metric.upper()}={search_res.best_score:.2f}, "
                f"预计 {search_res.est_full_mb:.1f} MB)"
            )

        # Step 6: Execute encoding
        use_ultimate = effective_cfg.mode == CompressionMode.ULTIMATE or (
            plan is not None and plan.paradigm == "C_av1an"
        )
        if not use_ultimate:
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold cyan]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                console=console,
                transient=True,
            ) as progress:
                task_id = progress.add_task(
                    f"⑥ 压制 {input_path.name} (CRF {effective_cfg.crf})", total=100.0
                )
                encode_practical(
                    input_path,
                    tmp_path,
                    info,
                    effective_cfg,
                    on_progress=lambda pct: progress.update(task_id, completed=pct),
                )
        else:
            console.print(
                f"[bold magenta]▶ Av1an 极致压制[/bold magenta] {input_path.name} "
                f"(目标 VMAF {effective_cfg.target_vmaf}, workers={effective_cfg.resolved_workers()})"
            )
            encode_ultimate(input_path, tmp_path, info, effective_cfg)

        # Step 7: Verification & atomic commit
        if effective_cfg.verify_vmaf:
            console.print(f"[dim]  ⑦ 正在计算 VMAF 画质得分: {input_path.name}...[/dim]")

        vr = verify_output(info, tmp_path, run_vmaf=effective_cfg.verify_vmaf)
        elapsed = time.perf_counter() - t0

        if not vr.valid or vr.output_info is None:
            if tmp_path.exists():
                tmp_path.unlink()
            return TaskResult(
                input_path=input_path,
                status="skipped",
                reason=f"验收未通过，已放弃覆盖: {vr.reason}",
                original_size_bytes=info.size_bytes,
                elapsed_seconds=elapsed,
            )

        _preserve_timestamps(input_path, tmp_path)

        if effective_cfg.replace_original:
            shutil.move(str(tmp_path), str(output_path))
            if output_path.resolve() != input_path.resolve() and input_path.exists():
                input_path.unlink()
        else:
            shutil.move(str(tmp_path), str(output_path))

        return TaskResult(
            input_path=input_path,
            output_path=output_path,
            status="compressed",
            original_size_bytes=info.size_bytes,
            compressed_size_bytes=vr.output_info.size_bytes,
            elapsed_seconds=elapsed,
            vmaf_score=vr.vmaf_score,
        )

    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        return TaskResult(
            input_path=input_path,
            status="failed",
            reason=str(exc),
            original_size_bytes=info.size_bytes,
            elapsed_seconds=time.perf_counter() - t0,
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
