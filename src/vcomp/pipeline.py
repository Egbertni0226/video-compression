"""Unified, UI-agnostic 7-step video compression pipeline shared by CLI and Web Studio."""

from __future__ import annotations

import os
import shlex
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vcomp.config import CompressionMode, VcompConfig
from vcomp.encoders.av1an_av1 import build_av1an_command, encode_ultimate
from vcomp.encoders.ffmpeg_av1 import ProcessCallback, build_ffmpeg_command, encode_practical
from vcomp.history import record_compression_run
from vcomp.planner import AdaptivePlan, build_adaptive_plan
from vcomp.probe import VideoInfo, probe_video, should_skip
from vcomp.searcher import ProbePoint, SearchResult, search_optimal_crf
from vcomp.triage import TriageReport, run_triage
from vcomp.verifier import verify_output

PipelineStatus = Literal["compressed", "skipped", "failed", "dry_run", "cancelled"]


class PipelineOutcome(BaseModel):
    """Structured result of executing the 7-step compression pipeline on one video."""

    input_path: Path
    output_path: Path | None = None
    status: PipelineStatus
    reason: str = ""
    original_size_bytes: int = 0
    compressed_size_bytes: int = 0
    elapsed_seconds: float = 0.0
    vmaf_score: float | None = None
    triage: TriageReport | None = None
    plan: AdaptivePlan | None = None
    search_result: SearchResult | None = None
    effective_config: VcompConfig | None = None

    @property
    def reduction_pct(self) -> float:
        if self.original_size_bytes <= 0 or self.compressed_size_bytes <= 0:
            return 0.0
        return (1.0 - self.compressed_size_bytes / self.original_size_bytes) * 100.0


@dataclass
class PipelineCallbacks:
    """Optional lifecycle hooks allowing CLI (Rich) and Web Studio (WS) to observe one shared engine."""

    on_skip: Callable[[VideoInfo, str], None] | None = None
    on_triage_start: Callable[[VideoInfo], None] | None = None
    on_triage_done: Callable[[TriageReport], None] | None = None
    on_plan_done: Callable[[AdaptivePlan], None] | None = None
    on_search_start: Callable[[AdaptivePlan, VcompConfig], None] | None = None
    on_probe: Callable[[ProbePoint], None] | None = None
    on_search_done: Callable[[SearchResult], None] | None = None
    on_encode_start: Callable[[list[str], VcompConfig, AdaptivePlan | None], None] | None = None
    on_encode_progress: Callable[[float], None] | None = None
    on_verify_start: Callable[[VcompConfig], None] | None = None
    on_process: ProcessCallback | None = None


def _preserve_timestamps(src: Path, dst: Path) -> None:
    st = src.stat()
    os.utime(dst, (st.st_atime, st.st_mtime))


def execute_video_pipeline(
    input_path: Path,
    output_path: Path,
    config: VcompConfig,
    *,
    info: VideoInfo | None = None,
    cached_triage: TriageReport | None = None,
    user_overrides: set[str] | None = None,
    system_ram_gb: float | None = None,
    dry_run: bool = False,
    cancel_event: threading.Event | None = None,
    callbacks: PipelineCallbacks | None = None,
    source: str = "cli",
    record_history: bool = True,
    history_db_path: Path | None = None,
    logs_provider: Callable[[], list[str]] | None = None,
) -> PipelineOutcome:
    """Run the complete 7-step compression pipeline with atomic commit, safe rollback, and SQLite logging."""
    cb = callbacks or PipelineCallbacks()
    created_at = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    cmd_preview: list[str] = []

    def _record_and_return(outcome: PipelineOutcome) -> PipelineOutcome:
        if record_history and not dry_run:
            try:
                cmd_str = " ".join(shlex.quote(x) for x in cmd_preview) if cmd_preview else ""
                collected_logs = logs_provider() if logs_provider is not None else None
                record_compression_run(
                    input_path=input_path,
                    output_path=outcome.output_path,
                    status=outcome.status,
                    reason=outcome.reason,
                    source=source,
                    created_at=created_at,
                    elapsed_seconds=outcome.elapsed_seconds,
                    original_size_bytes=outcome.original_size_bytes,
                    compressed_size_bytes=outcome.compressed_size_bytes,
                    vmaf_score=outcome.vmaf_score,
                    info=info,
                    triage=outcome.triage,
                    plan=outcome.plan,
                    search_result=outcome.search_result,
                    effective_config=outcome.effective_config or config,
                    command_line=cmd_str,
                    logs=collected_logs,
                    db_path=history_db_path,
                )
            except Exception:
                # Never fail a compression job due to history DB write errors
                pass
        return outcome

    # Step 1: Probe & smart skip
    if info is None:
        try:
            info = probe_video(input_path)
        except Exception as exc:
            return _record_and_return(
                PipelineOutcome(
                    input_path=input_path,
                    status="failed",
                    reason=f"探测失败: {exc}",
                )
            )

    skip, skip_reason = should_skip(info, force=config.force)
    if skip:
        if cb.on_skip is not None:
            cb.on_skip(info, skip_reason)
        return _record_and_return(
            PipelineOutcome(
                input_path=input_path,
                status="skipped",
                reason=skip_reason,
                original_size_bytes=info.size_bytes,
            )
        )

    t0 = time.perf_counter()
    eff_cfg = config
    triage: TriageReport | None = None
    plan: AdaptivePlan | None = None
    search_res: SearchResult | None = None
    tmp_path = output_path.with_name(f".{output_path.stem}.vcomp_tmp.{config.container.value}")

    try:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("任务已手动停止")

        # Steps 2, 3 & 4: Triage -> 4-Layer Planner -> Paradigm Router (auto mode)
        if config.mode == CompressionMode.AUTO:
            if cb.on_triage_start is not None:
                cb.on_triage_start(info)
            triage = cached_triage if cached_triage is not None else run_triage(info)
            if cb.on_triage_done is not None:
                cb.on_triage_done(triage)

            plan = build_adaptive_plan(
                info,
                triage,
                config,
                user_overrides=user_overrides,
                system_ram_gb=system_ram_gb,
            )
            eff_cfg = plan.effective_config
            if cb.on_plan_done is not None:
                cb.on_plan_done(plan)

        if dry_run:
            note = (
                f"范式={plan.paradigm}, 预设CRF={eff_cfg.crf}, fgs={eff_cfg.film_grain}"
                if plan is not None
                else f"{info.video_codec} {info.width}x{info.height} {info.video_bitrate_kbps:.0f} kbps"
            )
            return PipelineOutcome(
                input_path=input_path,
                output_path=output_path,
                status="dry_run",
                reason=note,
                original_size_bytes=info.size_bytes,
                triage=triage,
                plan=plan,
                effective_config=eff_cfg,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(
            f".{output_path.stem}.vcomp_tmp.{eff_cfg.container.value}"
        )

        # Step 5: Paradigm B closed-loop sample CRF search
        if plan is not None and plan.paradigm == "B_sample_search":
            if cb.on_search_start is not None:
                cb.on_search_start(plan, eff_cfg)
            search_res = search_optimal_crf(
                info,
                plan,
                on_probe=cb.on_probe,
                cancel_event=cancel_event,
                on_process=cb.on_process,
            )
            if search_res.aborted_by_size_cap:
                return _record_and_return(
                    PipelineOutcome(
                        input_path=input_path,
                        status="skipped",
                        reason=(
                            f"抽样预测体积 {search_res.est_full_mb:.1f} MB "
                            f"({search_res.est_percent:.1f}% > 上限 {eff_cfg.max_encoded_percent:.0f}%)，已中止"
                        ),
                        original_size_bytes=info.size_bytes,
                        elapsed_seconds=round(time.perf_counter() - t0, 1),
                        triage=triage,
                        plan=plan,
                        search_result=search_res,
                        effective_config=eff_cfg,
                    )
                )
            eff_cfg = eff_cfg.model_copy(update={"crf": search_res.best_crf})
            if cb.on_search_done is not None:
                cb.on_search_done(search_res)

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("任务已手动停止")

        # Step 6: Execute encoding
        use_ultimate = eff_cfg.mode == CompressionMode.ULTIMATE or (
            plan is not None and plan.paradigm == "C_av1an"
        )
        if use_ultimate:
            av1an_tmp_dir = tmp_path.parent / ".vcomp_tmp" / f"{input_path.stem}_av1an"
            cmd_preview = build_av1an_command(input_path, tmp_path, av1an_tmp_dir, info, eff_cfg)
        else:
            cmd_preview = build_ffmpeg_command(input_path, tmp_path, info, eff_cfg)
        if cb.on_encode_start is not None:
            cb.on_encode_start(cmd_preview, eff_cfg, plan)

        if not use_ultimate:
            encode_practical(
                input_path,
                tmp_path,
                info,
                eff_cfg,
                on_progress=cb.on_encode_progress,
                cancel_event=cancel_event,
                on_process=cb.on_process,
            )
        else:
            encode_ultimate(
                input_path,
                tmp_path,
                info,
                eff_cfg,
                cancel_event=cancel_event,
                on_process=cb.on_process,
            )

        # Step 7: Verification & atomic commit
        if cb.on_verify_start is not None:
            cb.on_verify_start(eff_cfg)

        vr = verify_output(
            info,
            tmp_path,
            run_vmaf=eff_cfg.verify_vmaf,
            cancel_event=cancel_event,
            on_process=cb.on_process,
        )
        elapsed = round(time.perf_counter() - t0, 1)

        if not vr.valid or vr.output_info is None:
            if tmp_path.exists():
                tmp_path.unlink()
            return _record_and_return(
                PipelineOutcome(
                    input_path=input_path,
                    status="skipped",
                    reason=f"验收未通过，已放弃覆盖: {vr.reason}",
                    original_size_bytes=info.size_bytes,
                    elapsed_seconds=elapsed,
                    triage=triage,
                    plan=plan,
                    search_result=search_res,
                    effective_config=eff_cfg,
                )
            )

        _preserve_timestamps(input_path, tmp_path)
        shutil.move(str(tmp_path), str(output_path))
        if eff_cfg.replace_original and output_path.resolve() != input_path.resolve() and input_path.exists():
            input_path.unlink()

        return _record_and_return(
            PipelineOutcome(
                input_path=input_path,
                output_path=output_path,
                status="compressed",
                original_size_bytes=info.size_bytes,
                compressed_size_bytes=vr.output_info.size_bytes,
                elapsed_seconds=elapsed,
                vmaf_score=vr.vmaf_score,
                triage=triage,
                plan=plan,
                search_result=search_res,
                effective_config=eff_cfg,
            )
        )

    except InterruptedError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        return _record_and_return(
            PipelineOutcome(
                input_path=input_path,
                status="cancelled",
                reason=str(exc),
                original_size_bytes=info.size_bytes,
                elapsed_seconds=round(time.perf_counter() - t0, 1),
                triage=triage,
                plan=plan,
                search_result=search_res,
                effective_config=eff_cfg,
            )
        )
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        return _record_and_return(
            PipelineOutcome(
                input_path=input_path,
                status="failed",
                reason=str(exc),
                original_size_bytes=info.size_bytes,
                elapsed_seconds=round(time.perf_counter() - t0, 1),
                triage=triage,
                plan=plan,
                search_result=search_res,
                effective_config=eff_cfg,
            )
        )
