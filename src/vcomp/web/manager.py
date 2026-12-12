"""Stateful background orchestrator for vcomp Studio Web UI."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vcomp.config import CompressionMode, VcompConfig
from vcomp.encoders.av1an_av1 import encode_ultimate
from vcomp.encoders.ffmpeg_av1 import build_ffmpeg_command, encode_practical, terminate_process_tree
from vcomp.planner import DecisionEntry, build_adaptive_plan, detect_system_ram_gb
from vcomp.probe import VideoInfo, discover_videos, probe_video, should_skip
from vcomp.runner import resolve_output_path
from vcomp.searcher import ProbePoint, search_optimal_crf
from vcomp.triage import TriageReport, run_triage
from vcomp.verifier import verify_output


class StepState(BaseModel):
    state: Literal["pending", "active", "done", "skipped", "error"] = "pending"
    sub: str = "待执行"


def _default_steps() -> list[StepState]:
    return [StepState() for _ in range(7)]


class VideoTaskState(BaseModel):
    id: str
    path: str
    name: str
    size_bytes: int
    size_mb: float
    duration: float
    width: int
    height: int
    fps: float
    video_codec: str
    video_bitrate_kbps: float
    audio_codec: str
    audio_bitrate_kbps: float
    is_hw_bloated: bool = False
    skip_recommended: bool = False
    skip_reason: str = ""

    status: Literal["queued", "running", "completed", "skipped", "failed", "cancelled"] = "queued"
    progress_pct: float = 0.0
    status_text: str = "等待执行"
    step_states: list[StepState] = Field(default_factory=_default_steps)

    triage: TriageReport | None = None
    paradigm: str = ""
    paradigm_reason: str = ""
    traces: list[DecisionEntry] = Field(default_factory=list)
    probes: list[ProbePoint] = Field(default_factory=list)

    effective_crf: int | None = None
    effective_audio_kbps: int | None = None
    command_preview: str = ""

    output_path: str | None = None
    compressed_mb: float | None = None
    reduction_pct: float | None = None
    vmaf_score: float | None = None
    elapsed_seconds: float = 0.0
    logs: list[str] = Field(default_factory=list)


def _make_id(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:12]


def _format_cmd_shell(cmd: list[str]) -> str:
    # Strip noisy progress/loglevel flags for cleaner display
    skip_pairs = {"-hide_banner": 1, "-loglevel": 2, "-progress": 2, "-nostats": 1}
    cleaned: list[str] = []
    i = 0
    while i < len(cmd):
        if cmd[i] in skip_pairs:
            i += skip_pairs[cmd[i]]
            continue
        cleaned.append(shlex.quote(cmd[i]))
        i += 1
    return " ".join(cleaned)


class StudioManager:
    """Manages scanned video queue, live previews, background encoding, and WS broadcasts."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[str, VideoTaskState] = {}
        self._task_order: list[str] = []
        self._infos: dict[str, VideoInfo] = {}
        self._triages: dict[str, TriageReport] = {}
        self._scan_root: Path | None = None
        self._scan_path_str: str = ""

        self._running = False
        self._cancel_event = threading.Event()
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._worker_thread: threading.Thread | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._ram_gb = detect_system_ram_gb()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if self._loop is None or not self._subscribers:
            return
        msg = {"type": event_type, "payload": payload}
        for q in list(self._subscribers):
            def _put(queue: asyncio.Queue[dict[str, Any]] = q, item: dict[str, Any] = msg) -> None:
                if queue.full():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            self._loop.call_soon_threadsafe(_put)

    def get_snapshot(self) -> dict[str, Any]:
        default_cfg = VcompConfig()
        with self._lock:
            return {
                "scan_path": self._scan_path_str,
                "is_running": self._running,
                "ram_gb": self._ram_gb,
                "hardware_budget": {
                    "batch_concurrency": default_cfg.resolved_batch_concurrency(self._ram_gb),
                    "probe_parallelism": default_cfg.resolved_probe_parallelism(self._ram_gb, 1920 * 1080),
                    "av1an_workers_1080p": default_cfg.resolved_workers(self._ram_gb, 1920 * 1080),
                },
                "tasks": [self._tasks[tid].model_dump() for tid in self._task_order],
            }

    def scan(self, path_str: str, recursive: bool = True) -> dict[str, Any]:
        target = Path(path_str).expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"路径不存在: {target}")

        videos = discover_videos(target, recursive=recursive)
        new_tasks: dict[str, VideoTaskState] = {}
        new_order: list[str] = []
        new_infos: dict[str, VideoInfo] = {}

        for vpath in videos:
            try:
                info = probe_video(vpath)
            except Exception:
                continue
            tid = _make_id(vpath)
            skip, skip_reason = should_skip(info, force=False)
            steps = _default_steps()
            steps[0] = StepState(state="done", sub="跳过" if skip else "通过")
            state = VideoTaskState(
                id=tid,
                path=str(vpath),
                name=vpath.name,
                size_bytes=info.size_bytes,
                size_mb=round(info.size_mb, 2),
                duration=round(info.duration, 2),
                width=info.width,
                height=info.height,
                fps=info.fps,
                video_codec=info.video_codec,
                video_bitrate_kbps=info.video_bitrate_kbps,
                audio_codec=info.audio_codec,
                audio_bitrate_kbps=info.audio_bitrate_kbps,
                is_hw_bloated=info.is_hw_bloated,
                skip_recommended=skip,
                skip_reason=skip_reason,
                status="skipped" if skip else "queued",
                progress_pct=100.0 if skip else 0.0,
                status_text=skip_reason if skip else "就绪，点击开始压缩或切换查看决策预览",
                step_states=steps,
            )
            # Reuse cached triage if rescanned
            if tid in self._triages:
                state.triage = self._triages[tid]
                state.step_states[1] = StepState(
                    state="done",
                    sub=f"{state.triage.elapsed_seconds:.1f}s · σ={state.triage.noise_sigma:.1f}",
                )
            new_tasks[tid] = state
            new_order.append(tid)
            new_infos[tid] = info

        with self._lock:
            self._tasks = new_tasks
            self._task_order = new_order
            self._infos = new_infos
            self._scan_root = target if target.is_dir() else None
            self._scan_path_str = str(target)

        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return snap

    def preview(
        self,
        video_id: str,
        config: VcompConfig,
        overrides: set[str] | None = None,
        run_triage_if_missing: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            if video_id not in self._tasks:
                raise KeyError(f"未找到视频 ID: {video_id}")
            task = self._tasks[video_id]
            info = self._infos[video_id]
            triage = self._triages.get(video_id)
            root_dir = self._scan_root

        if triage is None and run_triage_if_missing and not (task.skip_recommended and not config.force):
            triage = run_triage(info)
            with self._lock:
                self._triages[video_id] = triage

        out_path = resolve_output_path(info.path, root_dir, config)
        tmp_path = out_path.with_name(f".{out_path.stem}.vcomp_tmp.{config.container.value}")

        with self._lock:
            task = self._tasks[video_id]
            if triage is not None:
                task.triage = triage
                task.step_states[1] = StepState(
                    state="done",
                    sub=f"{triage.elapsed_seconds:.1f}s · σ={triage.noise_sigma:.1f}",
                )
                plan = build_adaptive_plan(
                    info, triage, config, user_overrides=overrides, system_ram_gb=self._ram_gb
                )
                eff_cfg = plan.effective_config
                task.paradigm = plan.paradigm
                task.paradigm_reason = plan.paradigm_reason
                task.traces = plan.traces
                task.effective_crf = eff_cfg.crf
                task.effective_audio_kbps = eff_cfg.audio_bitrate_kbps
                task.step_states[2] = StepState(state="done", sub=f"fgs={eff_cfg.film_grain}")
                task.step_states[3] = StepState(
                    state="done",
                    sub="范式 B" if plan.paradigm == "B_sample_search" else "范式 A",
                )
                cmd = build_ffmpeg_command(info.path, tmp_path, info, eff_cfg)
                task.command_preview = _format_cmd_shell(cmd)
            else:
                cmd = build_ffmpeg_command(info.path, tmp_path, info, config)
                task.command_preview = _format_cmd_shell(cmd)

            data = task.model_dump()

        self._broadcast("task_update", data)
        return data

    def start(
        self,
        config: VcompConfig,
        overrides: set[str] | None = None,
        video_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("已有压缩任务正在运行")
            target_ids = video_ids if video_ids else list(self._task_order)
            target_ids = [tid for tid in target_ids if tid in self._tasks]
            if not target_ids:
                raise ValueError("队列为空，请先扫描视频文件或目录")

            self._running = True
            self._cancel_event.clear()

        self._worker_thread = threading.Thread(
            target=self._run_worker,
            args=(target_ids, config, set(overrides or set())),
            daemon=True,
        )
        self._worker_thread.start()
        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return snap

    def _register_proc(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            # Prune already-exited processes
            self._active_procs = {p for p in self._active_procs if p.poll() is None}
            if self._cancel_event.is_set():
                terminate_process_tree(proc)
                return
            self._active_procs.add(proc)

    def stop(self) -> dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            procs = list(self._active_procs)
            self._active_procs.clear()
            for task in self._tasks.values():
                if task.status == "running":
                    task.status_text = "正在强制停止编码进程..."
        for proc in procs:
            terminate_process_tree(proc)
        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return snap

    def _emit_task(self, tid: str) -> None:
        with self._lock:
            if tid in self._tasks:
                data = self._tasks[tid].model_dump()
            else:
                return
        self._broadcast("task_update", data)

    def _log(self, tid: str, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            if tid in self._tasks:
                self._tasks[tid].logs.append(f"[{ts}] {msg}")
                if len(self._tasks[tid].logs) > 200:
                    self._tasks[tid].logs = self._tasks[tid].logs[-200:]

    def _run_worker(self, target_ids: list[str], config: VcompConfig, overrides: set[str]) -> None:
        max_concurrent = config.resolved_batch_concurrency(self._ram_gb)
        try:
            if max_concurrent <= 1 or len(target_ids) <= 1:
                for tid in target_ids:
                    if self._cancel_event.is_set():
                        break
                    self._process_one(tid, config, overrides)
            else:
                def _run_if_active(tid: str) -> None:
                    if not self._cancel_event.is_set():
                        self._process_one(tid, config, overrides)

                with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
                    list(pool.map(_run_if_active, target_ids))
        finally:
            with self._lock:
                self._running = False
            self._broadcast("snapshot", self.get_snapshot())

    def _process_one(self, tid: str, config: VcompConfig, overrides: set[str]) -> None:
        with self._lock:
            task = self._tasks[tid]
            info = self._infos[tid]
            root_dir = self._scan_root

        skip, skip_reason = should_skip(info, force=config.force)
        if skip:
            with self._lock:
                task.status = "skipped"
                task.progress_pct = 100.0
                task.status_text = skip_reason
                task.step_states[0] = StepState(state="done", sub="已跳过")
            self._log(tid, f"① 跳过: {skip_reason}")
            self._emit_task(tid)
            return

        t0 = time.perf_counter()
        out_path = resolve_output_path(info.path, root_dir, config)
        tmp_path = out_path.with_name(f".{out_path.stem}.vcomp_tmp.{config.container.value}")

        try:
            with self._lock:
                task.status = "running"
                task.progress_pct = 4.0
                task.probes = []
                task.logs = []
                task.step_states = _default_steps()
                task.step_states[0] = StepState(state="done", sub="通过")
                task.status_text = "正在执行第 2 步：轻量体检 (YDIF / 黑边 / Wavelet-MAD 噪点 σ)..."
                task.step_states[1] = StepState(state="active", sub="体检中")
            self._log(tid, f"开始处理 {info.path.name} ({info.size_mb:.2f} MB)")
            self._emit_task(tid)

            eff_cfg = config
            plan = None

            if config.mode == CompressionMode.AUTO:
                # Step 2: Triage
                triage = self._triages.get(tid) or run_triage(info)
                with self._lock:
                    self._triages[tid] = triage
                    task.triage = triage
                    task.step_states[1] = StepState(
                        state="done",
                        sub=f"{triage.elapsed_seconds:.1f}s · σ={triage.noise_sigma:.1f}",
                    )
                    task.progress_pct = 12.0
                    task.status_text = "正在执行第 3-4 步：四层参数规划与范式路由..."
                    task.step_states[2] = StepState(state="active", sub="规划中")
                self._log(
                    tid,
                    f"② 体检完成 ({triage.elapsed_seconds:.2f}s): YDIF中位={triage.ydif_median}, σ={triage.noise_sigma}, 画像={triage.detected_content}",
                )
                self._emit_task(tid)

                # Steps 3 & 4: Plan & Route
                plan = build_adaptive_plan(
                    info, triage, config, user_overrides=overrides, system_ram_gb=self._ram_gb
                )
                eff_cfg = plan.effective_config
                with self._lock:
                    task.paradigm = plan.paradigm
                    task.paradigm_reason = plan.paradigm_reason
                    task.traces = plan.traces
                    task.effective_crf = eff_cfg.crf
                    task.effective_audio_kbps = eff_cfg.audio_bitrate_kbps
                    task.step_states[2] = StepState(state="done", sub=f"fgs={eff_cfg.film_grain}")
                    task.step_states[3] = StepState(
                        state="done",
                        sub="范式 B" if plan.paradigm == "B_sample_search" else "范式 A",
                    )
                    task.progress_pct = 18.0
                self._log(tid, f"④ 路由结果: {plan.paradigm_reason}")
                self._emit_task(tid)

                # Step 5: Paradigm B sample search
                if plan.paradigm == "B_sample_search":
                    with self._lock:
                        task.step_states[4] = StepState(state="active", sub="搜 CRF 中")
                        task.status_text = f"正在执行第 5 步：3 段抽样闭环二分搜 CRF ({eff_cfg.search_metric.upper()})..."
                    self._emit_task(tid)

                    def _on_probe(pt: ProbePoint) -> None:
                        with self._lock:
                            task.probes.append(pt)
                            task.progress_pct = min(40.0, 18.0 + len(task.probes) * 5.5)
                            task.status_text = (
                                f"第 5 步探针 CRF {pt.crf} → {pt.metric.upper()}={pt.score:.2f} | "
                                f"外推 {pt.est_full_mb:.1f} MB ({pt.est_percent:.1f}%)"
                            )
                        self._log(
                            tid,
                            f"⑤ 探针 CRF {pt.crf}: {pt.metric.upper()}={pt.score:.2f}, 外推 {pt.est_full_mb:.1f} MB ({pt.elapsed_seconds:.1f}s)",
                        )
                        self._emit_task(tid)

                    search_res = search_optimal_crf(
                        info,
                        plan,
                        on_probe=_on_probe,
                        cancel_event=self._cancel_event,
                        on_process=self._register_proc,
                    )
                    if search_res.aborted_by_size_cap:
                        with self._lock:
                            task.status = "skipped"
                            task.progress_pct = 100.0
                            task.step_states[4] = StepState(state="error", sub="超体积上限")
                            task.status_text = f"抽样预测体积 {search_res.est_full_mb:.1f} MB ({search_res.est_percent:.1f}%) 超出上限，已中止"
                            task.elapsed_seconds = round(time.perf_counter() - t0, 1)
                        self._emit_task(tid)
                        return

                    eff_cfg = eff_cfg.model_copy(update={"crf": search_res.best_crf})
                    with self._lock:
                        task.effective_crf = search_res.best_crf
                        task.step_states[4] = StepState(state="done", sub=f"CRF {search_res.best_crf}")
                        task.progress_pct = 42.0
                    self._log(tid, f"⑤ 锁定最佳 CRF={search_res.best_crf} (外推 {search_res.est_full_mb:.1f} MB)")
                    self._emit_task(tid)
                else:
                    with self._lock:
                        task.step_states[4] = StepState(state="skipped", sub=f"直用 CRF {eff_cfg.crf}")
            else:
                with self._lock:
                    task.step_states[1] = StepState(state="skipped", sub="手动模式")
                    task.step_states[2] = StepState(state="done", sub="手动参数")
                    task.step_states[3] = StepState(state="done", sub=config.mode.value)
                    task.step_states[4] = StepState(state="skipped", sub=f"CRF {config.crf}")
                    task.effective_crf = config.crf
                    task.effective_audio_kbps = config.audio_bitrate_kbps

            if self._cancel_event.is_set():
                raise InterruptedError("任务已手动停止")

            # Step 6: Encode
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = build_ffmpeg_command(info.path, tmp_path, info, eff_cfg)
            with self._lock:
                task.command_preview = _format_cmd_shell(cmd)
                task.step_states[5] = StepState(state="active", sub="0%")
                task.status_text = f"正在执行第 6 步：SVT-AV1 10-bit 正式压制 (CRF {eff_cfg.crf})..."
            self._log(tid, f"⑥ 开始压制: CRF={eff_cfg.crf}, preset={eff_cfg.preset}")
            self._emit_task(tid)

            base_pct = 42.0 if (plan and plan.paradigm == "B_sample_search") else 20.0
            span_pct = 92.0 - base_pct
            last_emit = 0.0

            def _on_enc_progress(pct: float) -> None:
                nonlocal last_emit
                now = time.monotonic()
                if now - last_emit < 0.4 and pct < 100.0:
                    return
                last_emit = now
                with self._lock:
                    task.progress_pct = round(base_pct + (pct / 100.0) * span_pct, 1)
                    task.step_states[5] = StepState(state="active", sub=f"{pct:.0f}%")
                    task.status_text = f"正在执行第 6 步：正式压制中 ({pct:.1f}%)"
                self._emit_task(tid)

            if eff_cfg.mode == CompressionMode.ULTIMATE:
                encode_ultimate(
                    info.path,
                    tmp_path,
                    info,
                    eff_cfg,
                    cancel_event=self._cancel_event,
                    on_process=self._register_proc,
                )
            else:
                encode_practical(
                    info.path,
                    tmp_path,
                    info,
                    eff_cfg,
                    on_progress=_on_enc_progress,
                    cancel_event=self._cancel_event,
                    on_process=self._register_proc,
                )

            with self._lock:
                task.step_states[5] = StepState(state="done", sub="完成")
                task.step_states[6] = StepState(state="active", sub="验收中")
                task.progress_pct = 94.0
                task.status_text = (
                    "正在执行第 7 步：校验完整性并计算全片 VMAF..."
                    if eff_cfg.verify_vmaf
                    else "正在执行第 7 步：校验时长与体积缩减..."
                )
            self._emit_task(tid)

            # Step 7: Verify & Atomic Commit
            vr = verify_output(info, tmp_path, run_vmaf=eff_cfg.verify_vmaf)
            elapsed = round(time.perf_counter() - t0, 1)

            if not vr.valid or vr.output_info is None:
                if tmp_path.exists():
                    tmp_path.unlink()
                with self._lock:
                    task.status = "skipped"
                    task.progress_pct = 100.0
                    task.step_states[6] = StepState(state="error", sub="未通过")
                    task.status_text = f"验收未通过，已回滚保留原片: {vr.reason}"
                    task.elapsed_seconds = elapsed
                self._log(tid, f"⑦ 验收未通过: {vr.reason}")
                self._emit_task(tid)
                return

            st = info.path.stat()
            os.utime(tmp_path, (st.st_atime, st.st_mtime))
            if eff_cfg.replace_original:
                shutil.move(str(tmp_path), str(out_path))
                if out_path.resolve() != info.path.resolve() and info.path.exists():
                    info.path.unlink()
            else:
                shutil.move(str(tmp_path), str(out_path))

            comp_mb = round(vr.output_info.size_mb, 2)
            red_pct = round((1.0 - vr.output_info.size_bytes / info.size_bytes) * 100.0, 1)
            with self._lock:
                task.status = "completed"
                task.progress_pct = 100.0
                task.output_path = str(out_path)
                task.compressed_mb = comp_mb
                task.reduction_pct = red_pct
                task.vmaf_score = vr.vmaf_score
                task.elapsed_seconds = elapsed
                task.step_states[6] = StepState(state="done", sub=f"-{red_pct:.1f}%")
                vmaf_part = f"，VMAF {vr.vmaf_score:.2f}" if vr.vmaf_score is not None else ""
                task.status_text = f"已完成验收落盘：{info.size_mb:.1f} MB → {comp_mb:.1f} MB (-{red_pct:.1f}%){vmaf_part}"
            self._log(tid, f"⑦ 完成！输出 {out_path} ({comp_mb:.2f} MB, -{red_pct:.1f}%)")
            self._emit_task(tid)

        except InterruptedError as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            with self._lock:
                task.status = "cancelled"
                task.status_text = str(exc)
                task.elapsed_seconds = round(time.perf_counter() - t0, 1)
            self._emit_task(tid)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            with self._lock:
                task.status = "failed"
                task.status_text = f"失败: {exc}"
                task.elapsed_seconds = round(time.perf_counter() - t0, 1)
            self._log(tid, f"错误: {exc}")
            self._emit_task(tid)

    def doctor(self) -> dict[str, Any]:
        def _has_ff(flag: str, kw: str) -> bool:
            if shutil.which("ffmpeg") is None:
                return False
            res = subprocess.run(["ffmpeg", "-hide_banner", flag], capture_output=True, text=True, check=False)
            return res.returncode == 0 and kw in res.stdout

        rows = [
            {
                "name": "ffmpeg / ffprobe",
                "ok": shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
                "required": True,
                "detail": shutil.which("ffmpeg") or "未安装",
                "purpose": "核心转码、元数据快检与多点内容体检",
            },
            {
                "name": "libsvtav1",
                "ok": _has_ff("-encoders", "libsvtav1"),
                "required": True,
                "detail": "FFmpeg 内置 SVT-AV1",
                "purpose": "auto / practical 主力编码器（原生支持 scm=2 / aq-mode=2 / variance-boost）",
            },
            {
                "name": "libopus",
                "ok": _has_ff("-encoders", "libopus"),
                "required": True,
                "detail": "FFmpeg 内置",
                "purpose": "听觉透明音频压缩与录屏 32k 单声道 VOIP",
            },
            {
                "name": "xpsnr",
                "ok": _has_ff("-filters", "xpsnr"),
                "required": True,
                "detail": "FFmpeg 原生滤镜",
                "purpose": "范式 B 快速闭环搜 CRF（内置 yuv420p 位深对齐修复）",
            },
            {
                "name": "signalstats / scdet / cropdetect",
                "ok": _has_ff("-filters", "signalstats"),
                "required": True,
                "detail": "FFmpeg 原生滤镜",
                "purpose": "第 2 步 2–3 秒轻量动态度、切镜与黑边体检",
            },
            {
                "name": "libvmaf",
                "ok": _has_ff("-filters", "libvmaf"),
                "required": True,
                "detail": "FFmpeg 内置",
                "purpose": "全片或抽样感知画质验收",
            },
            {
                "name": "av1an",
                "ok": shutil.which("av1an") is not None,
                "required": False,
                "detail": shutil.which("av1an") or "未安装（仅 ultimate 模式需要）",
                "purpose": "可选 · 极致分镜模式切片与目标质量调度（不影响 auto / practical）",
            },
            {
                "name": "SvtAv1EncApp",
                "ok": shutil.which("SvtAv1EncApp") is not None,
                "required": False,
                "detail": shutil.which("SvtAv1EncApp") or "未安装（仅 ultimate 模式需要）",
                "purpose": "可选 · 供 av1an 调用的独立编码程序（auto / practical 使用 FFmpeg 内置 libsvtav1）",
            },
        ]
        core_ok = all(r["ok"] for r in rows if r["required"])
        ultimate_ok = all(r["ok"] for r in rows if not r["required"])
        return {
            "platform": os.name,
            "ram_gb": self._ram_gb,
            "cpu_cores": os.cpu_count() or 0,
            "core_ok": core_ok,
            "ultimate_ok": ultimate_ok,
            "all_ok": core_ok and ultimate_ok,
            "items": rows,
        }
