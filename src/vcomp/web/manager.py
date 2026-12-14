"""Stateful background orchestrator for vcomp Studio Web UI."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vcomp.config import CompressionMode, VcompConfig, load_config, save_config
from vcomp.deps import (
    SleepInhibitor,
    detect_system_ram_gb,
    resume_process_tree,
    run_doctor,
    suspend_process_tree,
    terminate_process_tree,
)
from vcomp.encoders.ffmpeg_av1 import build_ffmpeg_command
from vcomp.pipeline import PipelineCallbacks, execute_video_pipeline
from vcomp.planner import AdaptivePlan, DecisionEntry, build_adaptive_plan
from vcomp.probe import VideoInfo, discover_videos, probe_video, should_skip
from vcomp.runner import resolve_output_path
from vcomp.searcher import ProbePoint, SearchResult
from vcomp.triage import TriageReport, run_triage


class StepState(BaseModel):
    state: Literal["pending", "active", "done", "skipped", "error"] = "pending"
    sub: str = "待执行"


def _default_steps() -> list[StepState]:
    return [StepState() for _ in range(7)]


class VideoTaskState(BaseModel):
    id: str
    path: str
    name: str
    rel_path: str = ""
    rel_dir: str = ""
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
    probe_meta: dict[str, Any] = Field(default_factory=dict)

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
    encode_pct: float = 0.0
    encode_eta_seconds: float | None = None
    encode_eta_updated_at: float | None = None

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


def resolve_user_input_path(raw: str) -> Path:
    """Resolve user-supplied path safely, preserving real trailing spaces and handling quotes/escapes."""
    cleaned = raw.rstrip("\r\n")
    candidates: list[str] = []

    def _add(val: str) -> None:
        if val and val not in candidates:
            candidates.append(val)

    # 1. Exact path first (preserves genuine trailing spaces in macOS/Linux folder names)
    _add(cleaned)
    # 2. Strip surrounding quotes only (handles macOS Terminal / Windows "Copy as path")
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        _add(cleaned[1:-1])
    # 3. Handle POSIX backslash-escaped paths (e.g. dragged from Finder into Terminal)
    if os.name != "nt" and "\\" in cleaned:
        _add(re.sub(r"\\(.)", r"\1", cleaned))
    # 4. Strip accidental leading/trailing whitespace (and quotes after strip)
    stripped = cleaned.strip()
    _add(stripped)
    if len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ("'", '"'):
        _add(stripped[1:-1])
    if os.name != "nt" and "\\" in stripped:
        _add(re.sub(r"\\(.)", r"\1", stripped))

    for cand in candidates:
        p = Path(cand).expanduser()
        if p.exists():
            return p.resolve()

    # 5. Fallback: if clipboard stripped a trailing space from a real folder name,
    # match an unambiguous sibling in the same parent directory.
    base = Path(stripped or cleaned).expanduser()
    if base.parent.exists() and base.parent.is_dir():
        matches = [
            child
            for child in base.parent.iterdir()
            if child.name.rstrip() == base.name.rstrip()
        ]
        if len(matches) == 1:
            return matches[0].resolve()

    return Path(cleaned).expanduser().resolve()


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
        self._scan_recursive: bool = True

        self._running = False
        self._paused = False
        self._cancel_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._active_procs: set[subprocess.Popen[Any]] = set()
        self._worker_thread: threading.Thread | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._ram_gb = detect_system_ram_gb()
        self._cpu_cores = os.cpu_count() or 4
        self._sleep_inhibitor = SleepInhibitor()
        self._system_cfg: VcompConfig = load_config()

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

    def get_system_settings(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._system_cfg
            eff_threads = cfg.resolved_cpu_threads() or self._cpu_cores
            eff_ram = cfg.effective_ram_gb(self._ram_gb)
            batch_conc = cfg.resolved_batch_concurrency(self._ram_gb)
            probe_par = cfg.resolved_probe_parallelism(self._ram_gb, 1920 * 1080)
            av1an_w = cfg.resolved_workers(self._ram_gb, 1920 * 1080)
            per_job_gb = 1.6 if cfg.low_memory_mode else 2.3
            est_peak_gb = round(min(eff_ram or 99.0, max(per_job_gb, batch_conc * per_job_gb)), 1)
            return {
                "cpu_limit_pct": cfg.cpu_limit_pct,
                "process_priority": cfg.process_priority,
                "memory_budget_gb": cfg.memory_budget_gb,
                "low_memory_mode": cfg.low_memory_mode,
                "batch_concurrency": cfg.batch_concurrency,
                "prevent_sleep": cfg.prevent_sleep,
                "temp_dir": cfg.temp_dir or "",
                "hardware": {
                    "cpu_cores": self._cpu_cores,
                    "ram_gb": self._ram_gb,
                    "effective_threads": eff_threads,
                    "effective_ram_gb": eff_ram,
                    "effective_batch_concurrency": batch_conc,
                    "effective_probe_parallelism": probe_par,
                    "effective_av1an_workers": av1an_w,
                    "est_peak_ram_gb": est_peak_gb,
                },
            }

    def update_system_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "cpu_limit_pct",
            "process_priority",
            "memory_budget_gb",
            "low_memory_mode",
            "batch_concurrency",
            "prevent_sleep",
            "temp_dir",
        }
        cleaned: dict[str, Any] = {}
        for k, v in updates.items():
            if k not in allowed:
                continue
            if k == "temp_dir":
                s = str(v or "").strip()
                if s:
                    p = Path(s).expanduser()
                    p.mkdir(parents=True, exist_ok=True)
                    cleaned[k] = str(p)
                else:
                    cleaned[k] = None
            else:
                cleaned[k] = v
        with self._lock:
            merged = self._system_cfg.model_copy(update=cleaned)
            # Validate via Pydantic
            validated = VcompConfig.model_validate(merged.model_dump())
            self._system_cfg = validated
            save_config(validated)
        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return self.get_system_settings()

    def _apply_system_settings(self, config: VcompConfig) -> VcompConfig:
        with self._lock:
            sys_cfg = self._system_cfg
        return config.model_copy(
            update={
                "cpu_limit_pct": sys_cfg.cpu_limit_pct,
                "process_priority": sys_cfg.process_priority,
                "memory_budget_gb": sys_cfg.memory_budget_gb,
                "low_memory_mode": sys_cfg.low_memory_mode,
                "batch_concurrency": sys_cfg.batch_concurrency,
                "prevent_sleep": sys_cfg.prevent_sleep,
                "temp_dir": sys_cfg.temp_dir,
            }
        )

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            sys_cfg = self._system_cfg
            return {
                "scan_path": self._scan_path_str,
                "scan_recursive": self._scan_recursive,
                "is_running": self._running,
                "is_paused": self._paused,
                "ram_gb": self._ram_gb,
                "cpu_cores": self._cpu_cores,
                "hardware_budget": {
                    "batch_concurrency": sys_cfg.resolved_batch_concurrency(self._ram_gb),
                    "probe_parallelism": sys_cfg.resolved_probe_parallelism(self._ram_gb, 1920 * 1080),
                    "av1an_workers_1080p": sys_cfg.resolved_workers(self._ram_gb, 1920 * 1080),
                },
                "system_settings": self.get_system_settings(),
                "tasks": [self._tasks[tid].model_dump() for tid in self._task_order],
            }

    def scan(self, path_str: str, recursive: bool = True) -> dict[str, Any]:
        with self._lock:
            if self._running:
                raise RuntimeError("当前有压缩任务正在运行或暂停中，请等待完成或停止后再重新扫描")
        target = resolve_user_input_path(path_str)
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
            rel_path = ""
            rel_dir = ""
            if target.is_dir():
                try:
                    rel = vpath.relative_to(target)
                    rel_path = rel.as_posix()
                    rel_dir = "" if rel.parent == Path(".") else rel.parent.as_posix()
                except ValueError:
                    rel_path = vpath.name
            else:
                rel_path = vpath.name

            state = VideoTaskState(
                id=tid,
                path=str(vpath),
                name=vpath.name,
                rel_path=rel_path,
                rel_dir=rel_dir,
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
                probe_meta={
                    "display_width": info.display_width,
                    "display_height": info.display_height,
                    "r_fps": round(info.r_fps, 3),
                    "is_vfr": info.is_vfr,
                    "bpp": round(info.bpp, 4),
                    "pix_fmt": info.pix_fmt,
                    "is_hdr": info.is_hdr,
                    "color_primaries": info.color_primaries,
                    "color_transfer": info.color_transfer,
                    "color_space": info.color_space,
                    "color_range": info.color_range,
                    "mastering_display": info.mastering_display,
                    "content_light": info.content_light,
                    "rotation": info.rotation,
                    "sar": info.sar,
                    "is_anamorphic": info.is_anamorphic,
                    "field_order": info.field_order,
                    "has_audio": info.has_audio,
                    "audio_channels": info.audio_channels,
                    "audio_stream_count": info.audio_stream_count,
                    "subtitle_streams": info.subtitle_streams,
                    "has_chapters": info.has_chapters,
                    "encoder_tag": info.encoder_tag,
                },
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
            self._scan_recursive = recursive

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
            self._paused = False
            self._cancel_event.clear()
            self._resume_event.set()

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
            if self._paused:
                suspend_process_tree(proc)

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if not self._running or self._paused:
                return self.get_snapshot()
            self._paused = True
            self._resume_event.clear()
            procs = [p for p in self._active_procs if p.poll() is None]
            for task in self._tasks.values():
                if task.status == "running" and not task.status_text.startswith("已暂停"):
                    task.status_text = f"已暂停 · {task.status_text}"
        for proc in procs:
            suspend_process_tree(proc)
        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return snap

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if not self._running or not self._paused:
                return self.get_snapshot()
            self._paused = False
            self._resume_event.set()
            procs = [p for p in self._active_procs if p.poll() is None]
            for task in self._tasks.values():
                if task.status == "running" and task.status_text.startswith("已暂停 · "):
                    task.status_text = task.status_text.removeprefix("已暂停 · ")
        for proc in procs:
            resume_process_tree(proc)
        snap = self.get_snapshot()
        self._broadcast("snapshot", snap)
        return snap

    def stop(self) -> dict[str, Any]:
        self._cancel_event.set()
        self._resume_event.set()
        with self._lock:
            self._paused = False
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

    def _wait_if_paused(self) -> bool:
        """Block while paused; return False if cancelled."""
        while not self._resume_event.wait(timeout=0.3):
            if self._cancel_event.is_set():
                return False
        return not self._cancel_event.is_set()

    def _run_worker(self, target_ids: list[str], config: VcompConfig, overrides: set[str]) -> None:
        eff_init = self._apply_system_settings(config)
        max_concurrent = eff_init.resolved_batch_concurrency(self._ram_gb)
        if eff_init.prevent_sleep:
            self._sleep_inhibitor.acquire()
        try:
            if max_concurrent <= 1 or len(target_ids) <= 1:
                for tid in target_ids:
                    if not self._wait_if_paused():
                        break
                    self._process_one(tid, self._apply_system_settings(config), overrides)
            else:
                def _run_if_active(tid: str) -> None:
                    if self._wait_if_paused():
                        self._process_one(tid, self._apply_system_settings(config), overrides)

                with ThreadPoolExecutor(max_workers=max_concurrent) as pool:
                    list(pool.map(_run_if_active, target_ids))
        finally:
            self._sleep_inhibitor.release()
            with self._lock:
                self._running = False
                self._paused = False
                self._resume_event.set()
            self._broadcast("snapshot", self.get_snapshot())

    def _process_one(self, tid: str, config: VcompConfig, overrides: set[str]) -> None:
        with self._lock:
            task = self._tasks[tid]
            info = self._infos[tid]
            cached_triage = self._triages.get(tid)
            root_dir = self._scan_root

        out_path = resolve_output_path(info.path, root_dir, config)
        last_emit = 0.0
        base_pct = 20.0
        span_pct = 72.0
        enc_start_mono = 0.0
        smoothed_eta: float | None = None

        def _fmt_eta_short(sec: float) -> str:
            s = max(0, int(round(sec)))
            h, rem = divmod(s, 3600)
            m, sec_part = divmod(rem, 60)
            if h > 0:
                return f"{h}:{m:02d}:{sec_part:02d}"
            return f"{m}:{sec_part:02d}"

        def _on_skip(_info: VideoInfo, skip_reason: str) -> None:
            with self._lock:
                task.status = "skipped"
                task.progress_pct = 100.0
                task.status_text = skip_reason
                task.step_states[0] = StepState(state="done", sub="已跳过")
            self._log(tid, f"① 跳过: {skip_reason}")
            self._emit_task(tid)

        def _on_triage_start(_info: VideoInfo) -> None:
            with self._lock:
                task.status = "running"
                task.progress_pct = 4.0
                task.probes = []
                task.logs = []
                task.step_states = _default_steps()
                task.step_states[0] = StepState(state="done", sub="通过")
                task.status_text = "正在执行第 2 步：多锚点轻量体检 (YDIF / 空间梯度 / 噪点 σ)..."
                task.step_states[1] = StepState(state="active", sub="体检中")
            self._log(tid, f"开始处理 {info.path.name} ({info.size_mb:.2f} MB)")
            self._emit_task(tid)

        def _on_triage_done(triage: TriageReport) -> None:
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
                f"② 体检完成 ({triage.elapsed_seconds:.2f}s): YDIF中位={triage.ydif_median}, "
                f"空间梯度={triage.spatial_energy}, σ={triage.noise_sigma}, 画像={triage.detected_content}",
            )
            self._emit_task(tid)

        def _on_plan_done(plan: AdaptivePlan) -> None:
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
                if plan.paradigm != "B_sample_search":
                    task.step_states[4] = StepState(state="skipped", sub=f"直用 CRF {eff_cfg.crf}")
                task.progress_pct = 18.0
            self._log(tid, f"④ 路由结果: {plan.paradigm_reason}")
            self._emit_task(tid)

        def _on_search_start(plan: AdaptivePlan, eff_cfg: VcompConfig) -> None:
            budget = plan.search_budget
            desc = (
                f"{budget.sample_count}×{budget.sample_seconds:.0f}s"
                if budget is not None
                else "抽样"
            )
            with self._lock:
                task.step_states[4] = StepState(state="active", sub="搜 CRF 中")
                task.status_text = f"正在执行第 5 步：{desc} 闭环寻优 CRF ({eff_cfg.search_metric.upper()})..."
            self._emit_task(tid)

        def _on_probe(pt: ProbePoint) -> None:
            min_part = f" (最差段={pt.min_score:.2f})" if pt.min_score is not None else ""
            with self._lock:
                task.probes.append(pt)
                task.progress_pct = min(40.0, 18.0 + len(task.probes) * 5.5)
                task.status_text = (
                    f"第 5 步探针 CRF {pt.crf} → {pt.metric.upper()}={pt.score:.2f}{min_part} | "
                    f"外推 {pt.est_full_mb:.1f} MB ({pt.est_percent:.1f}%)"
                )
            self._log(
                tid,
                f"⑤ 探针 CRF {pt.crf}: {pt.metric.upper()}={pt.score:.2f}{min_part}, "
                f"外推 {pt.est_full_mb:.1f} MB ({pt.elapsed_seconds:.1f}s)",
            )
            self._emit_task(tid)

        def _on_search_done(sr: SearchResult) -> None:
            with self._lock:
                task.effective_crf = sr.best_crf
                task.step_states[4] = StepState(state="done", sub=f"CRF {sr.best_crf}")
                task.progress_pct = 42.0
            self._log(tid, f"⑤ 锁定最佳 CRF={sr.best_crf} (外推 {sr.est_full_mb:.1f} MB)")
            self._emit_task(tid)

        def _on_encode_start(cmd: list[str], eff_cfg: VcompConfig, plan: AdaptivePlan | None) -> None:
            nonlocal base_pct, span_pct, enc_start_mono, smoothed_eta
            base_pct = 42.0 if (plan and plan.paradigm == "B_sample_search") else 20.0
            span_pct = 92.0 - base_pct
            enc_start_mono = time.monotonic()
            smoothed_eta = None
            with self._lock:
                if config.mode != CompressionMode.AUTO:
                    task.status = "running"
                    task.probes = []
                    task.logs = []
                    task.step_states = _default_steps()
                    task.step_states[0] = StepState(state="done", sub="通过")
                    task.step_states[1] = StepState(state="skipped", sub="手动模式")
                    task.step_states[2] = StepState(state="done", sub="手动参数")
                    task.step_states[3] = StepState(state="done", sub=config.mode.value)
                    task.step_states[4] = StepState(state="skipped", sub=f"CRF {eff_cfg.crf}")
                    task.effective_crf = eff_cfg.crf
                    task.effective_audio_kbps = eff_cfg.audio_bitrate_kbps
                task.command_preview = _format_cmd_shell(cmd)
                task.encode_pct = 0.0
                task.encode_eta_seconds = None
                task.encode_eta_updated_at = None
                task.step_states[5] = StepState(state="active", sub="0% · 估算中")
                task.status_text = f"正在正式压制 (CRF {eff_cfg.crf}) · 正在估算剩余时间..."
            self._log(tid, f"⑥ 开始压制: CRF={eff_cfg.crf}, preset={eff_cfg.preset}")
            self._emit_task(tid)

        def _on_encode_progress(pct: float) -> None:
            nonlocal last_emit, smoothed_eta
            now = time.monotonic()
            if now - last_emit < 0.4 and pct < 100.0:
                return
            last_emit = now
            enc_elapsed = max(0.0, now - enc_start_mono) if enc_start_mono > 0 else 0.0
            if pct >= 100.0:
                smoothed_eta = 0.0
            elif pct >= 0.8 and enc_elapsed >= 1.5:
                raw_eta = max(0.0, enc_elapsed * (100.0 - pct) / pct)
                smoothed_eta = raw_eta if smoothed_eta is None else (0.35 * raw_eta + 0.65 * smoothed_eta)

            eta_short = _fmt_eta_short(smoothed_eta) if smoothed_eta is not None else "估算中"
            with self._lock:
                task.encode_pct = round(pct, 1)
                task.encode_eta_seconds = round(smoothed_eta, 1) if smoothed_eta is not None else None
                task.encode_eta_updated_at = time.time() if smoothed_eta is not None else None
                task.progress_pct = round(base_pct + (pct / 100.0) * span_pct, 1)
                task.step_states[5] = StepState(state="active", sub=f"{pct:.0f}% · 剩 {eta_short}")
                task.status_text = (
                    f"正在正式压制 ({pct:.1f}%) · 预计剩余 {eta_short}"
                    if smoothed_eta is not None
                    else f"正在正式压制 ({pct:.1f}%) · 估算剩余时间中..."
                )
            self._emit_task(tid)

        def _on_verify_start(eff_cfg: VcompConfig) -> None:
            with self._lock:
                task.encode_pct = 100.0
                task.encode_eta_seconds = 0.0
                task.encode_eta_updated_at = time.time()
                task.step_states[5] = StepState(state="done", sub="完成")
                task.step_states[6] = StepState(state="active", sub="验收中")
                task.progress_pct = 94.0
                task.status_text = (
                    "正在执行第 7 步：校验完整性并计算全片 VMAF..."
                    if eff_cfg.verify_vmaf
                    else "正在执行第 7 步：校验时长与体积缩减..."
                )
            self._emit_task(tid)

        outcome = execute_video_pipeline(
            info.path,
            out_path,
            config,
            info=info,
            cached_triage=cached_triage,
            user_overrides=overrides,
            system_ram_gb=self._ram_gb,
            cancel_event=self._cancel_event,
            source="web",
            logs_provider=lambda: list(task.logs),
            callbacks=PipelineCallbacks(
                on_skip=_on_skip,
                on_triage_start=_on_triage_start,
                on_triage_done=_on_triage_done,
                on_plan_done=_on_plan_done,
                on_search_start=_on_search_start,
                on_probe=_on_probe,
                on_search_done=_on_search_done,
                on_encode_start=_on_encode_start,
                on_encode_progress=_on_encode_progress,
                on_verify_start=_on_verify_start,
                on_process=self._register_proc,
            ),
        )

        if outcome.status == "compressed":
            comp_mb = round(outcome.compressed_size_bytes / (1024 * 1024), 2)
            red_pct = round(outcome.reduction_pct, 1)
            with self._lock:
                task.status = "completed"
                task.progress_pct = 100.0
                task.output_path = str(outcome.output_path) if outcome.output_path else None
                task.compressed_mb = comp_mb
                task.reduction_pct = red_pct
                task.vmaf_score = outcome.vmaf_score
                task.elapsed_seconds = outcome.elapsed_seconds
                task.step_states[6] = StepState(state="done", sub=f"-{red_pct:.1f}%")
                vmaf_part = f"，VMAF {outcome.vmaf_score:.2f}" if outcome.vmaf_score is not None else ""
                task.status_text = f"已完成验收落盘：{info.size_mb:.1f} MB → {comp_mb:.1f} MB (-{red_pct:.1f}%){vmaf_part}"
            self._log(tid, f"⑦ 完成！输出 {outcome.output_path} ({comp_mb:.2f} MB, -{red_pct:.1f}%)")
            self._emit_task(tid)
        elif outcome.status == "skipped":
            with self._lock:
                task.status = "skipped"
                task.progress_pct = 100.0
                task.elapsed_seconds = outcome.elapsed_seconds
                if outcome.search_result and outcome.search_result.aborted_by_size_cap:
                    task.step_states[4] = StepState(state="error", sub="超体积上限")
                elif task.step_states[6].state == "active":
                    task.step_states[6] = StepState(state="error", sub="未通过")
                task.status_text = outcome.reason
            self._log(tid, f"已跳过: {outcome.reason}")
            self._emit_task(tid)
        elif outcome.status == "cancelled":
            with self._lock:
                task.status = "cancelled"
                task.status_text = outcome.reason
                task.elapsed_seconds = outcome.elapsed_seconds
            self._emit_task(tid)
        elif outcome.status == "failed":
            with self._lock:
                task.status = "failed"
                task.status_text = f"失败: {outcome.reason}"
                task.elapsed_seconds = outcome.elapsed_seconds
            self._log(tid, f"错误: {outcome.reason}")
            self._emit_task(tid)

    def doctor(self) -> dict[str, Any]:
        return run_doctor(ram_gb=self._ram_gb)
