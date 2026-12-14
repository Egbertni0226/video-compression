"""FastAPI + WebSocket application for vcomp Studio."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from vcomp.config import VcompConfig, load_config
from vcomp.deps import ensure_local_bin_on_path, install_missing_dependencies
from vcomp.history import get_compression_run_detail, get_history_db_path, list_compression_runs
from vcomp.web.manager import StudioManager, resolve_user_input_path

STATIC_DIR = Path(__file__).parent / "static"


class ScanRequest(BaseModel):
    path: str
    recursive: bool = True


class PickRequest(BaseModel):
    kind: Literal["folder", "file"] = "folder"
    initial_path: str | None = None


class RevealRequest(BaseModel):
    path: str


def _reveal_in_file_manager(raw_path: str) -> str:
    """Reveal a file or directory in macOS Finder, Windows Explorer, or Linux file manager."""
    target = resolve_user_input_path(raw_path)
    if not target.exists():
        raise FileNotFoundError(f"文件不存在: {raw_path}")

    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(target)])
    elif sys.platform == "win32":
        if target.is_file():
            subprocess.Popen(["explorer", "/select,", str(target)])
        else:
            subprocess.Popen(["explorer", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target.parent if target.is_file() else target)])
    return str(target)


def _pick_native_path(kind: Literal["folder", "file"], initial_path: str | None) -> str | None:
    """Open native OS file/folder picker (macOS Finder via osascript, fallback to tkinter)."""
    start_dir: Path | None = None
    if initial_path:
        p = resolve_user_input_path(initial_path)
        if p.is_file():
            start_dir = p.parent
        elif p.is_dir():
            start_dir = p

    if sys.platform == "darwin":
        if kind == "folder":
            prompt = "选择待压缩的视频文件夹"
            cmd_expr = f'choose folder with prompt "{prompt}"'
        else:
            prompt = "选择待压缩的视频文件"
            cmd_expr = f'choose file with prompt "{prompt}"'
        if start_dir is not None:
            safe_dir = str(start_dir).replace("\\", "\\\\").replace('"', '\\"')
            cmd_expr += f' default location POSIX file "{safe_dir}"'
        script = f'POSIX path of ({cmd_expr})'
        res = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            # User cancelled (AppleScript error -128) or dialog dismissed
            return None
        chosen = res.stdout.rstrip("\r\n")
        return chosen.rstrip("/") if len(chosen) > 1 else chosen

    # Fallback for Windows / Linux
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if kind == "folder":
            chosen = filedialog.askdirectory(initialdir=str(start_dir) if start_dir else None)
        else:
            chosen = filedialog.askopenfilename(initialdir=str(start_dir) if start_dir else None)
        return str(Path(chosen)) if chosen else None
    finally:
        root.destroy()


class PreviewRequest(BaseModel):
    video_id: str
    config: VcompConfig = Field(default_factory=VcompConfig)
    overrides: list[str] = Field(default_factory=list)
    run_triage: bool = True


class StartRequest(BaseModel):
    config: VcompConfig = Field(default_factory=VcompConfig)
    overrides: list[str] = Field(default_factory=list)
    video_ids: list[str] | None = None


class SetupRequest(BaseModel):
    include_ultimate: bool = False


class SystemSettingsRequest(BaseModel):
    cpu_limit_pct: int = Field(default=100, ge=10, le=100)
    process_priority: Literal["low", "normal", "high"] = "normal"
    memory_budget_gb: float = Field(default=0.0, ge=0.0, le=256.0)
    low_memory_mode: bool = False
    batch_concurrency: int = Field(default=0, ge=0, le=4)
    prevent_sleep: bool = True
    temp_dir: str = ""


def create_app(manager: StudioManager | None = None) -> FastAPI:
    ensure_local_bin_on_path()
    studio = manager or StudioManager()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        studio.attach_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(title="vcomp Studio", version="0.1.0", lifespan=lifespan)
    app.state.studio = studio

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        snap = studio.get_snapshot()
        snap["default_config"] = load_config().model_dump()
        tg_dir = Path.home() / "Downloads" / "TG_download"
        dl_dir = Path.home() / "Downloads"
        default_dir = tg_dir if tg_dir.exists() else (dl_dir if dl_dir.exists() else Path.home())
        snap["default_scan_path"] = str(default_dir)
        return snap

    @app.post("/api/scan")
    async def scan_path(req: ScanRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(studio.scan, req.path, req.recursive)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pick")
    async def pick_path(req: PickRequest) -> dict[str, Any]:
        try:
            chosen = await asyncio.to_thread(_pick_native_path, req.kind, req.initial_path)
            return {"path": chosen, "cancelled": chosen is None}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"无法打开系统选择器: {exc}") from exc

    @app.post("/api/reveal")
    async def reveal_path(req: RevealRequest) -> dict[str, Any]:
        try:
            resolved = await asyncio.to_thread(_reveal_in_file_manager, req.path)
            return {"ok": True, "path": resolved}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"无法打开文件位置: {exc}") from exc

    @app.post("/api/preview")
    async def preview_video(req: PreviewRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                studio.preview,
                req.video_id,
                req.config,
                set(req.overrides),
                req.run_triage,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/start")
    async def start_compression(req: StartRequest) -> dict[str, Any]:
        try:
            return studio.start(req.config, set(req.overrides), req.video_ids)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/pause")
    async def pause_compression() -> dict[str, Any]:
        return studio.pause()

    @app.post("/api/resume")
    async def resume_compression() -> dict[str, Any]:
        return studio.resume()

    @app.post("/api/stop")
    async def stop_compression() -> dict[str, Any]:
        return studio.stop()

    @app.get("/api/doctor")
    async def get_doctor() -> dict[str, Any]:
        return await asyncio.to_thread(studio.doctor)

    @app.get("/api/system-settings")
    async def get_system_settings() -> dict[str, Any]:
        return studio.get_system_settings()

    @app.post("/api/system-settings")
    async def save_system_settings(req: SystemSettingsRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(studio.update_system_settings, req.model_dump())
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"保存系统设置失败: {exc}") from exc

    @app.get("/api/history")
    async def get_history(limit: int = 50, status: str | None = None) -> dict[str, Any]:
        runs = await asyncio.to_thread(list_compression_runs, limit, status)
        return {"db_path": str(get_history_db_path()), "count": len(runs), "runs": runs}

    @app.get("/api/history/{run_id}")
    async def get_history_detail(run_id: int) -> dict[str, Any]:
        detail = await asyncio.to_thread(get_compression_run_detail, run_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"未找到历史记录 ID: {run_id}")
        return detail

    @app.post("/api/setup")
    async def run_setup(req: SetupRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(install_missing_dependencies, req.include_ultimate)
            res["doctor"] = await asyncio.to_thread(studio.doctor)
            return res
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        q = studio.subscribe()
        try:
            await ws.send_json({"type": "snapshot", "payload": studio.get_snapshot()})
            while True:
                msg = await q.get()
                await ws.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            studio.unsubscribe(q)

    return app
