"""Cross-platform binary dependency management (.vcomp_bin PATH injection + auto-setup)."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Full Windows GPL static builds containing libsvtav1, libopus, libvmaf, xpsnr, signalstats
WIN_FFMPEG_URLS = [
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
    "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
]
WIN_AV1AN_URLS = [
    "https://github.com/rust-av/Av1an/releases/download/latest/av1an.exe",
]
WIN_SVTAV1_URLS = [
    "https://github.com/BlueSwordM/svt-av1-psyex/releases/download/v3.0.2-B/windows_svt-av1-psyex-v3.0.2B_x86-64-v3.zip",
]


def get_local_bin_dir() -> Path:
    """Return project-local .vcomp_bin/ if inside a pyproject repo, else user data bin dir."""
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd / ".vcomp_bin"
    # Check relative to package source (editable install)
    pkg_root = Path(__file__).resolve().parent.parent.parent
    if (pkg_root / "pyproject.toml").exists():
        return pkg_root / ".vcomp_bin"
    return Path.home() / ".local" / "share" / "vcomp" / "bin"


def ensure_local_bin_on_path() -> Path:
    """Prepend .vcomp_bin/ to process PATH so ffmpeg/av1an work without editing system PATH."""
    bin_dir = get_local_bin_dir()
    bin_str = str(bin_dir)
    current_path = os.environ.get("PATH", "")
    parts = current_path.split(os.pathsep) if current_path else []
    if bin_str not in parts:
        os.environ["PATH"] = f"{bin_str}{os.pathsep}{current_path}" if current_path else bin_str
    return bin_dir


def missing_dependencies(include_ultimate: bool = False) -> list[str]:
    """Return list of missing binary tool names."""
    ensure_local_bin_on_path()
    required = ["ffmpeg", "ffprobe"]
    if include_ultimate:
        required.extend(["av1an", "SvtAv1EncApp"])
    return [tool for tool in required if shutil.which(tool) is None]


def detect_system_ram_gb() -> float | None:
    """Detect total physical RAM in GB across macOS, Windows, and Linux."""
    if sys.platform == "darwin":
        res = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return round(int(res.stdout.strip()) / (1024**3), 1)
    elif sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return round(status.ullTotalPhys / (1024**3), 1)
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        return round(int(parts[1]) / (1024**2), 1)
    return None


def _lower_posix_priority() -> None:
    """Lower subprocess scheduling priority on POSIX (macOS/Linux)."""
    try:
        os.nice(10)
    except OSError:
        pass


def popen_group_kwargs(priority: str = "normal") -> dict[str, Any]:
    """Return cross-platform Popen kwargs for process-group isolation and OS priority."""
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        if priority == "low":
            flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
        elif priority == "high":
            flags |= getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0x00008000)
        return {"creationflags": flags}

    kwargs: dict[str, Any] = {"start_new_session": True}
    if priority == "low":
        kwargs["preexec_fn"] = _lower_posix_priority
    return kwargs


class SleepInhibitor:
    """Cross-platform helper preventing idle system sleep during long encoding batches."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[Any] | None = None
        self._active = False

    def acquire(self) -> None:
        if self._active:
            return
        self._active = True
        try:
            if sys.platform == "darwin" and shutil.which("caffeinate"):
                self._proc = subprocess.Popen(
                    ["caffeinate", "-i", "-w", str(os.getpid())],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif sys.platform == "win32":
                ES_CONTINUOUS = 0x80000000
                ES_SYSTEM_REQUIRED = 0x00000001
                ctypes.windll.kernel32.SetThreadExecutionState(  # type: ignore[attr-defined]
                    ES_CONTINUOUS | ES_SYSTEM_REQUIRED
                )
        except Exception:
            pass

    def release(self) -> None:
        if not self._active:
            return
        self._active = False
        try:
            if self._proc is not None:
                if self._proc.poll() is None:
                    self._proc.terminate()
                self._proc = None
            elif sys.platform == "win32":
                ES_CONTINUOUS = 0x80000000
                ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)  # type: ignore[attr-defined]
        except Exception:
            pass


def _win32_suspend_or_resume(pid: int, suspend: bool) -> None:
    """Suspend or resume a Windows process by PID via NtSuspendProcess / NtResumeProcess."""
    PROCESS_SUSPEND_RESUME = 0x0800
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    ntdll = ctypes.windll.ntdll  # type: ignore[attr-defined]
    handle = kernel32.OpenProcess(PROCESS_SUSPEND_RESUME, False, int(pid))
    if not handle:
        return
    try:
        if suspend:
            ntdll.NtSuspendProcess(handle)
        else:
            ntdll.NtResumeProcess(handle)
    finally:
        kernel32.CloseHandle(handle)


def suspend_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Pause a running subprocess (and its process group on POSIX) without losing progress."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            _win32_suspend_or_resume(proc.pid, suspend=True)
        else:
            os.killpg(proc.pid, signal.SIGSTOP)
    except Exception:
        pass


def resume_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Resume a previously suspended subprocess (and its process group on POSIX)."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            _win32_suspend_or_resume(proc.pid, suspend=False)
        else:
            os.killpg(proc.pid, signal.SIGCONT)
    except Exception:
        pass


def terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Force-terminate a subprocess and all of its child workers on macOS, Linux, and Windows."""
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            _win32_suspend_or_resume(proc.pid, suspend=False)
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
                os.killpg(proc.pid, signal.SIGCONT)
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


def check_ffmpeg_feature(flag: str, keyword: str) -> bool:
    """Check whether local FFmpeg advertises a given encoder or filter."""
    if shutil.which("ffmpeg") is None:
        return False
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", flag],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0 and keyword in res.stdout


def run_doctor(ram_gb: float | None = None) -> dict[str, Any]:
    """Unified environment self-check shared by CLI `vcomp doctor` and Web Studio."""
    ensure_local_bin_on_path()
    detected_ram = ram_gb if ram_gb is not None else detect_system_ram_gb()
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
            "ok": check_ffmpeg_feature("-encoders", "libsvtav1"),
            "required": True,
            "detail": "FFmpeg 内置 SVT-AV1",
            "purpose": "auto / practical 主力编码器（原生支持 scm=2 / aq-mode=2 / variance-boost）",
        },
        {
            "name": "libopus",
            "ok": check_ffmpeg_feature("-encoders", "libopus"),
            "required": True,
            "detail": "FFmpeg 内置",
            "purpose": "听觉透明音频压缩与录屏 32k 单声道 VOIP",
        },
        {
            "name": "xpsnr",
            "ok": check_ffmpeg_feature("-filters", "xpsnr"),
            "required": True,
            "detail": "FFmpeg 原生滤镜",
            "purpose": "范式 B 快速闭环搜 CRF（内置 yuv420p 位深对齐修复）",
        },
        {
            "name": "signalstats / scdet / cropdetect",
            "ok": check_ffmpeg_feature("-filters", "signalstats"),
            "required": True,
            "detail": "FFmpeg 原生滤镜",
            "purpose": "第 2 步多锚点轻量动态度、切镜与黑边体检",
        },
        {
            "name": "libvmaf",
            "ok": check_ffmpeg_feature("-filters", "libvmaf"),
            "required": True,
            "detail": "FFmpeg 内置",
            "purpose": "全片或抽样感知画质验收（支持 harmonic_mean）",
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
        "ram_gb": detected_ram,
        "cpu_cores": os.cpu_count() or 0,
        "core_ok": core_ok,
        "ultimate_ok": ultimate_ok,
        "all_ok": core_ok and ultimate_ok,
        "items": rows,
    }


def _download_file(
    url: str,
    dest: Path,
    on_progress: Callable[[str], None] | None = None,
) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "vcomp-setup/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -10
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0 and on_progress is not None:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 10 or pct == 100:
                    last_pct = pct
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    on_progress(f"下载进度: {pct}% ({mb_done:.1f} / {mb_tot:.1f} MB)")


def _install_windows_ffmpeg(
    bin_dir: Path,
    on_progress: Callable[[str], None] | None = None,
) -> bool:
    bin_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for url in WIN_FFMPEG_URLS:
        try:
            if on_progress:
                on_progress(f"正在下载 Windows 完整版 FFmpeg: {url}")
            with tempfile.TemporaryDirectory() as td:
                zip_path = Path(td) / "ffmpeg.zip"
                _download_file(url, zip_path, on_progress=on_progress)
                if on_progress:
                    on_progress("下载完成，正在解压 ffmpeg.exe 与 ffprobe.exe 到 .vcomp_bin/ ...")
                extracted = 0
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        base = Path(member).name.lower()
                        if base in ("ffmpeg.exe", "ffprobe.exe"):
                            target = bin_dir / base
                            with zf.open(member) as src, target.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            extracted += 1
                if extracted >= 2:
                    if on_progress:
                        on_progress(f"FFmpeg 与 ffprobe 已就绪: {bin_dir}")
                    return True
        except Exception as exc:
            last_err = exc
            if on_progress:
                on_progress(f"当前源下载失败 ({exc})，尝试备用源...")

    # Fallback: try winget if available
    if shutil.which("winget") is not None:
        if on_progress:
            on_progress("尝试通过 winget 安装 Gyan.FFmpeg...")
        res = subprocess.run(
            ["winget", "install", "-e", "--id", "Gyan.FFmpeg", "--accept-source-agreements", "--accept-package-agreements"],
            check=False,
        )
        if res.returncode == 0:
            return True

    if last_err is not None:
        raise RuntimeError(f"Windows FFmpeg 自动安装失败: {last_err}")
    return False


def _install_windows_av1an(
    bin_dir: Path,
    on_progress: Callable[[str], None] | None = None,
) -> bool:
    """Download official Windows av1an.exe directly into .vcomp_bin/ (no GitHub API rate-limit)."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    for url in WIN_AV1AN_URLS:
        try:
            if on_progress:
                on_progress(f"正在下载 Windows 版 av1an.exe: {url}")
            target = bin_dir / "av1an.exe"
            tmp = bin_dir / ".av1an.exe.tmp"
            _download_file(url, tmp, on_progress=on_progress)
            shutil.move(str(tmp), str(target))
            if on_progress:
                on_progress(f"av1an.exe 已就绪: {target}")
            return True
        except Exception as exc:
            if on_progress:
                on_progress(f"av1an.exe 下载失败 ({exc})")
    return False


def _install_windows_svtav1(
    bin_dir: Path,
    on_progress: Callable[[str], None] | None = None,
) -> bool:
    """Download prebuilt Windows SvtAv1EncApp.exe (+ companion DLLs) into .vcomp_bin/."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    for url in WIN_SVTAV1_URLS:
        try:
            if on_progress:
                on_progress(f"正在下载 Windows 版 SvtAv1EncApp: {url}")
            with tempfile.TemporaryDirectory() as td:
                zip_path = Path(td) / "svtav1.zip"
                _download_file(url, zip_path, on_progress=on_progress)
                if on_progress:
                    on_progress("正在解压 SvtAv1EncApp.exe 及依赖 DLL 到 .vcomp_bin/ ...")
                found_exe = False
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        base = Path(member).name
                        lower = base.lower()
                        if lower == "svtav1encapp.exe" or lower.endswith(".dll"):
                            target = bin_dir / ("SvtAv1EncApp.exe" if lower == "svtav1encapp.exe" else base)
                            with zf.open(member) as src, target.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
                            if lower == "svtav1encapp.exe":
                                found_exe = True
                if found_exe:
                    if on_progress:
                        on_progress(f"SvtAv1EncApp.exe 已就绪: {bin_dir / 'SvtAv1EncApp.exe'}")
                    return True
        except Exception as exc:
            if on_progress:
                on_progress(f"SvtAv1EncApp 下载失败 ({exc})")
    return False


def install_missing_dependencies(
    include_ultimate: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Automatically install missing system binaries for macOS or Windows."""
    bin_dir = ensure_local_bin_on_path()
    missing = missing_dependencies(include_ultimate=include_ultimate)
    logs: list[str] = []

    def log(msg: str) -> None:
        logs.append(msg)
        if on_progress is not None:
            on_progress(msg)

    if not missing:
        log("所有必需组件均已安装就绪，无需重复下载。")
        return {"ok": True, "installed": [], "still_missing": [], "bin_dir": str(bin_dir), "logs": logs}

    installed: list[str] = []

    if sys.platform == "darwin":
        if shutil.which("brew") is None:
            raise RuntimeError("未检测到 Homebrew，请先安装 Homebrew (https://brew.sh) 后重试。")
        formulas: list[str] = []
        if "ffmpeg" in missing or "ffprobe" in missing:
            formulas.append("ffmpeg")
        if include_ultimate:
            if "SvtAv1EncApp" in missing:
                formulas.append("svt-av1")
            if "av1an" in missing:
                formulas.append("av1an")
        if formulas:
            log(f"正在通过 Homebrew 安装: {' '.join(formulas)} ...")
            res = subprocess.run(["brew", "install", *formulas], capture_output=True, text=True, check=False)
            if res.returncode != 0:
                raise RuntimeError(f"Homebrew 安装失败: {res.stderr.strip()[-300:]}")
            installed.extend(formulas)

    elif sys.platform == "win32":
        if "ffmpeg" in missing or "ffprobe" in missing:
            if _install_windows_ffmpeg(bin_dir, on_progress=log):
                installed.extend(["ffmpeg", "ffprobe"])
        if include_ultimate and "av1an" in missing:
            if _install_windows_av1an(bin_dir, on_progress=log):
                installed.append("av1an")
            elif shutil.which("cargo") is not None:
                log("直链下载未成功，尝试通过 cargo install av1an 安装...")
                res = subprocess.run(["cargo", "install", "av1an"], capture_output=True, text=True, check=False)
                if res.returncode == 0:
                    installed.append("av1an")
        if include_ultimate and "SvtAv1EncApp" in missing:
            if _install_windows_svtav1(bin_dir, on_progress=log):
                installed.append("SvtAv1EncApp")

    else:
        log("当前为 Linux 环境，请使用系统包管理器安装 ffmpeg（例如 sudo apt install ffmpeg）。")

    ensure_local_bin_on_path()
    still_missing = missing_dependencies(include_ultimate=include_ultimate)
    return {
        "ok": len(still_missing) == 0,
        "installed": installed,
        "still_missing": still_missing,
        "bin_dir": str(bin_dir),
        "logs": logs,
    }
