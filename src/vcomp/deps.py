"""Cross-platform binary dependency management (.vcomp_bin PATH injection + auto-setup)."""

from __future__ import annotations

import json
import os
import shutil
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
AV1AN_LATEST_API = "https://api.github.com/repos/rust-av/Av1an/releases/latest"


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
    """Download latest Windows av1an.exe from rust-av/Av1an GitHub Releases."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(AV1AN_LATEST_API, headers={"User-Agent": "vcomp-setup/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            release = json.loads(resp.read().decode("utf-8"))
        assets = release.get("assets", [])
        win_asset = next(
            (
                a
                for a in assets
                if "win" in a.get("name", "").lower()
                and (a.get("name", "").lower().endswith(".exe") or a.get("name", "").lower().endswith(".zip"))
            ),
            None,
        )
        if win_asset is None:
            return False
        url = win_asset["browser_download_url"]
        name = win_asset["name"].lower()
        if on_progress:
            on_progress(f"正在下载 Av1an: {win_asset['name']}")
        with tempfile.TemporaryDirectory() as td:
            dl_path = Path(td) / name
            _download_file(url, dl_path, on_progress=on_progress)
            if name.endswith(".exe"):
                shutil.copy2(dl_path, bin_dir / "av1an.exe")
                return True
            with zipfile.ZipFile(dl_path, "r") as zf:
                for member in zf.namelist():
                    if Path(member).name.lower() == "av1an.exe":
                        with zf.open(member) as src, (bin_dir / "av1an.exe").open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        return True
    except Exception as exc:
        if on_progress:
            on_progress(f"Av1an 自动下载跳过: {exc}")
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
        if include_ultimate and "SvtAv1EncApp" in missing:
            log("提示：ultimate 分镜模式还需独立 SvtAv1EncApp.exe（核心 auto / practical 模式仅需 FFmpeg 即可直接运行）。")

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
