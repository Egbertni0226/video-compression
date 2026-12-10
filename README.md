# vcomp — 画质几乎无损的 AV1 视频压缩工具

独立可运行的 `uv` Python CLI 项目，聚焦**视觉透明（VMAF 93–95）下的极致体积压缩**，提供两种可自由切换的 AV1 10-bit 压缩模式：

| 模式 | 定位 | 底层引擎 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`practical`（日常最实用）** | 速度与体积平衡 | FFmpeg `libsvtav1` 10-bit (`preset 4`, `crf 22`, `tune=0`) + `libopus 128k` | 日常主力批量压缩，速度快、画质视觉透明 |
| **`ultimate`（极致天花板）** | 单文件极限省空间 | Av1an 分镜目标质量 (`--target-quality 95`) + `SvtAv1EncApp` 10-bit + `libopus 128k` | 收藏归档，按镜头逐段锁死 VMAF，比静态 CRF 再省 15%–30% |

## 环境要求

本机需具备 `ffmpeg`（含 `libsvtav1`、`libopus`、`libvmaf`），若使用 `ultimate` 模式还需 `av1an` 与 `svt-av1`：

```bash
brew install ffmpeg svt-av1 av1an
```

安装 Python 依赖并一键自检：

```bash
uv sync
uv run vcomp doctor
```

## 快速上手

### 1. 交互式菜单（推荐，不用记参数）
不传 `--mode` 直接指定文件或目录，终端会弹出菜单让你选择压缩模式、输出容器（`.mp4` / `.mkv`）、片源类型（实拍 / 动漫 / 录屏）、CRF/VMAF 与是否校验画质：

```bash
uv run vcomp compress /path/to/video_or_dir
```

### 2. 命令行直达（适合批量处理）

```bash
# 日常最实用模式（默认输出到同级 compressed/ 目录，不改原片）
uv run vcomp compress /path/to/videos --mode practical --container mp4 --verify

# 极致天花板模式（Av1an 分镜目标质量 VMAF 95，输出 MKV）
uv run vcomp compress /path/to/video.mp4 --mode ultimate --container mkv --target-vmaf 95

# 先预览待处理与自动跳过的文件清单（不实际压制）
uv run vcomp compress /path/to/videos --mode practical --dry-run

# 指定独立输出目录
uv run vcomp compress /path/to/videos --mode practical --output-dir /path/to/out

# 验收通过后直接替换原文件（保留原修改时间）
uv run vcomp compress /path/to/videos --mode practical --replace
```

### 3. 持久化默认设置

```bash
# 查看当前生效配置
uv run vcomp config --show

# 交互式修改并保存到本地 vcomp.toml
uv run vcomp config --edit
```

## 安全与防翻车机制

* **智能跳过已压缩文件**：通过 `ffprobe` 自动跳过已是低码率 AV1/HEVC 的文件，避免二次压缩导致画质劣化（可用 `--force` 强制重压）。
* **音频免损直通**：原片已是低码率 Opus 时自动 `-c:a copy`，否则转 `libopus 128k`（听觉透明）。
* **原子安全落盘**：先压至临时文件 → 校验可正常解码、时长一致且**体积确实缩小** → 才正式落盘并保留原文件时间戳。
* **断点续传**：`ultimate` 模式启用 Av1an `--resume`，大文件意外中断可续压。
