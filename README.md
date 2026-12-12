# vcomp — 画质几乎无损的 AV1 视频压缩工具

独立可运行的 `uv` Python CLI 项目，聚焦**视觉透明（VMAF 93–95）下的极致体积压缩**，提供两种可自由切换的 AV1 10-bit 压缩模式：

| 模式 | 定位 | 底层实现 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`auto`（智能自适应 · 推荐）** | 7 步全自动“看片下菜碟” | ①元数据快检 → ②轻量体检 + Wavelet-MAD 噪点σ → ③四层锁参数(`DecisionTrace`) → ④范式路由 → ⑤中长片抽样二分搜 CRF (`xpsnr`/`vmaf`) → ⑥压制 → ⑦安全验收 | **日常主力首选**：短片秒级定参、中长片自动锁画质压到最小体积 |
| **`practical`（手动日常）** | 手动指定 CRF 压制 | FFmpeg `libsvtav1` 10-bit + `libopus` | 需要固定 CRF 批量统一压制时 |
| **`ultimate`（极致天花板）** | 单文件极限省空间 | Av1an 分镜目标质量 (`--target-quality 95`) + `SvtAv1EncApp` 10-bit + `libopus` | 多镜头长片收藏，按镜头逐段锁死 VMAF |

## 环境要求（macOS & Windows 一键自动配齐）

首次在新电脑拉下项目后，只需两条命令即可自动装齐 Python 依赖与底层 FFmpeg（免手动找安装包、免改系统 PATH）：

```bash
uv sync
uv run vcomp setup          # 自动下载完整版 FFmpeg 到项目本地 .vcomp_bin/（macOS 调 Homebrew，Windows 自动下载便携完整版）
# 如需 ultimate 分镜模式：uv run vcomp setup --all
uv run vcomp doctor         # 验证全部组件就绪
```

> 也可以直接启动 `uv run vcomp ui`，在网页顶部切换到「本机环境自检」，点击 **「一键安装核心组件 (FFmpeg)」** 完成自动安装。

## 快速上手

### 0. 可视化 Web 工作台（推荐）
一键启动本地 `vcomp Studio`（FastAPI + WebSocket），在浏览器里扫描目录、实时查看 7 步执行进度、体检数据、`DecisionTrace` 决策单、抽样搜 CRF 曲线与动态调参：

```bash
uv run vcomp ui
# 默认打开 http://127.0.0.1:8765（可加 --port 8888 或 --no-browser）
```

### 1. 交互式菜单（命令行）
不传 `--mode` 直接指定文件或目录，终端会弹出菜单让你选择压缩模式、输出容器（`.mp4` / `.mkv`）、片源类型（实拍 / 动漫 / 录屏）、CRF/VMAF 与是否校验画质：

```bash
uv run vcomp compress /path/to/video_or_dir
```

### 2. 命令行直达（适合批量处理）

```bash
# 智能自适应模式（推荐！自动体检 + 四层决策追踪 + 中长片抽样搜 CRF）
uv run vcomp compress /path/to/videos --mode auto --quality balanced

# 仅跑体检与四层参数规划预览（不实际压制，看 DecisionTrace 决策依据）
uv run vcomp compress /path/to/video.mp4 --mode auto --dry-run

# 省空间 / 收藏档位自由切换（archival / balanced / compact / extreme）
uv run vcomp compress /path/to/videos --mode auto --quality compact --container mp4

# 日常手动指定 CRF 模式
uv run vcomp compress /path/to/videos --mode practical --crf 32 --verify

# 极致天花板模式（Av1an 分镜目标质量 VMAF 95，输出 MKV）
uv run vcomp compress /path/to/video.mp4 --mode ultimate --container mkv --target-vmaf 95

# 验收通过后直接替换原文件（保留原修改时间）
uv run vcomp compress /path/to/videos --mode auto --replace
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
