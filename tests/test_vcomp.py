"""Unit tests for vcomp configuration, probing/skip logic, profiles, and encoders."""

from __future__ import annotations

from pathlib import Path

from vcomp.config import (
    CompressionMode,
    ContainerFormat,
    ContentType,
    VcompConfig,
    load_config,
    save_config,
)
from vcomp.encoders.av1an_av1 import build_av1an_command
from vcomp.encoders.ffmpeg_av1 import build_ffmpeg_command
from vcomp.probe import VideoInfo, discover_videos, should_skip
from vcomp.profiles import (
    build_audio_args,
    build_svtav1_params,
    compute_keyint_frames,
    format_av1an_svtav1_params,
    format_ffmpeg_svtav1_params,
)
from vcomp.runner import resolve_output_path


def _sample_info(**overrides: object) -> VideoInfo:
    defaults = {
        "path": Path("/tmp/sample.mp4"),
        "size_bytes": 185_000_000,
        "duration": 180.0,
        "width": 720,
        "height": 1280,
        "fps": 30.0,
        "video_codec": "h264",
        "video_bitrate_kbps": 8024.0,
        "pix_fmt": "yuv420p",
        "has_audio": True,
        "audio_codec": "aac",
        "audio_bitrate_kbps": 192.0,
        "audio_channels": 2,
    }
    defaults.update(overrides)
    return VideoInfo(**defaults)


def test_config_roundtrip(tmp_path: Path) -> None:
    cfg = VcompConfig(
        mode=CompressionMode.ULTIMATE,
        container=ContainerFormat.MKV,
        content_type=ContentType.ANIME,
        crf=20,
        target_vmaf=96.0,
        verify_vmaf=True,
    )
    cfg_file = tmp_path / "vcomp.toml"
    save_config(cfg, cfg_file)
    loaded = load_config(cfg_file)
    assert loaded == cfg


def test_should_skip_low_bitrate_av1_and_keep_high_bitrate_h264() -> None:
    # Bilibili-style low-bitrate AV1 sample -> skip
    av1_small = _sample_info(
        width=544,
        height=960,
        video_codec="av1",
        video_bitrate_kbps=151.0,
    )
    skip, reason = should_skip(av1_small, force=False)
    assert skip is True
    assert "AV1" in reason

    # Force overrides skip
    skip_forced, _ = should_skip(av1_small, force=True)
    assert skip_forced is False

    # High-bitrate H.264 -> do not skip
    h264_big = _sample_info(video_codec="h264", video_bitrate_kbps=8024.0)
    skip_h264, _ = should_skip(h264_big, force=False)
    assert skip_h264 is False


def test_svtav1_params_by_content_type() -> None:
    assert compute_keyint_frames(30.0) == 300
    assert compute_keyint_frames(0.0) == 240

    live_cfg = VcompConfig(content_type=ContentType.LIVE, film_grain=12)
    live_params = build_svtav1_params(live_cfg, fps=30.0)
    assert live_params["film-grain"] == "12"
    assert live_params["film-grain-denoise"] == "0"
    assert "scm" not in live_params

    anime_cfg = VcompConfig(content_type=ContentType.ANIME, film_grain=12)
    anime_params = build_svtav1_params(anime_cfg, fps=24.0)
    assert anime_params["film-grain"] == "0"

    screen_cfg = VcompConfig(content_type=ContentType.SCREEN)
    screen_params = build_svtav1_params(screen_cfg, fps=30.0)
    assert screen_params["scm"] == "1"
    assert screen_params["film-grain"] == "0"

    assert "tune=0" in format_ffmpeg_svtav1_params(live_params)
    assert "--preset 4" in format_av1an_svtav1_params(live_cfg, fps=30.0)


def test_audio_args_copy_compact_opus_and_transcode_aac() -> None:
    cfg = VcompConfig(audio_bitrate_kbps=128)
    aac_info = _sample_info(audio_codec="aac", audio_bitrate_kbps=192.0)
    assert build_audio_args(aac_info, cfg) == ["-c:a", "libopus", "-b:a", "128k"]

    opus_info = _sample_info(audio_codec="opus", audio_bitrate_kbps=96.0)
    assert build_audio_args(opus_info, cfg) == ["-c:a", "copy"]

    silent_info = _sample_info(has_audio=False)
    assert build_audio_args(silent_info, cfg) == ["-an"]


def test_build_ffmpeg_and_av1an_commands() -> None:
    info = _sample_info()
    cfg_mp4 = VcompConfig(
        mode=CompressionMode.PRACTICAL,
        container=ContainerFormat.MP4,
        crf=22,
        preset=4,
    )
    ff_cmd = build_ffmpeg_command(Path("in.mp4"), Path("out.mp4"), info, cfg_mp4)
    assert "libsvtav1" in ff_cmd
    assert "yuv420p10le" in ff_cmd
    assert "+faststart" in ff_cmd

    cfg_ult = VcompConfig(
        mode=CompressionMode.ULTIMATE,
        container=ContainerFormat.MKV,
        target_vmaf=95.0,
        av1an_workers=4,
    )
    av_cmd = build_av1an_command(
        Path("in.mp4"),
        Path("out.mkv"),
        Path("/tmp/vcomp_tmp"),
        info,
        cfg_ult,
    )
    assert av_cmd[0] == "av1an"
    assert "--target-quality" in av_cmd
    assert "95.0" in av_cmd
    assert "--workers" in av_cmd
    assert "4" in av_cmd


def test_resolve_output_path_and_discovery(tmp_path: Path) -> None:
    sub = tmp_path / "album"
    sub.mkdir()
    vid = sub / "clip.mp4"
    vid.write_bytes(b"fake")
    # Should ignore files inside compressed/
    comp_dir = tmp_path / "compressed"
    comp_dir.mkdir()
    (comp_dir / "ignored.mp4").write_bytes(b"fake")

    found = discover_videos(tmp_path, recursive=True)
    assert found == [vid]

    cfg_default = VcompConfig(container=ContainerFormat.MKV)
    out = resolve_output_path(vid, root_dir=tmp_path, config=cfg_default)
    assert out == tmp_path / "compressed" / "album" / "clip.mkv"

    cfg_replace = VcompConfig(container=ContainerFormat.MP4, replace_original=True)
    out_rep = resolve_output_path(vid, root_dir=tmp_path, config=cfg_replace)
    assert out_rep == sub / "clip.mp4"
