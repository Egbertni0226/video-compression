"""Unit tests for vcomp configuration, probing/skip logic, profiles, and encoders."""

from __future__ import annotations

from pathlib import Path

from vcomp.config import (
    CompressionMode,
    ContainerFormat,
    ContentType,
    QualityTier,
    VcompConfig,
    load_config,
    save_config,
)
from vcomp.deps import detect_system_ram_gb, run_doctor
from vcomp.encoders.av1an_av1 import build_av1an_command
from vcomp.encoders.ffmpeg_av1 import build_ffmpeg_command
from vcomp.pipeline import execute_video_pipeline
from vcomp.planner import _select_stratified_timestamps, build_adaptive_plan
from vcomp.probe import VideoInfo, _detect_true_vfr, _parse_side_data, discover_videos, should_skip
from vcomp.profiles import (
    build_audio_args,
    build_color_args,
    build_svtav1_params,
    build_video_filter_args,
    compute_keyint_frames,
    format_av1an_svtav1_params,
    format_ffmpeg_svtav1_params,
)
from vcomp.runner import resolve_output_path
from vcomp.searcher import ProbePoint, _aggregate_segment_scores, _predict_next_crf_secant
from vcomp.triage import SegmentStat, TriageReport, _needs_idet_check, _parse_idet_counts, _triage_anchor_plan, classify_content
from vcomp.verifier import _vmaf_subsample_for_duration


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
    assert live_params["scm"] == "2"
    assert live_params["aq-mode"] == "2"
    assert live_params["enable-qm"] == "1"
    assert live_params["qm-min"] == "2"
    assert live_params["chroma-qm-min"] == "4"
    assert live_params["tf-strength"] == "2"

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


def test_triage_classify_content() -> None:
    assert classify_content(ydif_mean=0.2, ydif_median=0.05, duplicate_ratio=0.75) == "screen"
    assert (
        classify_content(
            ydif_mean=6.0,
            ydif_median=2.5,
            duplicate_ratio=0.35,
            flat_ratio=0.76,
            spatial_energy=6.2,
            sat_mean=64.0,
            noise_sigma=0.7,
        )
        == "anime"
    )
    assert classify_content(ydif_mean=0.63, ydif_median=0.40, duplicate_ratio=0.10) == "low_motion"
    assert classify_content(ydif_mean=18.34, ydif_median=13.28, duplicate_ratio=0.0) == "live"


def test_adaptive_planner_clean_long_video_routes_to_paradigm_b() -> None:
    info = _sample_info(duration=704.2, width=1080, height=1440, audio_bitrate_kbps=192.0)
    triage = TriageReport(
        ydif_mean=18.34,
        ydif_median=13.28,
        duplicate_ratio=0.0,
        noise_sigma=0.0,
        detected_crop=None,
        detected_content="live",
    )
    cfg = VcompConfig(mode=CompressionMode.AUTO, quality_tier=QualityTier.BALANCED)
    plan = build_adaptive_plan(info, triage, cfg, system_ram_gb=8.0)

    assert plan.paradigm == "B_sample_search"
    assert plan.effective_config.film_grain == 0
    assert plan.effective_config.film_grain_denoise == 0
    assert plan.effective_config.audio_bitrate_kbps == 64
    assert plan.effective_config.tune == 5
    assert plan.effective_config.search_metric == "vmaf"
    assert plan.effective_config.enable_qm is True
    assert plan.effective_config.enable_variance_boost is False
    assert plan.effective_config.scm == 2
    assert any(t.owner == "encoder_native" for t in plan.traces)
    assert any(t.owner == "vcomp_heuristic" for t in plan.traces)


def test_adaptive_planner_short_clip_routes_to_fast_search_and_dark_enables_vb() -> None:
    # 60s 544x960 bright clip -> Paradigm B fast proxy search, no VB, no FGS (sigma=3.2 < 4.0)
    info_60s = _sample_info(duration=60.0, width=544, height=960, audio_bitrate_kbps=192.0)
    triage_bright = TriageReport(
        ydif_mean=4.0,
        ydif_median=3.2,
        noise_sigma=3.2,
        yavg_mean=140.0,
        dark_frame_ratio=0.05,
        detected_content="live",
    )
    plan_bright = build_adaptive_plan(
        info_60s, triage_bright, VcompConfig(mode=CompressionMode.AUTO, quality_tier=QualityTier.BALANCED)
    )
    assert plan_bright.paradigm == "B_sample_search"
    assert plan_bright.effective_config.film_grain == 0
    assert plan_bright.effective_config.enable_variance_boost is False
    assert plan_bright.effective_config.tune == 5
    # 544p short_edge <= 600 (+3) + tune=5 offset (+4) added to balanced base 34 -> 41
    assert plan_bright.effective_config.crf == 41

    # Ultra-short 15s dark archival clip -> Paradigm A, tune=0, VB=True
    info_15s = _sample_info(duration=15.0, width=1080, height=1920)
    triage_dark = TriageReport(
        ydif_mean=3.0,
        ydif_median=2.5,
        noise_sigma=1.5,
        yavg_mean=62.0,
        dark_frame_ratio=0.65,
        detected_content="live",
    )
    plan_dark = build_adaptive_plan(
        info_15s, triage_dark, VcompConfig(mode=CompressionMode.AUTO, quality_tier=QualityTier.ARCHIVAL)
    )
    assert plan_dark.paradigm == "A_heuristic"
    assert plan_dark.effective_config.tune == 0
    assert plan_dark.effective_config.enable_variance_boost is True


def test_adaptive_planner_grainy_short_video_and_user_override() -> None:
    info = _sample_info(duration=120.0, audio_bitrate_kbps=64.0)
    triage = TriageReport(
        ydif_mean=4.0,
        ydif_median=3.2,
        noise_sigma=7.5,
        detected_crop="720:960:0:160",
        black_bar_ratio=0.25,
        detected_content="live",
    )
    cfg = VcompConfig(mode=CompressionMode.AUTO, crf=26, quality_tier=QualityTier.BALANCED)
    plan = build_adaptive_plan(info, triage, cfg, user_overrides={"crf"})

    assert plan.paradigm == "A_heuristic"
    assert plan.effective_config.crf == 26  # Layer 4 user override wins
    assert plan.effective_config.film_grain == 12
    assert plan.effective_config.film_grain_denoise == 1
    assert plan.effective_config.crop_filter == "720:960:0:160"
    # Anti-upsampling guardrail: source audio is 64k, must not upsample to 96k
    assert plan.effective_config.audio_bitrate_kbps == 64

    vf_args = build_video_filter_args(plan.effective_config)
    assert vf_args == ["-vf", "crop=720:960:0:160"]


def test_adaptive_planner_screen_recording_enables_vfr_and_voip() -> None:
    info = _sample_info(duration=180.0, audio_bitrate_kbps=128.0)
    triage = TriageReport(
        ydif_mean=0.3,
        ydif_median=0.02,
        duplicate_ratio=0.80,
        noise_sigma=0.1,
        detected_content="screen",
    )
    plan = build_adaptive_plan(info, triage, VcompConfig(mode=CompressionMode.AUTO))
    assert plan.effective_config.content_type == ContentType.SCREEN
    assert plan.effective_config.screen_vfr is True
    assert plan.effective_config.audio_mono_voip is True
    assert plan.effective_config.scm == 1
    assert "-application" in build_audio_args(info, plan.effective_config)


def test_local_bin_path_injection_and_missing_check() -> None:
    import os
    from vcomp.deps import ensure_local_bin_on_path, missing_dependencies

    bin_dir = ensure_local_bin_on_path()
    assert str(bin_dir) in os.environ["PATH"].split(os.pathsep)
    # On this Mac host, core ffmpeg/ffprobe are present
    assert missing_dependencies(include_ultimate=False) == []


def test_ram_adaptive_concurrency_scaling() -> None:
    cfg = VcompConfig()
    px_1080 = 1920 * 1080
    px_4k = 3840 * 2160

    # 8 GB host (e.g. Apple M1 8 GB): conservative to prevent swap
    assert cfg.resolved_workers(ram_gb=8.0, pixels=px_1080) <= 2
    assert cfg.resolved_workers(ram_gb=8.0, pixels=px_4k) == 1
    assert cfg.resolved_probe_parallelism(ram_gb=8.0, pixels=px_1080) == 1
    assert cfg.resolved_batch_concurrency(ram_gb=8.0) == 1

    # 32 GB host (e.g. desktop Windows 32 GB): scales up probes & workers cleanly
    assert cfg.resolved_probe_parallelism(ram_gb=32.0, pixels=px_1080) == 3
    assert cfg.resolved_probe_parallelism(ram_gb=32.0, pixels=px_4k) == 2
    assert cfg.resolved_workers(ram_gb=32.0, pixels=px_1080) >= 2
    assert cfg.resolved_workers(ram_gb=32.0, pixels=px_4k) <= 4


def test_p0_hdr_metadata_passthrough_and_variance_boost() -> None:
    fake_stream = {
        "side_data_list": [
            {"side_data_type": "Display Matrix", "rotation": -90},
            {
                "side_data_type": "Mastering display metadata",
                "green_x": "13250/50000",
                "green_y": "34500/50000",
                "blue_x": "7500/50000",
                "blue_y": "3000/50000",
                "red_x": "34000/50000",
                "red_y": "16000/50000",
                "white_point_x": "15635/50000",
                "white_point_y": "16450/50000",
                "max_luminance": "10000000/10000",
                "min_luminance": "50/10000",
            },
            {
                "side_data_type": "Content light level metadata",
                "max_content": 1000,
                "max_average": 400,
            },
        ]
    }
    rot, mdcv, cll = _parse_side_data(fake_stream)
    assert rot == 270
    assert mdcv == "G(0.2650,0.6900)B(0.1500,0.0600)R(0.6800,0.3200)WP(0.3127,0.3290)L(1000.0000,0.0050)"
    assert cll == "1000,400"

    hdr_info = _sample_info(
        width=3840,
        height=2160,
        rotation=rot,
        is_hdr=True,
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_space="bt2020nc",
        color_range="tv",
        mastering_display=mdcv,
        content_light=cll,
    )
    assert hdr_info.display_width == 2160
    assert hdr_info.display_height == 3840
    assert hdr_info.bpp > 0

    triage = TriageReport(ydif_mean=8.0, ydif_median=6.0, yavg_mean=130.0, dark_frame_ratio=0.05)
    plan = build_adaptive_plan(hdr_info, triage, VcompConfig(mode=CompressionMode.AUTO))
    assert plan.effective_config.enable_variance_boost is True
    assert any(t.knob == "color / HDR" for t in plan.traces)

    svt_params = build_svtav1_params(plan.effective_config, fps=hdr_info.fps, info=hdr_info)
    assert svt_params["color-primaries"] == "9"
    assert svt_params["transfer-characteristics"] == "16"
    assert svt_params["matrix-coefficients"] == "9"
    assert svt_params["color-range"] == "0"
    assert svt_params["mastering-display"] == mdcv
    assert svt_params["content-light"] == "1000,400"

    color_args = build_color_args(hdr_info)
    assert color_args == [
        "-color_primaries",
        "bt2020",
        "-color_trc",
        "smpte2084",
        "-colorspace",
        "bt2020nc",
        "-color_range",
        "tv",
    ]


def test_p0_interlace_vfr_rotation_and_mkv_subtitles() -> None:
    ts_info = _sample_info(
        path=Path("/tmp/broadcast.ts"),
        width=1920,
        height=1080,
        rotation=90,
        sar="4:3",
        fps=24.3,
        r_fps=30.0,
        is_vfr=True,
        field_order="tt",
        subtitle_streams=["ass"],
        has_chapters=True,
    )
    assert ts_info.is_anamorphic is True
    assert _needs_idet_check(ts_info) is True
    assert _parse_idet_counts("Multi frame detection: TFF: 120 BFF: 2 Progressive: 5") == (120, 2, 5)

    triage = TriageReport(
        ydif_mean=6.0,
        ydif_median=5.0,
        is_interlaced=True,
        interlace_scan_type="tff",
        detected_crop="1080:1600:0:160",
        black_bar_ratio=0.16,
    )
    cfg = VcompConfig(
        mode=CompressionMode.AUTO,
        container=ContainerFormat.MKV,
        max_resolution="720",
    )
    plan = build_adaptive_plan(ts_info, triage, cfg)
    assert plan.effective_config.deinterlace is True
    assert plan.effective_config.preserve_vfr is True

    vf_args = build_video_filter_args(plan.effective_config, info=ts_info)
    # bwdif must precede crop; rotated 1080x1920 portrait scales width to 720
    assert vf_args[0] == "-vf"
    assert vf_args[1].startswith("bwdif=mode=send_frame,crop=1080:1600:0:160,scale=720:-2:")
    assert "-fps_mode" in vf_args and "passthrough" in vf_args

    ff_mkv = build_ffmpeg_command(Path("in.ts"), Path("out.mkv"), ts_info, plan.effective_config)
    assert "-map" in ff_mkv and "0:s?" in ff_mkv
    assert "-c:s" in ff_mkv and "copy" in ff_mkv
    assert "-map_chapters" in ff_mkv

    # MP4 container preserves chapters but does not blindly copy ASS subtitles
    mp4_cfg = plan.effective_config.model_copy(update={"container": ContainerFormat.MP4})
    ff_mp4 = build_ffmpeg_command(Path("in.ts"), Path("out.mp4"), ts_info, mp4_cfg)
    assert "0:s?" not in ff_mp4
    assert "-map_chapters" in ff_mp4


def test_refactored_planner_bpp_mono_silence_spatial_and_vfr_guards() -> None:
    # 1. True VFR filter rejects 90kHz muxer clock & progressive 2x field tick rate
    assert _detect_true_vfr(29.306, 90000.0, "progressive") is False
    assert _detect_true_vfr(29.97, 59.94, "progressive") is False
    assert _detect_true_vfr(24.896, 30.0, "progressive") is True

    # 2. Sub-2% macroblock padding SAR (608x1080 SAR 1215:1216) is not flagged as anamorphic
    pad_sar_info = _sample_info(width=608, height=1080, sar="1215:1216")
    assert pad_sar_info.is_anamorphic is False

    # 3. Ultra-low-BPP 60fps H.264 UGC + mono audio -> relaxed VMAF target, mono 40k Opus, higher initial CRF
    low_bpp_mono = _sample_info(
        duration=61.6,
        width=1072,
        height=1920,
        fps=59.94,
        video_codec="h264",
        video_bitrate_kbps=2113.0,
        audio_bitrate_kbps=128.0,
        audio_channels=1,
    )
    assert low_bpp_mono.bpp < 0.02
    tr_ugc = TriageReport(
        ydif_mean=10.5,
        ydif_median=10.1,
        ydif_max=45.0,
        scene_cuts_per_min=15.0,
        spatial_energy=5.3,
        flat_ratio=0.55,
    )
    plan_ugc = build_adaptive_plan(
        low_bpp_mono,
        tr_ugc,
        VcompConfig(mode=CompressionMode.AUTO, quality_tier=QualityTier.BALANCED),
    )
    assert plan_ugc.target_vmaf == 92.3
    assert plan_ugc.recommended_samples == 3
    assert plan_ugc.effective_config.audio_bitrate_kbps == 40
    assert plan_ugc.effective_config.crf == 45  # 34 + 4(tune5) + 2(60fps) + 5(ultra-low BPP)
    assert build_audio_args(low_bpp_mono, plan_ugc.effective_config) == [
        "-c:a",
        "libopus",
        "-ac",
        "1",
        "-b:a",
        "40k",
    ]

    # 4. Near-silent 2kbps audio track must not be bloated to 32-64k
    silent_track_info = _sample_info(audio_bitrate_kbps=2.0, audio_channels=2)
    plan_silent = build_adaptive_plan(silent_track_info, TriageReport(), VcompConfig())
    assert plan_silent.effective_config.audio_bitrate_kbps == 16

    # 5. Auto-detected anime routes to ContentType.ANIME -> tune=0, FGS=0, variance_boost=True
    tr_anime = TriageReport(
        ydif_mean=6.0,
        ydif_median=2.5,
        duplicate_ratio=0.35,
        flat_ratio=0.76,
        spatial_energy=6.2,
        sat_mean=64.0,
        detected_content="anime",
    )
    plan_anime = build_adaptive_plan(_sample_info(duration=120.0), tr_anime, VcompConfig())
    assert plan_anime.effective_config.content_type == ContentType.ANIME
    assert plan_anime.effective_config.tune == 0
    assert plan_anime.effective_config.film_grain == 0
    assert plan_anime.effective_config.enable_variance_boost is True


def test_step4_gpf_routing_long_video_ladder_and_stratified_sampling() -> None:
    # 1. Tiny workload (58s 360p@16.7fps, 3.2 MB -> 0.22 GPF) routes to Paradigm A directly
    tiny_info = _sample_info(
        duration=58.1,
        size_bytes=3_350_000,
        width=360,
        height=640,
        fps=16.667,
        video_bitrate_kbps=456.0,
    )
    plan_tiny = build_adaptive_plan(tiny_info, TriageReport(), VcompConfig())
    assert plan_tiny.paradigm == "A_heuristic"
    assert plan_tiny.search_budget is None

    # 2. Short 90s 4K@60fps (44.8 GPF >= 12) upgrades to Preset 6 fine probe
    short_4k = _sample_info(
        duration=90.0,
        size_bytes=250_000_000,
        width=3840,
        height=2160,
        fps=60.0,
    )
    plan_4k = build_adaptive_plan(short_4k, TriageReport(), VcompConfig())
    assert plan_4k.paradigm == "B_sample_search"
    assert plan_4k.search_budget is not None
    assert plan_4k.search_budget.probe_preset == 6
    assert plan_4k.search_budget.sample_seconds == 4.0

    # 3. Long 30-min video (9 triage anchors -> 6x7s stratified) & 90-min video (12 anchors -> 8x8s)
    assert _triage_anchor_plan(1800.0) == (9, 7.0)
    assert _triage_anchor_plan(5400.0) == (12, 6.0)

    anchors_9 = [
        SegmentStat(timestamp=100.0 + i * 180.0, duration=7.0, ydif_mean=float(2 + i * 3), yavg_mean=135.0)
        for i in range(9)
    ]
    # Make anchor #2 distinctly dark (YAVG=60) so stratified selector must include it
    anchors_9[2].yavg_mean = 60.0
    long_30m = _sample_info(duration=1800.0, size_bytes=600_000_000, width=1080, height=1920, fps=30.0)
    plan_30m = build_adaptive_plan(long_30m, TriageReport(segment_stats=anchors_9), VcompConfig())
    assert plan_30m.paradigm == "B_sample_search"  # Av1an stays manual
    assert plan_30m.search_budget is not None
    assert plan_30m.search_budget.sample_count == 6
    assert plan_30m.search_budget.sample_seconds == 7.0
    assert plan_30m.search_budget.strategy == "stratified"
    assert len(plan_30m.search_budget.timestamps) == 6
    assert anchors_9[0].timestamp in plan_30m.search_budget.timestamps  # calmest
    assert anchors_9[-1].timestamp in plan_30m.search_budget.timestamps  # highest motion
    assert anchors_9[2].timestamp in plan_30m.search_budget.timestamps  # darkest guardrail

    # 4. Ultra-long 90-min video -> 8x8s = 64s total sample coverage, never auto-routes to C_av1an
    anchors_12 = [
        SegmentStat(timestamp=200.0 + i * 400.0, duration=6.0, ydif_mean=float(3 + i * 2), yavg_mean=130.0)
        for i in range(12)
    ]
    long_90m = _sample_info(duration=5400.0, size_bytes=1_400_000_000, width=1080, height=1920, fps=30.0)
    plan_90m = build_adaptive_plan(long_90m, TriageReport(segment_stats=anchors_12), VcompConfig())
    assert plan_90m.paradigm == "B_sample_search"
    assert plan_90m.search_budget is not None
    assert plan_90m.search_budget.sample_count == 8
    assert plan_90m.search_budget.sample_seconds == 8.0
    assert plan_90m.search_budget.strategy == "stratified"
    assert len(plan_90m.search_budget.timestamps) == 8

    # Direct helper edge-case check: returns [] when fewer anchors than requested samples
    assert _select_stratified_timestamps(anchors_9[:2], count=4, duration=600.0, seg_sec=6.0) == []


def test_step5_harmonic_pooling_and_secant_trust_region() -> None:
    # 1. Harmonic mean penalizes a single bad segment more strictly than arithmetic mean
    scores = [96.0, 96.0, 96.0, 96.0, 84.0]
    arith_mean = sum(scores) / len(scores)  # 93.6
    hmean, min_sc = _aggregate_segment_scores(scores)
    assert min_sc == 84.0
    assert hmean < arith_mean
    assert hmean == 93.33

    # 2. Unbracketed Logit-Secant clamps flat high-VMAF slope extrapolation to +/-10 CRF
    flat_probes = [
        ProbePoint(crf=20, score=99.1, metric="vmaf", est_full_mb=100.0, est_percent=90.0, elapsed_seconds=1.0),
        ProbePoint(crf=26, score=98.9, metric="vmaf", est_full_mb=85.0, est_percent=75.0, elapsed_seconds=1.0),
    ]
    next_crf = _predict_next_crf_secant(flat_probes, target=93.5, metric="vmaf", low_crf=27, high_crf=52)
    # Without trust-region clamp, flat slope would shoot straight to 52; clamped to 26 + 10 = 36
    assert next_crf == 36

    # 3. Bracketed Logit-Secant interpolates cleanly inside the bracket without artificial clipping
    bracket_probes = [
        ProbePoint(crf=30, score=95.5, metric="vmaf", est_full_mb=105.0, est_percent=29.0, elapsed_seconds=1.0),
        ProbePoint(crf=36, score=92.9, metric="vmaf", est_full_mb=64.0, est_percent=17.6, elapsed_seconds=1.0),
    ]
    interp_crf = _predict_next_crf_secant(bracket_probes, target=93.5, metric="vmaf", low_crf=31, high_crf=35)
    assert 34 <= interp_crf <= 35


def test_unified_pipeline_doctor_and_verifier_subsampling(tmp_path: Path) -> None:
    import threading

    # 1. Unified doctor report from deps.py
    doc = run_doctor()
    assert doc["core_ok"] is True
    assert len(doc["items"]) >= 6
    assert detect_system_ram_gb() is not None

    # 2. Long-video VMAF verification subsampling tiers
    assert _vmaf_subsample_for_duration(120.0) == 1
    assert _vmaf_subsample_for_duration(600.0) == 3
    assert _vmaf_subsample_for_duration(2400.0) == 5

    # 3. Unified pipeline handles skip, dry_run, and cancellation cleanly (isolated test DB)
    test_db = tmp_path / "test_history.db"
    av1_compact = _sample_info(width=544, height=960, video_codec="av1", video_bitrate_kbps=150.0)
    skip_out = execute_video_pipeline(
        av1_compact.path,
        tmp_path / "out.mp4",
        VcompConfig(),
        info=av1_compact,
        history_db_path=test_db,
    )
    assert skip_out.status == "skipped"

    h264_info = _sample_info(duration=15.0)
    dry_out = execute_video_pipeline(
        h264_info.path,
        tmp_path / "out.mp4",
        VcompConfig(mode=CompressionMode.AUTO),
        info=h264_info,
        cached_triage=TriageReport(ydif_mean=8.0, ydif_median=7.0),
        dry_run=True,
        history_db_path=test_db,
    )
    assert dry_out.status == "dry_run"
    assert dry_out.plan is not None and dry_out.plan.paradigm == "A_heuristic"

    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_out = execute_video_pipeline(
        h264_info.path,
        tmp_path / "out.mp4",
        VcompConfig(mode=CompressionMode.AUTO),
        info=h264_info,
        cancel_event=cancel_ev,
        history_db_path=test_db,
    )
    assert cancel_out.status == "cancelled"


def test_sqlite_history_records_full_pipeline_and_probes(tmp_path: Path) -> None:
    from vcomp.history import (
        get_compression_run_detail,
        list_compression_runs,
        record_compression_run,
    )
    from vcomp.searcher import SearchResult

    db_path = tmp_path / "vcomp_history.db"
    info = _sample_info(duration=334.0, width=960, height=1280, video_bitrate_kbps=3026.0)
    triage = TriageReport(
        ydif_mean=11.81,
        ydif_median=11.4,
        ydif_max=38.06,
        noise_sigma=0.0,
        spatial_energy=2.28,
        flat_ratio=0.801,
        yavg_mean=140.0,
        dark_frame_ratio=0.0,
        detected_content="live",
    )
    cfg = VcompConfig(mode=CompressionMode.AUTO, quality_tier=QualityTier.BALANCED)
    plan = build_adaptive_plan(info, triage, cfg)
    search_res = SearchResult(
        best_crf=42,
        best_score=95.0,
        metric="vmaf",
        est_full_mb=16.94,
        est_percent=12.7,
        probes=[
            ProbePoint(crf=36, score=96.87, min_score=94.19, metric="vmaf", est_full_mb=23.78, est_percent=17.8, elapsed_seconds=19.2),
            ProbePoint(crf=42, score=95.00, min_score=91.02, metric="vmaf", est_full_mb=16.94, est_percent=12.7, elapsed_seconds=24.8),
        ],
    )

    run_id = record_compression_run(
        input_path=info.path,
        output_path=tmp_path / "out.mp4",
        status="compressed",
        source="web",
        elapsed_seconds=120.5,
        original_size_bytes=133_000_000,
        compressed_size_bytes=19_800_000,
        vmaf_score=94.62,
        info=info,
        triage=triage,
        plan=plan,
        search_result=search_res,
        effective_config=plan.effective_config.model_copy(update={"crf": 42}),
        command_line="ffmpeg -i sample.mp4 -crf 42 out.mp4",
        logs=["[12:00:00] started", "[12:02:00] done"],
        db_path=db_path,
    )
    assert run_id > 0

    runs = list_compression_runs(limit=10, db_path=db_path)
    assert len(runs) == 1
    assert runs[0]["status"] == "compressed"
    assert runs[0]["final_crf"] == 42
    assert runs[0]["vmaf_score"] == 94.62
    assert runs[0]["probe_count"] == 2
    assert runs[0]["ydif_mean"] == 11.81

    detail = get_compression_run_detail(run_id, db_path=db_path)
    assert detail is not None
    assert len(detail["probe_points"]) == 2
    assert detail["probe_points"][1]["crf"] == 42
    assert detail["probe_points"][1]["min_score"] == 91.02
    assert len(detail["traces"]) >= 5
    assert detail["logs"] == ["[12:00:00] started", "[12:02:00] done"]
