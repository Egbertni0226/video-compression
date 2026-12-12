"""SQLite persistence for recording complete 7-step compression execution telemetry."""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vcomp.config import VcompConfig
from vcomp.planner import AdaptivePlan
from vcomp.probe import VideoInfo
from vcomp.searcher import SearchResult
from vcomp.triage import TriageReport

DEFAULT_HISTORY_DB_NAME = "vcomp_history.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS compression_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uuid TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL DEFAULT 'cli',
    created_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    elapsed_seconds REAL NOT NULL DEFAULT 0.0,

    input_path TEXT NOT NULL,
    input_name TEXT NOT NULL,
    output_path TEXT,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',

    original_size_bytes INTEGER NOT NULL DEFAULT 0,
    compressed_size_bytes INTEGER NOT NULL DEFAULT 0,
    reduction_pct REAL NOT NULL DEFAULT 0.0,
    duration REAL,
    width INTEGER,
    height INTEGER,
    fps REAL,
    video_codec TEXT,
    video_bitrate_kbps REAL,
    bpp REAL,
    audio_codec TEXT,
    audio_bitrate_kbps REAL,
    is_hdr INTEGER,
    is_vfr INTEGER,
    is_hw_bloated INTEGER,

    detected_content TEXT,
    ydif_mean REAL,
    ydif_median REAL,
    ydif_max REAL,
    noise_sigma REAL,
    spatial_energy REAL,
    flat_ratio REAL,
    yavg_mean REAL,
    dark_frame_ratio REAL,
    scene_cuts_per_min REAL,
    duplicate_ratio REAL,
    detected_crop TEXT,

    mode TEXT,
    quality_tier TEXT,
    paradigm TEXT,
    paradigm_reason TEXT,
    target_vmaf REAL,
    target_xpsnr REAL,
    initial_crf INTEGER,
    final_crf INTEGER,
    preset INTEGER,
    tune INTEGER,
    enable_qm INTEGER,
    enable_variance_boost INTEGER,
    film_grain INTEGER,
    film_grain_denoise INTEGER,
    audio_target_kbps INTEGER,
    container TEXT,
    command_line TEXT,

    search_metric TEXT,
    probe_count INTEGER NOT NULL DEFAULT 0,
    search_best_score REAL,
    search_est_mb REAL,
    vmaf_score REAL,

    probe_json TEXT,
    triage_json TEXT,
    traces_json TEXT,
    probes_json TEXT,
    config_json TEXT,
    logs_json TEXT
);

CREATE TABLE IF NOT EXISTS probe_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL,
    round_idx INTEGER NOT NULL,
    crf INTEGER NOT NULL,
    metric TEXT NOT NULL,
    score REAL NOT NULL,
    min_score REAL,
    est_full_mb REAL NOT NULL,
    est_percent REAL NOT NULL,
    elapsed_seconds REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES compression_runs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_runs_created_at ON compression_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_runs_input_name ON compression_runs(input_name);
CREATE INDEX IF NOT EXISTS idx_runs_status ON compression_runs(status);
CREATE INDEX IF NOT EXISTS idx_probes_run_id ON probe_points(run_id);
"""


def get_history_db_path(db_path: Path | None = None) -> Path:
    """Resolve SQLite history DB path (override > VCOMP_HISTORY_DB env > cwd/vcomp_history.db)."""
    if db_path is not None:
        return db_path
    env_path = os.environ.get("VCOMP_HISTORY_DB")
    if env_path:
        return Path(env_path).expanduser().resolve()
    return Path.cwd() / DEFAULT_HISTORY_DB_NAME


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = get_history_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(_SCHEMA_SQL)
    return conn


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def record_compression_run(
    *,
    input_path: Path,
    output_path: Path | None,
    status: str,
    reason: str = "",
    source: str = "cli",
    created_at: str | None = None,
    finished_at: str | None = None,
    elapsed_seconds: float = 0.0,
    original_size_bytes: int = 0,
    compressed_size_bytes: int = 0,
    vmaf_score: float | None = None,
    info: VideoInfo | None = None,
    triage: TriageReport | None = None,
    plan: AdaptivePlan | None = None,
    search_result: SearchResult | None = None,
    effective_config: VcompConfig | None = None,
    command_line: str = "",
    logs: list[str] | None = None,
    db_path: Path | None = None,
) -> int:
    """Insert a complete compression run + all CRF probe points into SQLite."""
    now_iso = _utc_now_iso()
    start_iso = created_at or now_iso
    end_iso = finished_at or now_iso
    run_uuid = uuid.uuid4().hex

    orig_bytes = original_size_bytes or (info.size_bytes if info is not None else 0)
    reduction_pct = (
        round((1.0 - compressed_size_bytes / orig_bytes) * 100.0, 2)
        if orig_bytes > 0 and compressed_size_bytes > 0
        else 0.0
    )

    initial_crf = plan.effective_config.crf if plan is not None else (
        effective_config.crf if effective_config is not None else None
    )
    final_crf = effective_config.crf if effective_config is not None else initial_crf

    probe_json = info.model_dump_json() if info is not None else None
    triage_json = triage.model_dump_json() if triage is not None else None
    traces_json = (
        json.dumps([t.model_dump() for t in plan.traces], ensure_ascii=False)
        if plan is not None
        else None
    )
    probes_json = (
        json.dumps([p.model_dump() for p in search_result.probes], ensure_ascii=False)
        if search_result is not None
        else None
    )
    config_json = effective_config.model_dump_json() if effective_config is not None else None
    logs_json = json.dumps(logs, ensure_ascii=False) if logs else None

    row = (
        run_uuid,
        source,
        start_iso,
        end_iso,
        round(elapsed_seconds, 2),
        str(input_path),
        input_path.name,
        str(output_path) if output_path is not None else None,
        status,
        reason,
        orig_bytes,
        compressed_size_bytes,
        reduction_pct,
        info.duration if info else None,
        info.width if info else None,
        info.height if info else None,
        info.fps if info else None,
        info.video_codec if info else None,
        info.video_bitrate_kbps if info else None,
        round(info.bpp, 5) if info else None,
        info.audio_codec if info else None,
        info.audio_bitrate_kbps if info else None,
        int(info.is_hdr) if info else None,
        int(info.is_vfr) if info else None,
        int(info.is_hw_bloated) if info else None,
        triage.detected_content if triage else None,
        triage.ydif_mean if triage else None,
        triage.ydif_median if triage else None,
        triage.ydif_max if triage else None,
        triage.noise_sigma if triage else None,
        triage.spatial_energy if triage else None,
        triage.flat_ratio if triage else None,
        triage.yavg_mean if triage else None,
        triage.dark_frame_ratio if triage else None,
        triage.scene_cuts_per_min if triage else None,
        triage.duplicate_ratio if triage else None,
        triage.detected_crop if triage else None,
        effective_config.mode.value if effective_config else None,
        effective_config.quality_tier.value if effective_config else None,
        plan.paradigm if plan else None,
        plan.paradigm_reason if plan else None,
        plan.target_vmaf if plan else None,
        plan.target_xpsnr if plan else None,
        initial_crf,
        final_crf,
        effective_config.preset if effective_config else None,
        effective_config.tune if effective_config else None,
        int(effective_config.enable_qm) if effective_config else None,
        int(effective_config.enable_variance_boost) if effective_config else None,
        effective_config.film_grain if effective_config else None,
        effective_config.film_grain_denoise if effective_config else None,
        effective_config.audio_bitrate_kbps if effective_config else None,
        effective_config.container.value if effective_config else None,
        command_line or None,
        search_result.metric if search_result else None,
        len(search_result.probes) if search_result else 0,
        search_result.best_score if search_result else None,
        search_result.est_full_mb if search_result else None,
        vmaf_score,
        probe_json,
        triage_json,
        traces_json,
        probes_json,
        config_json,
        logs_json,
    )

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO compression_runs (
                run_uuid, source, created_at, finished_at, elapsed_seconds,
                input_path, input_name, output_path, status, reason,
                original_size_bytes, compressed_size_bytes, reduction_pct,
                duration, width, height, fps, video_codec, video_bitrate_kbps, bpp,
                audio_codec, audio_bitrate_kbps, is_hdr, is_vfr, is_hw_bloated,
                detected_content, ydif_mean, ydif_median, ydif_max, noise_sigma,
                spatial_energy, flat_ratio, yavg_mean, dark_frame_ratio,
                scene_cuts_per_min, duplicate_ratio, detected_crop,
                mode, quality_tier, paradigm, paradigm_reason,
                target_vmaf, target_xpsnr, initial_crf, final_crf,
                preset, tune, enable_qm, enable_variance_boost,
                film_grain, film_grain_denoise, audio_target_kbps, container, command_line,
                search_metric, probe_count, search_best_score, search_est_mb, vmaf_score,
                probe_json, triage_json, traces_json, probes_json, config_json, logs_json
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?
            )
            """,
            row,
        )
        run_id = int(cur.lastrowid or 0)
        if search_result is not None and search_result.probes:
            conn.executemany(
                """
                INSERT INTO probe_points (
                    run_id, round_idx, crf, metric, score, min_score,
                    est_full_mb, est_percent, elapsed_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        idx + 1,
                        p.crf,
                        p.metric,
                        p.score,
                        p.min_score,
                        p.est_full_mb,
                        p.est_percent,
                        p.elapsed_seconds,
                    )
                    for idx, p in enumerate(search_result.probes)
                ],
            )
        conn.commit()
    return run_id


def list_compression_runs(
    limit: int = 50,
    status: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query recent compression runs from SQLite (newest first)."""
    with _connect(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM compression_runs WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, max(1, limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM compression_runs ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        return [dict(r) for r in rows]


def get_compression_run_detail(run_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Fetch a single run with decoded JSON fields and its probe_points rows."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM compression_runs WHERE id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        probes = conn.execute(
            "SELECT * FROM probe_points WHERE run_id = ? ORDER BY round_idx ASC",
            (run_id,),
        ).fetchall()
        data["probe_points"] = [dict(p) for p in probes]
        for jkey in ("probe_json", "triage_json", "traces_json", "probes_json", "config_json", "logs_json"):
            if data.get(jkey):
                try:
                    data[jkey.replace("_json", "")] = json.loads(data[jkey])
                except json.JSONDecodeError:
                    pass
        return data
