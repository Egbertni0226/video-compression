"""Tests for vcomp Studio FastAPI + WebSocket backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from vcomp.web.app import create_app


def test_web_index_and_state_and_doctor() -> None:
    app = create_app()
    with TestClient(app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "vcomp Studio" in res.text

        state_res = client.get("/api/state")
        assert state_res.status_code == 200
        data = state_res.json()
        assert data["is_running"] is False
        assert data["tasks"] == []

        doc_res = client.get("/api/doctor")
        assert doc_res.status_code == 200
        doc = doc_res.json()
        assert len(doc["items"]) == 8
        assert doc["core_ok"] is True
        assert doc["all_ok"] is True
        names = [item["name"] for item in doc["items"]]
        assert "av1an" in names
        assert "SvtAv1EncApp" in names


def test_web_scan_and_preview_real_clip() -> None:
    clip = Path(__file__).resolve().parent.parent / "benchmark_out" / "clip15s.mp4"
    if not clip.exists():
        return

    app = create_app()
    with TestClient(app) as client:
        scan_res = client.post("/api/scan", json={"path": str(clip), "recursive": False})
        assert scan_res.status_code == 200
        tasks = scan_res.json()["tasks"]
        assert len(tasks) == 1
        vid_id = tasks[0]["id"]

        prev_res = client.post(
            "/api/preview",
            json={"video_id": vid_id, "overrides": [], "run_triage": True},
        )
        assert prev_res.status_code == 200
        prev = prev_res.json()
        assert prev["triage"] is not None
        assert len(prev["traces"]) >= 5
        assert "libsvtav1" in prev["command_preview"]

        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "snapshot"
            assert len(msg["payload"]["tasks"]) == 1


def test_web_start_compression_e2e(tmp_path: Path) -> None:
    import time

    clip = Path(__file__).resolve().parent.parent / "benchmark_out" / "clip15s.mp4"
    if not clip.exists():
        return

    app = create_app()
    with TestClient(app) as client:
        scan_res = client.post("/api/scan", json={"path": str(clip), "recursive": False})
        vid_id = scan_res.json()["tasks"][0]["id"]

        start_res = client.post(
            "/api/start",
            json={
                "video_ids": [vid_id],
                "overrides": ["preset"],
                "config": {
                    "mode": "auto",
                    "quality_tier": "balanced",
                    "preset": 8,
                    "output_dir": str(tmp_path),
                    "verify_vmaf": False,
                },
            },
        )
        assert start_res.status_code == 200

        # Wait up to 30s for background worker to finish encoding clip15s.mp4 at preset 8
        deadline = time.time() + 30.0
        final_task = None
        while time.time() < deadline:
            snap = client.get("/api/state").json()
            final_task = snap["tasks"][0]
            if not snap["is_running"] and final_task["status"] in ("completed", "failed", "skipped"):
                break
            time.sleep(0.5)

        assert final_task is not None
        assert final_task["status"] == "completed", final_task["status_text"]
        assert final_task["compressed_mb"] < final_task["size_mb"]
        assert Path(final_task["output_path"]).exists()


def test_web_scan_trailing_space_folder_and_quoted_paths(tmp_path: Path) -> None:
    from vcomp.web.manager import resolve_user_input_path

    # Real folder whose name literally ends with a space (common on macOS)
    spaced_dir = tmp_path / "demo folder "
    spaced_dir.mkdir()
    resolved_target = spaced_dir.resolve()

    # 1. Exact path with trailing space
    assert resolve_user_input_path(str(spaced_dir)) == resolved_target
    # 2. Quoted paths copied from Terminal / Finder
    assert resolve_user_input_path(f'"{spaced_dir}"') == resolved_target
    assert resolve_user_input_path(f"'{spaced_dir}'") == resolved_target
    # 3. Backslash-escaped path dragged into Terminal
    escaped = str(spaced_dir).replace(" ", r"\ ")
    assert resolve_user_input_path(escaped) == resolved_target
    # 4. Clipboard-stripped trailing space fallback
    assert resolve_user_input_path(str(spaced_dir).rstrip(" ")) == resolved_target

    # 5. Live /api/scan on the trailing-space folder succeeds (200 OK)
    app = create_app()
    with TestClient(app) as client:
        res = client.post("/api/scan", json={"path": str(spaced_dir), "recursive": True})
        assert res.status_code == 200
        assert Path(res.json()["scan_path"]).resolve() == resolved_target
