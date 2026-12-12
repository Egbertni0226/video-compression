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
