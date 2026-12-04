"""Integration tests for Flask API routes and MongoDB aggregation pipelines."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from database_manager import DatabaseManager, local_today_str  # noqa: E402
from face_engine import FaceEngine  # noqa: E402


@pytest.fixture()
def test_client():
    mongo_uri = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
    db_name = "nexus_vision_pytest"
    db = DatabaseManager(mongo_uri=mongo_uri, db_name=db_name)
    try:
        db.ping()
    except Exception as exc:
        pytest.skip(f"MongoDB not reachable for integration test: {exc}")

    db.client.drop_database(db_name)
    db.ensure_indexes()
    engine = FaceEngine(backend="opencv_fallback")
    app, _sio = create_app(db_manager=db, face_engine=engine, start_camera_reset=False)
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client, db

    db.client.drop_database(db_name)
    db.close()


def test_auth_camera_and_attendance_pipeline(test_client) -> None:
    client, db = test_client

    # Unauthenticated check
    res = client.get("/api/me")
    assert res.status_code == 401

    # Signup + Login
    res = client.post(
        "/api/signup",
        json={"username": "tester", "password": "password123", "confirm_password": "password123"},
    )
    assert res.status_code == 201

    res = client.post("/login", data={"username": "tester", "password": "password123"})
    assert res.status_code == 200
    assert res.get_json()["success"] is True

    res = client.get("/api/me")
    assert res.status_code == 200
    assert res.get_json()["username"] == "tester"

    # Camera CRUD (both System index and RTSP URL)
    res = client.post(
        "/api/cameras",
        json={"name": "Lobby Cam", "rtsp_url": "0", "camera_type": "entry"},
    )
    assert res.status_code == 201
    cam_id = res.get_json()["camera"]["id"]
    assert res.get_json()["camera"]["rtsp_url"] == 0

    res_rtsp = client.post(
        "/api/cameras",
        json={
            "name": "Gate RTSP",
            "rtsp_url": "rtsp://admin:pass@192.168.1.50:554/stream1",
            "camera_type": "exit",
        },
    )
    assert res_rtsp.status_code == 201
    rtsp_cam_id = res_rtsp.get_json()["camera"]["id"]

    res = client.get("/api/cameras")
    assert res.status_code == 200
    cams = res.get_json()
    assert len(cams) == 2
    assert cams[0]["name"] == "Lobby Cam"

    # Discover endpoint returns JSON list cleanly
    res_disc = client.get("/api/cameras/discover")
    assert res_disc.status_code == 200
    assert isinstance(res_disc.get_json()["cameras"], list)

    # Empty source test fails cleanly with 422
    res_test_empty = client.post("/api/cameras/test_source", json={"rtsp_url": ""})
    assert res_test_empty.status_code == 422

    assert client.delete(f"/api/cameras/{rtsp_cam_id}").status_code == 200

    # Seed recognized person + logs and verify aggregation endpoints
    person = db.create_recognized_person(
        name="Dhruv Patel",
        designation="ML Engineer",
        employee_id="NV-101",
        embeddings=[{"vector": [0.1] * 128, "image_path": "/static/uploads/enrolled/p.jpg"}],
        primary_image_path="/static/uploads/enrolled/p.jpg",
    )
    today = local_today_str()
    now_utc = datetime.now(timezone.utc)
    db.insert_detection_log(
        person_id=person["id"],
        person_type="recognized",
        camera_id=cam_id,
        camera_name="Lobby Cam",
        camera_type="entry",
        snapshot_path="/static/uploads/snapshots/s1.jpg",
        confidence=0.91,
        detected_at=now_utc,
    )

    stats = client.get("/api/dashboard_stats").get_json()
    assert stats["persons"] == 1
    assert stats["cameras"] == 1
    assert stats["detections"] == 1
    assert stats["unique_known"] == 1

    att = client.get(f"/api/attendance?date={today}").get_json()
    assert att["selected_date"] == today
    assert len(att["attendance_data"]) == 1
    assert att["attendance_data"][0]["employee_id"] == "NV-101"

    # Cleanup camera & logout
    assert client.delete(f"/api/cameras/{cam_id}").status_code == 200
    assert client.post("/logout").status_code == 200
    assert client.get("/api/me").status_code == 401


def test_unified_service_serves_static_frontend(test_client) -> None:
    """Verify run.py static frontend mounting serves HTML, JS modules, and CSS."""
    project_root = BACKEND_DIR.parent
    sys.path.insert(0, str(project_root))
    from run import _mount_static_frontend  # noqa: E402

    client, _db = test_client
    _mount_static_frontend(client.application)

    res_login = client.get("/login.html")
    assert res_login.status_code == 200
    assert b"Nexus Vision" in res_login.data

    res_js = client.get("/src/api.js")
    assert res_js.status_code == 200
    assert "javascript" in res_js.content_type

    res_css = client.get("/css/theme.css")
    assert res_css.status_code == 200

    res_traversal = client.get("/../backend/app.py")
    assert res_traversal.status_code in (403, 404)
