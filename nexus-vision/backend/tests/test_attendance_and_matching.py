"""Unit tests for attendance calculation and face embedding matching."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from database_manager import compute_attendance_summary, sanitize_str  # noqa: E402
from face_engine import FaceEngine, cosine_similarity, l2_normalize  # noqa: E402


class TestAttendanceCalculation:
    def test_paired_entry_exit_intervals(self) -> None:
        tz = ZoneInfo("Asia/Kolkata")  # UTC+05:30
        logs = [
            {
                "detected_at": datetime(2026, 12, 4, 3, 30, 0, tzinfo=timezone.utc),  # 09:00 IST
                "camera_type": "entry",
                "camera_name": "Gate A",
            },
            {
                "detected_at": datetime(2026, 12, 4, 7, 30, 0, tzinfo=timezone.utc),  # 13:00 IST
                "camera_type": "exit",
                "camera_name": "Gate B",
            },
            {
                "detected_at": datetime(2026, 12, 4, 8, 30, 0, tzinfo=timezone.utc),  # 14:00 IST
                "camera_type": "entry",
                "camera_name": "Gate A",
            },
            {
                "detected_at": datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc),  # 17:30 IST
                "camera_type": "exit",
                "camera_name": "Gate B",
            },
        ]
        summary = compute_attendance_summary(logs, tz=tz)
        assert summary["first_entry"] == "09:00:00"
        assert summary["last_exit"] == "17:30:00"
        assert summary["total_hours"] == 7.5
        assert len(summary["logs"]) == 4

    def test_missing_trailing_exit_handled_gracefully(self) -> None:
        tz = ZoneInfo("UTC")
        logs = [
            {
                "detected_at": datetime(2026, 12, 4, 9, 0, 0, tzinfo=timezone.utc),
                "camera_type": "entry",
                "camera_name": "Main",
            },
            {
                "detected_at": datetime(2026, 12, 4, 11, 30, 0, tzinfo=timezone.utc),
                "camera_type": "exit",
                "camera_name": "Main",
            },
            {
                "detected_at": datetime(2026, 12, 4, 13, 0, 0, tzinfo=timezone.utc),
                "camera_type": "entry",
                "camera_name": "Main",
            },
        ]
        summary = compute_attendance_summary(logs, tz=tz)
        assert summary["first_entry"] == "09:00:00"
        assert summary["last_exit"] == "11:30:00"
        assert summary["total_hours"] == 2.5

    def test_stray_exit_and_unsorted_logs(self) -> None:
        tz = ZoneInfo("UTC")
        logs = [
            {
                "detected_at": datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc),
                "camera_type": "exit",
                "camera_name": "Gate",
            },
            {
                "detected_at": datetime(2026, 12, 4, 8, 0, 0, tzinfo=timezone.utc),
                "camera_type": "exit",  # stray exit before first entry
                "camera_name": "Gate",
            },
            {
                "detected_at": datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc),
                "camera_type": "entry",
                "camera_name": "Gate",
            },
        ]
        summary = compute_attendance_summary(logs, tz=tz)
        assert summary["first_entry"] == "10:00:00"
        assert summary["last_exit"] == "12:00:00"
        assert summary["total_hours"] == 2.0

    def test_sanitize_str_rejects_nosql_dict(self) -> None:
        with pytest.raises(ValueError):
            sanitize_str({"$ne": ""}, field_name="username")


class TestFaceMatching:
    def test_cosine_similarity_and_normalization(self) -> None:
        v1 = np.array([3.0, 4.0, 0.0], dtype=np.float32)
        normed = l2_normalize(v1)
        assert pytest.approx(float(np.linalg.norm(normed)), abs=1e-5) == 1.0
        assert pytest.approx(cosine_similarity(v1, v1), abs=1e-5) == 1.0
        assert pytest.approx(cosine_similarity([1, 0, 0], [0, 1, 0]), abs=1e-5) == 0.0

    def test_match_embedding_threshold_and_multi_angle(self) -> None:
        engine = FaceEngine(backend="opencv_fallback", recognition_threshold=0.75)
        v_alice_front = np.zeros(512, dtype=np.float32)
        v_alice_front[0] = 1.0
        v_alice_side = np.zeros(512, dtype=np.float32)
        v_alice_side[0] = 0.8
        v_alice_side[1] = 0.6

        v_bob = np.zeros(512, dtype=np.float32)
        v_bob[10] = 1.0

        engine.load_known_embeddings_direct(
            [
                {
                    "person_id": "p1",
                    "name": "Alice",
                    "designation": "Engineer",
                    "employee_id": "E001",
                    "vector": v_alice_front.tolist(),
                },
                {
                    "person_id": "p1",
                    "name": "Alice",
                    "designation": "Engineer",
                    "employee_id": "E001",
                    "vector": v_alice_side.tolist(),
                },
                {
                    "person_id": "p2",
                    "name": "Bob",
                    "designation": "Lead",
                    "employee_id": "E002",
                    "vector": v_bob.tolist(),
                },
            ]
        )

        # Query close to Alice's side angle
        query = np.zeros(512, dtype=np.float32)
        query[0] = 0.78
        query[1] = 0.62
        match, score = engine.match_embedding(query)
        assert match is not None
        assert match["person_id"] == "p1"
        assert match["name"] == "Alice"
        assert score > 0.99

        # Orthogonal unknown query should not match
        unknown = np.zeros(512, dtype=np.float32)
        unknown[200] = 1.0
        no_match, low_score = engine.match_embedding(unknown)
        assert no_match is None
        assert low_score < 0.75

    def test_unrecognized_dedup_cache(self) -> None:
        engine = FaceEngine(backend="opencv_fallback", unrecognized_threshold=0.80)
        vec = np.zeros(128, dtype=np.float32)
        vec[5] = 1.0
        engine.add_unrecognized_to_cache("u1", "/static/uploads/unrecognized/u1.jpg", vec)

        match, score = engine.match_unrecognized(vec)
        assert match is not None
        assert match["id"] == "u1"
        assert score > 0.99
