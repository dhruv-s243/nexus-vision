"""Per-camera worker threads, face tracking/logging, and MJPEG streaming."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from database_manager import DatabaseManager, local_today_str
from face_engine import FaceEngine, crop_face

logger = logging.getLogger(__name__)


def _open_capture(source: str | int) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture for a local webcam index or RTSP/HTTP URL."""
    idx: int | None = None
    if isinstance(source, int) and not isinstance(source, bool):
        idx = source
    elif isinstance(source, str) and source.strip().isdigit():
        idx = int(source.strip())

    if idx is not None:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(idx)

    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(source))
    return cap


def _build_placeholder_jpeg(title: str, subtitle: str = "") -> bytes:
    """Render a clean dark status frame as JPEG bytes when stream is offline/connecting."""
    img = np.zeros((480, 854, 3), dtype=np.uint8)
    img[:] = (20, 24, 36)
    cv2.rectangle(img, (24, 24), (830, 456), (55, 70, 100), 2)
    cv2.putText(
        img,
        title,
        (60, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (235, 242, 255),
        2,
        cv2.LINE_AA,
    )
    if subtitle:
        cv2.putText(
            img,
            subtitle,
            (60, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class CameraWorker(threading.Thread):
    """Background thread capturing frames, running face recognition, and publishing MJPEG."""

    def __init__(
        self,
        camera_doc: dict[str, Any],
        db: DatabaseManager,
        face_engine: FaceEngine,
        socketio: Any,
        upload_root: Path,
        cooldown_seconds: int = 60,
        reconnect_seconds: int = 5,
        process_interval: float = 0.25,
        on_exit_callback: Any = None,
    ) -> None:
        super().__init__(daemon=True, name=f"cam-{camera_doc['id']}")
        self.camera_id: str = camera_doc["id"]
        self.camera_name: str = camera_doc["name"]
        self.rtsp_url: str | int = camera_doc["rtsp_url"]
        self.camera_type: str = camera_doc.get("camera_type", "entry")

        self.db = db
        self.face_engine = face_engine
        self.socketio = socketio
        self.upload_root = upload_root
        self.cooldown_seconds = cooldown_seconds
        self.reconnect_seconds = reconnect_seconds
        self.process_interval = process_interval
        self.on_exit_callback = on_exit_callback

        self._stop_event = threading.Event()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes = _build_placeholder_jpeg(
            f"Connecting: {self.camera_name}", "Initializing video stream..."
        )
        self._latest_raw_jpeg: bytes | None = None
        self._last_boxes: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int]]] = []
        self._cooldowns: dict[str, float] = {}

    def stop(self) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()

    def is_stopping(self) -> bool:
        return self._stop_event.is_set()

    def get_latest_jpeg(self, timeout: float = 1.0) -> bytes:
        with self._frame_cond:
            self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        if not jpeg_bytes:
            return
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_cond.notify_all()

    def _emit_socket(self, event: str, payload: dict[str, Any]) -> None:
        if self.socketio is None:
            return
        try:
            self.socketio.emit(event, payload)
        except Exception as exc:
            logger.debug("Socket.IO emit '%s' failed: %s", event, exc)

    def _save_snapshot(self, frame: np.ndarray, subdir: str, prefix: str) -> str:
        target_dir = self.upload_root / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
        file_path = target_dir / filename
        cv2.imwrite(str(file_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return f"/static/uploads/{subdir}/{filename}"

    def _can_log(self, key: str) -> bool:
        now = time.monotonic()
        last = self._cooldowns.get(key)
        if last is not None and (now - last) < self.cooldown_seconds:
            return False
        self._cooldowns[key] = now
        return True

    def _process_frame(self, frame: np.ndarray) -> None:
        faces = self.face_engine.detect_and_embed(frame)
        new_boxes: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int]]] = []

        for face in faces:
            match, score = self.face_engine.match_embedding(face.embedding)
            if match is not None:
                person_id = match["person_id"]
                name = match["name"]
                label = f"{name} ({score:.2f})"
                color = (34, 211, 238)  # cyan-green BGR
                new_boxes.append((face.bbox, label, color))

                if self._can_log(f"rec:{person_id}"):
                    face_crop = crop_face(frame, face.bbox)
                    snap_path = self._save_snapshot(face_crop, "snapshots", f"rec_{person_id[:8]}")
                    log_doc = self.db.insert_detection_log(
                        person_id=person_id,
                        person_type="recognized",
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        camera_type=self.camera_type,
                        snapshot_path=snap_path,
                        confidence=score,
                    )
                    self._emit_socket(
                        "detection",
                        {
                            "id": log_doc["id"],
                            "person_id": person_id,
                            "person_type": "recognized",
                            "person_name": name,
                            "employee_id": match.get("employee_id", ""),
                            "camera_id": self.camera_id,
                            "camera_name": self.camera_name,
                            "camera_type": self.camera_type,
                            "detected_at": log_doc["detected_at"],
                            "snapshot_path": snap_path,
                            "confidence": round(score, 4),
                        },
                    )
                    self._emit_socket("stats_update", self.db.get_dashboard_stats(local_today_str()))
            else:
                unrec_match, unrec_score = self.face_engine.match_unrecognized(face.embedding)
                if unrec_match is not None:
                    unrec_id = unrec_match["id"]
                    label = f"Unknown #{unrec_id[-4:]}"
                    color = (59, 130, 246)  # orange/amber-ish BGR -> (40, 140, 255)
                    color = (40, 145, 255)
                    new_boxes.append((face.bbox, label, color))

                    if self._can_log(f"unrec:{unrec_id}"):
                        self.db.touch_unrecognized_person(unrec_id)
                        face_crop = crop_face(frame, face.bbox)
                        snap_path = self._save_snapshot(
                            face_crop, "snapshots", f"unrec_{unrec_id[:8]}"
                        )
                        log_doc = self.db.insert_detection_log(
                            person_id=unrec_id,
                            person_type="unrecognized",
                            camera_id=self.camera_id,
                            camera_name=self.camera_name,
                            camera_type=self.camera_type,
                            snapshot_path=snap_path,
                            confidence=unrec_score,
                        )
                        self._emit_socket(
                            "detection",
                            {
                                "id": log_doc["id"],
                                "person_id": unrec_id,
                                "person_type": "unrecognized",
                                "person_name": "Unrecognized Visitor",
                                "camera_id": self.camera_id,
                                "camera_name": self.camera_name,
                                "camera_type": self.camera_type,
                                "detected_at": log_doc["detected_at"],
                                "snapshot_path": snap_path,
                                "confidence": round(unrec_score, 4),
                            },
                        )
                        self._emit_socket(
                            "stats_update", self.db.get_dashboard_stats(local_today_str())
                        )
                else:
                    face_crop = crop_face(frame, face.bbox)
                    unrec_img_path = self._save_snapshot(face_crop, "unrecognized", "visitor")
                    created_unrec = self.db.create_unrecognized_person(
                        image_path=unrec_img_path,
                        embedding=face.embedding.tolist(),
                    )
                    unrec_id = created_unrec["id"]
                    self.face_engine.add_unrecognized_to_cache(
                        unrec_id=unrec_id,
                        image_path=unrec_img_path,
                        embedding=face.embedding,
                    )
                    self._cooldowns[f"unrec:{unrec_id}"] = time.monotonic()

                    label = f"Unknown #{unrec_id[-4:]}"
                    color = (40, 145, 255)
                    new_boxes.append((face.bbox, label, color))

                    log_doc = self.db.insert_detection_log(
                        person_id=unrec_id,
                        person_type="unrecognized",
                        camera_id=self.camera_id,
                        camera_name=self.camera_name,
                        camera_type=self.camera_type,
                        snapshot_path=unrec_img_path,
                        confidence=face.det_score,
                    )
                    self._emit_socket(
                        "detection",
                        {
                            "id": log_doc["id"],
                            "person_id": unrec_id,
                            "person_type": "unrecognized",
                            "person_name": "New Unrecognized Visitor",
                            "camera_id": self.camera_id,
                            "camera_name": self.camera_name,
                            "camera_type": self.camera_type,
                            "detected_at": log_doc["detected_at"],
                            "snapshot_path": unrec_img_path,
                            "confidence": round(face.det_score, 4),
                        },
                    )
                    self._emit_socket("stats_update", self.db.get_dashboard_stats(local_today_str()))

        self._last_boxes = new_boxes

    @staticmethod
    def _annotate_frame(
        frame: np.ndarray,
        boxes: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int]]],
        camera_name: str,
        camera_type: str,
    ) -> np.ndarray:
        annotated = frame.copy()
        for (x1, y1, x2, y2), label, color in boxes:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            top_y = max(0, y1 - th - 10)
            cv2.rectangle(annotated, (x1, top_y), (x1 + tw + 12, y1), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 6, max(14, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )

        hud = f"{camera_name} [{camera_type.upper()}]"
        cv2.rectangle(annotated, (8, 8), (16 + len(hud) * 9, 34), (15, 23, 42), -1)
        cv2.putText(
            annotated,
            hud,
            (14, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )
        return annotated

    def run(self) -> None:
        logger.info("Starting camera worker %s (%s)", self.camera_name, self.camera_id)
        self.db.set_camera_running(self.camera_id, True)
        self._emit_socket(
            "camera_status", {"camera_id": self.camera_id, "is_running": True}
        )

        last_process_ts = 0.0
        cap: cv2.VideoCapture | None = None

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    self._publish_jpeg(
                        _build_placeholder_jpeg(
                            f"Connecting: {self.camera_name}",
                            f"Source: {self.rtsp_url}",
                        )
                    )
                    cap = _open_capture(self.rtsp_url)
                    if not cap.isOpened():
                        logger.warning(
                            "Camera %s failed to open (%s); retrying in %ss",
                            self.camera_name,
                            self.rtsp_url,
                            self.reconnect_seconds,
                        )
                        cap.release()
                        cap = None
                        self._publish_jpeg(
                            _build_placeholder_jpeg(
                                f"Reconnecting: {self.camera_name}",
                                f"Retrying in {self.reconnect_seconds}s...",
                            )
                        )
                        self._stop_event.wait(self.reconnect_seconds)
                        continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.warning("Lost frame on camera %s; reconnecting", self.camera_name)
                    cap.release()
                    cap = None
                    self._last_boxes = []
                    self._stop_event.wait(1.0)
                    continue

                now = time.monotonic()
                if (now - last_process_ts) >= self.process_interval:
                    last_process_ts = now
                    try:
                        self._process_frame(frame)
                    except Exception as exc:
                        logger.exception("Frame processing error on %s: %s", self.camera_name, exc)

                ok_raw, raw_buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
                )
                if ok_raw:
                    self._latest_raw_jpeg = raw_buf.tobytes()

                annotated = self._annotate_frame(
                    frame, self._last_boxes, self.camera_name, self.camera_type
                )
                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                )
                if ok_enc:
                    self._publish_jpeg(buf.tobytes())

                # Yield slightly to keep CPU balanced on high-FPS webcams
                time.sleep(0.02)
        finally:
            if cap is not None:
                cap.release()
            self.db.set_camera_running(self.camera_id, False)
            self._emit_socket(
                "camera_status", {"camera_id": self.camera_id, "is_running": False}
            )
            self._publish_jpeg(
                _build_placeholder_jpeg(f"Offline: {self.camera_name}", "Stream stopped")
            )
            if self.on_exit_callback:
                self.on_exit_callback(self.camera_id)
            logger.info("Stopped camera worker %s (%s)", self.camera_name, self.camera_id)


class CameraManager:
    """Coordinates active CameraWorker threads and MJPEG stream generators."""

    def __init__(
        self,
        db: DatabaseManager,
        face_engine: FaceEngine,
        socketio: Any,
        upload_root: Path,
    ) -> None:
        self.db = db
        self.face_engine = face_engine
        self.socketio = socketio
        self.upload_root = upload_root

        self.cooldown_seconds = int(os.getenv("DETECTION_COOLDOWN_SECONDS", "60"))
        self.reconnect_seconds = int(os.getenv("CAMERA_RECONNECT_SECONDS", "5"))
        self.process_interval = float(os.getenv("FRAME_PROCESS_INTERVAL", "0.25"))

        self._lock = threading.RLock()
        self._workers: dict[str, CameraWorker] = {}

    def _on_worker_exit(self, camera_id: str) -> None:
        with self._lock:
            worker = self._workers.get(camera_id)
            if worker and not worker.is_alive():
                self._workers.pop(camera_id, None)

    def start_camera(self, camera_id: str) -> dict[str, Any]:
        cam = self.db.get_camera(camera_id)
        if not cam:
            raise LookupError("Camera not found")

        with self._lock:
            existing = self._workers.get(camera_id)
            if existing and existing.is_alive() and not existing.is_stopping():
                return {"success": True, "message": "Camera is already running", "is_running": True}

            # Refresh embeddings before starting stream
            self.face_engine.refresh_cache(self.db)

            worker = CameraWorker(
                camera_doc=cam,
                db=self.db,
                face_engine=self.face_engine,
                socketio=self.socketio,
                upload_root=self.upload_root,
                cooldown_seconds=self.cooldown_seconds,
                reconnect_seconds=self.reconnect_seconds,
                process_interval=self.process_interval,
                on_exit_callback=self._on_worker_exit,
            )
            self._workers[camera_id] = worker
            worker.start()

        return {"success": True, "message": "Camera stream started", "is_running": True}

    def stop_camera(self, camera_id: str) -> dict[str, Any]:
        cam = self.db.get_camera(camera_id)
        if not cam:
            raise LookupError("Camera not found")

        with self._lock:
            worker = self._workers.pop(camera_id, None)

        if worker is not None:
            worker.stop()
            worker.join(timeout=5.0)
        self.db.set_camera_running(camera_id, False)
        return {"success": True, "message": "Camera stream stopped", "is_running": False}

    def test_source(self, source: str | int) -> dict[str, Any]:
        """Test connectivity for a raw webcam index or RTSP/HTTP URL."""
        if isinstance(source, str):
            trimmed = source.strip()
            if not trimmed:
                return {"success": False, "message": "Camera source cannot be empty", "online": False}
            parsed: str | int = int(trimmed) if trimmed.isdigit() else trimmed
        elif isinstance(source, int) and not isinstance(source, bool):
            parsed = source
        else:
            return {"success": False, "message": "Invalid camera source", "online": False}

        # Avoid opening an already-streaming local webcam a second time
        with self._lock:
            for worker in self._workers.values():
                if worker.is_alive() and worker.rtsp_url == parsed:
                    return {
                        "success": True,
                        "message": f"Source '{parsed}' is currently active and streaming",
                        "online": True,
                    }

        cap = _open_capture(parsed)
        try:
            if not cap.isOpened():
                return {
                    "success": False,
                    "message": f"Unable to open camera source: {parsed}",
                    "online": False,
                }
            ok, frame = cap.read()
            if not ok or frame is None:
                return {
                    "success": False,
                    "message": "Connected to source, but failed to decode a video frame",
                    "online": False,
                }
            h, w = frame.shape[:2]
            return {
                "success": True,
                "message": f"Camera reachable ({w}x{h})",
                "online": True,
                "width": w,
                "height": h,
            }
        finally:
            cap.release()

    def discover_local_cameras(self, max_index: int = 4) -> list[dict[str, Any]]:
        """Probe local system camera indices (0..max_index) without interrupting active streams."""
        active_indices: set[int] = set()
        with self._lock:
            for worker in self._workers.values():
                if worker.is_alive() and isinstance(worker.rtsp_url, int):
                    active_indices.add(worker.rtsp_url)

        found: list[dict[str, Any]] = []
        for idx in range(max_index + 1):
            if idx in active_indices:
                found.append(
                    {
                        "index": idx,
                        "label": f"System Camera #{idx} (Active Stream)",
                        "in_use": True,
                    }
                )
                continue
            cap = _open_capture(idx)
            try:
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        h, w = frame.shape[:2]
                        found.append(
                            {
                                "index": idx,
                                "label": f"System Camera #{idx} ({w}x{h})",
                                "width": w,
                                "height": h,
                                "in_use": False,
                            }
                        )
            finally:
                cap.release()
        return found

    def test_camera(self, camera_id: str) -> dict[str, Any]:
        cam = self.db.get_camera(camera_id)
        if not cam:
            raise LookupError("Camera not found")

        with self._lock:
            worker = self._workers.get(camera_id)
            if worker and worker.is_alive():
                return {
                    "success": True,
                    "message": "Camera is currently active and streaming",
                    "online": True,
                }

        return self.test_source(cam["rtsp_url"])

    def is_running(self, camera_id: str) -> bool:
        with self._lock:
            worker = self._workers.get(camera_id)
            return bool(worker and worker.is_alive() and not worker.is_stopping())

    def capture_snapshot(self, camera_id: str) -> bytes:
        """Grab a clean JPEG frame from a running worker or directly from the camera source."""
        cam = self.db.get_camera(camera_id)
        if not cam:
            raise LookupError("Camera not found")

        with self._lock:
            worker = self._workers.get(camera_id)
            if worker and worker.is_alive() and worker._latest_raw_jpeg:
                return worker._latest_raw_jpeg

        cap = _open_capture(cam["rtsp_url"])
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open camera source: {cam['rtsp_url']}")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read a frame from camera")
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok_enc:
                raise RuntimeError("Failed to encode snapshot")
            return buf.tobytes()
        finally:
            cap.release()

    def stop_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.stop()
        for worker in workers:
            worker.join(timeout=3.0)
        try:
            self.db.reset_all_cameras_stopped()
        except Exception as exc:
            logger.debug("Skipping camera flag reset during shutdown: %s", exc)

    def mjpeg_stream(self, camera_id: str) -> Iterator[bytes]:
        """Yield MJPEG multipart frames for Flask Response."""
        offline_jpeg = _build_placeholder_jpeg("Camera Offline", "Click Start to begin monitoring")
        while True:
            with self._lock:
                worker = self._workers.get(camera_id)
            if worker and worker.is_alive():
                frame_bytes = worker.get_latest_jpeg(timeout=1.0)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )
            else:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + offline_jpeg + b"\r\n"
                )
                time.sleep(0.8)

    def mjpeg_preview_stream(self, camera_id: str) -> Iterator[bytes]:
        """Yield clean live MJPEG frames for enrollment preview (without detection logging)."""
        cam = self.db.get_camera(camera_id)
        if not cam:
            return

        with self._lock:
            worker = self._workers.get(camera_id)

        if worker and worker.is_alive():
            while worker.is_alive():
                raw = worker._latest_raw_jpeg or worker.get_latest_jpeg(timeout=1.0)
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + raw + b"\r\n"
                )
                time.sleep(0.05)
            return

        cap = _open_capture(cam["rtsp_url"])
        try:
            if not cap.isOpened():
                err_jpg = _build_placeholder_jpeg(
                    f"Unavailable: {cam['name']}",
                    f"Could not open {cam['rtsp_url']}",
                )
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + err_jpg + b"\r\n"
                )
                return

            while True:
                # Yield to worker if user starts monitoring while previewing
                with self._lock:
                    active_worker = self._workers.get(camera_id)
                if active_worker and active_worker.is_alive():
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.1)
                    continue
                ok_enc, buf = cv2.imencode(
                    ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )
                if ok_enc:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                    )
                time.sleep(0.04)
        finally:
            cap.release()
