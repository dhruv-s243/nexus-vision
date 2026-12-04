"""Nexus Vision - Flask application, REST API endpoints, and Socket.IO events."""

from __future__ import annotations

import atexit
import base64
import csv
import functools
import io
import logging
import os
import secrets
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_from_directory,
    session,
)
from flask_cors import CORS
from flask_socketio import SocketIO
from openpyxl import Workbook
from werkzeug.utils import secure_filename

from camera_manager import CameraManager
from database_manager import (
    DatabaseManager,
    get_app_timezone,
    local_today_str,
    parse_local_date,
)
from face_engine import FaceEngine, crop_face

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nexus_vision.app")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _resolve_upload_dir() -> Path:
    raw = os.getenv("UPLOAD_DIR", "backend/static/uploads")
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    for sub in ("enrolled", "unrecognized", "snapshots"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _error_response(message: str, status: int = 400) -> tuple[Response, int]:
    return jsonify({"success": False, "message": message}), status


def _extract_images_from_request(max_bytes: int) -> list[tuple[str, bytes]]:
    """Extract uploaded image bytes from multipart files or JSON base64 data URLs."""
    extracted: list[tuple[str, bytes]] = []

    # 1. Multipart file uploads (field name 'images' or 'image' or 'file')
    if request.files:
        files = (
            request.files.getlist("images")
            or request.files.getlist("image")
            or request.files.getlist("file")
        )
        for f in files:
            if not f or not f.filename:
                continue
            safe_name = secure_filename(f.filename)
            ext = Path(safe_name).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Unsupported image extension '{ext}'. Allowed: jpg, jpeg, png, webp"
                )
            data = f.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError("Uploaded image exceeds maximum allowed size")
            if data:
                extracted.append((safe_name, data))

    # 2. JSON or form base64 images
    if not extracted:
        payload = request.get_json(silent=True) or {}
        raw_images = payload.get("images")
        if isinstance(raw_images, str):
            raw_images = [raw_images]
        if isinstance(raw_images, list):
            for idx, item in enumerate(raw_images):
                if not isinstance(item, str) or not item.strip():
                    continue
                b64_part = item.strip()
                if b64_part.startswith("data:image/"):
                    header, _, b64_part = b64_part.partition(",")
                    if "png" in header:
                        ext = ".png"
                    elif "webp" in header:
                        ext = ".webp"
                    else:
                        ext = ".jpg"
                else:
                    ext = ".jpg"
                try:
                    raw = base64.b64decode(b64_part, validate=True)
                except Exception as exc:
                    raise ValueError(f"Invalid base64 image payload at index {idx}") from exc
                if len(raw) > max_bytes:
                    raise ValueError("Uploaded image exceeds maximum allowed size")
                extracted.append((f"capture_{idx}{ext}", raw))

    return extracted


def create_app(
    db_manager: DatabaseManager | None = None,
    face_engine: FaceEngine | None = None,
    start_camera_reset: bool = True,
) -> tuple[Flask, SocketIO]:
    """Create and configure Flask app and SocketIO instance."""
    app = Flask(__name__, static_folder=None)

    secret_key = os.getenv("SECRET_KEY", "").strip()
    if not secret_key:
        secret_key = secrets.token_hex(32)
        logger.warning(
            "SECRET_KEY is not set in environment; using an ephemeral key for this session."
        )

    max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "10"))
    max_image_bytes = max_upload_mb * 1024 * 1024

    app.config["SECRET_KEY"] = secret_key
    app.config["MAX_CONTENT_LENGTH"] = max_upload_mb * 1024 * 1024 * 5
    app.config["SESSION_COOKIE_HTTPONLY"] = _env_bool("SESSION_COOKIE_HTTPONLY", True)
    app.config["SESSION_COOKIE_SECURE"] = _env_bool("SESSION_COOKIE_SECURE", False)
    app.config["SESSION_COOKIE_SAMESITE"] = os.getenv("SESSION_COOKIE_SAMESITE", "Lax")

    cors_origins_raw = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    cors_origins = [o.strip() for o in cors_origins_raw.split(",") if o.strip()]
    CORS(app, supports_credentials=True, origins=cors_origins)

    socketio = SocketIO(
        app,
        cors_allowed_origins=cors_origins,
        async_mode="threading",
        manage_session=True,
    )

    upload_dir = _resolve_upload_dir()
    db = db_manager or DatabaseManager()
    engine = face_engine or FaceEngine()

    if start_camera_reset:
        try:
            db.ensure_indexes()
            db.reset_all_cameras_stopped()
            engine.refresh_cache(db)
        except Exception as exc:
            logger.warning("Database initialization warning on startup: %s", exc)

    cam_manager = CameraManager(
        db=db,
        face_engine=engine,
        socketio=socketio,
        upload_root=upload_dir,
    )

    app.extensions["db"] = db
    app.extensions["face_engine"] = engine
    app.extensions["camera_manager"] = cam_manager
    app.extensions["upload_dir"] = upload_dir

    atexit.register(cam_manager.stop_all)

    def login_required(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not session.get("username"):
                return _error_response("Authentication required", 401)
            return fn(*args, **kwargs)

        return wrapper

    # ------------------------------------------------------------------
    # Static Upload Serving
    # ------------------------------------------------------------------
    @app.route("/static/uploads/<path:filename>", methods=["GET"])
    @login_required
    def serve_upload(filename: str) -> Response:
        return send_from_directory(str(upload_dir), filename)

    # ------------------------------------------------------------------
    # Authentication Endpoints
    # ------------------------------------------------------------------
    @app.route("/login", methods=["POST"])
    def login() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True)
        if isinstance(data, dict):
            username = data.get("username", "")
            password = data.get("password", "")
        else:
            username = request.form.get("username", "")
            password = request.form.get("password", "")

        user = db.verify_user(username, password)
        if not user:
            return _error_response("Invalid username or password", 401)

        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session.permanent = True
        logger.info("User '%s' logged in", user["username"])
        return jsonify({"success": True, "message": "Login successful", "username": user["username"]})

    @app.route("/logout", methods=["POST"])
    def logout() -> Response:
        username = session.get("username")
        session.clear()
        if username:
            logger.info("User '%s' logged out", username)
        return jsonify({"success": True})

    @app.route("/api/signup", methods=["POST"])
    def signup() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            data = request.form
        username = data.get("username", "")
        password = data.get("password", "")
        confirm = data.get("confirm_password", password)

        if password != confirm:
            return _error_response("Passwords do not match", 400)
        try:
            user = db.create_user(username, password)
        except ValueError as exc:
            status = 409 if "already exists" in str(exc).lower() else 400
            return _error_response(str(exc), status)

        logger.info("New user registered: '%s'", user["username"])
        return jsonify({"success": True, "message": "Account created successfully"}), 201

    @app.route("/api/me", methods=["GET"])
    def me() -> tuple[Response, int] | Response:
        username = session.get("username")
        if not username:
            return _error_response("Not authenticated", 401)
        return jsonify({"username": username})

    # ------------------------------------------------------------------
    # Dashboard & Cameras
    # ------------------------------------------------------------------
    @app.route("/api/dashboard_stats", methods=["GET"])
    @login_required
    def dashboard_stats() -> Response:
        stats = db.get_dashboard_stats(local_today_str())
        recent = db.get_recent_detections(limit=15)
        return jsonify({**stats, "recent_detections": recent})

    @app.route("/api/cameras", methods=["GET"])
    @login_required
    def list_cameras() -> Response:
        cameras = db.list_cameras()
        for cam in cameras:
            cam["is_running"] = cam_manager.is_running(cam["id"])
        return jsonify(cameras)

    @app.route("/api/cameras", methods=["POST"])
    @login_required
    def add_camera() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True) or {}
        name = data.get("name", "")
        rtsp_url = data.get("rtsp_url", "")
        camera_type = data.get("camera_type", "entry")
        try:
            cam = db.add_camera(name=name, rtsp_url=rtsp_url, camera_type=camera_type)
        except ValueError as exc:
            return _error_response(str(exc), 400)
        return jsonify({"success": True, "camera": cam}), 201

    @app.route("/api/cameras/discover", methods=["GET"])
    @login_required
    def discover_cameras() -> Response:
        return jsonify({"cameras": cam_manager.discover_local_cameras()})

    @app.route("/api/cameras/test_source", methods=["POST"])
    @login_required
    def test_camera_source() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True) or {}
        source = data.get("rtsp_url", "")
        res = cam_manager.test_source(source)
        status = 200 if res.get("success") else 422
        return jsonify(res), status

    @app.route("/api/cameras/<camera_id>", methods=["DELETE"])
    @login_required
    def delete_camera(camera_id: str) -> tuple[Response, int] | Response:
        try:
            cam_manager.stop_camera(camera_id)
        except LookupError:
            return _error_response("Camera not found", 404)
        deleted = db.delete_camera(camera_id)
        if not deleted:
            return _error_response("Camera not found", 404)
        return jsonify({"success": True, "message": "Camera deleted"})

    @app.route("/api/cameras/<camera_id>/start", methods=["POST"])
    @login_required
    def start_camera(camera_id: str) -> tuple[Response, int] | Response:
        try:
            res = cam_manager.start_camera(camera_id)
            return jsonify(res)
        except LookupError:
            return _error_response("Camera not found", 404)

    @app.route("/api/cameras/<camera_id>/stop", methods=["POST"])
    @login_required
    def stop_camera(camera_id: str) -> tuple[Response, int] | Response:
        try:
            res = cam_manager.stop_camera(camera_id)
            return jsonify(res)
        except LookupError:
            return _error_response("Camera not found", 404)

    @app.route("/api/cameras/<camera_id>/test", methods=["POST"])
    @login_required
    def test_camera(camera_id: str) -> tuple[Response, int] | Response:
        try:
            res = cam_manager.test_camera(camera_id)
            status = 200 if res.get("success") else 422
            return jsonify(res), status
        except LookupError:
            return _error_response("Camera not found", 404)

    @app.route("/api/cameras/<camera_id>/snapshot", methods=["GET"])
    @login_required
    def camera_snapshot(camera_id: str) -> tuple[Response, int] | Response:
        try:
            raw_jpeg = cam_manager.capture_snapshot(camera_id)
        except LookupError:
            return _error_response("Camera not found", 404)
        except RuntimeError as exc:
            return _error_response(str(exc), 422)
        b64 = base64.b64encode(raw_jpeg).decode("ascii")
        return jsonify({"success": True, "image": f"data:image/jpeg;base64,{b64}"})

    @app.route("/video_feed/<camera_id>", methods=["GET"])
    @login_required
    def video_feed(camera_id: str) -> tuple[Response, int] | Response:
        cam = db.get_camera(camera_id)
        if not cam:
            return _error_response("Camera not found", 404)
        return Response(
            cam_manager.mjpeg_stream(camera_id),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/video_preview/<camera_id>", methods=["GET"])
    @login_required
    def video_preview(camera_id: str) -> tuple[Response, int] | Response:
        cam = db.get_camera(camera_id)
        if not cam:
            return _error_response("Camera not found", 404)
        return Response(
            cam_manager.mjpeg_preview_stream(camera_id),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    # ------------------------------------------------------------------
    # Training & Persons
    # ------------------------------------------------------------------
    @app.route("/api/training", methods=["GET"])
    @login_required
    def training_summary() -> Response:
        return jsonify({"unrecognized_count": db.count_unrecognized_persons()})

    @app.route("/api/recognized_persons", methods=["GET"])
    @login_required
    def get_recognized_persons() -> Response:
        persons = db.list_recognized_persons()
        cameras = db.list_cameras()
        return jsonify({"persons": persons, "cameras": cameras})

    def _save_enrolled_crop(frame: Any, bbox: tuple[int, int, int, int], prefix: str) -> str:
        enrolled_dir = upload_dir / "enrolled"
        enrolled_dir.mkdir(parents=True, exist_ok=True)
        crop = crop_face(frame, bbox, pad_ratio=0.25)
        filename = f"{prefix}_{uuid.uuid4().hex[:10]}.jpg"
        out_path = enrolled_dir / filename
        cv2.imwrite(str(out_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return f"/static/uploads/enrolled/{filename}"

    @app.route("/api/recognized_persons", methods=["POST"])
    @login_required
    def enroll_recognized_person() -> tuple[Response, int] | Response:
        payload = request.get_json(silent=True) or {}
        name = request.form.get("name") if request.form else payload.get("name", "")
        designation = (
            request.form.get("designation") if request.form else payload.get("designation", "")
        )
        employee_id = (
            request.form.get("employee_id") if request.form else payload.get("employee_id", "")
        )

        try:
            images = _extract_images_from_request(max_image_bytes)
        except ValueError as exc:
            return _error_response(str(exc), 400)

        if not images:
            return _error_response("At least one face image is required for enrollment", 400)

        embeddings: list[dict[str, Any]] = []
        primary_path = ""
        for idx, (_fname, raw_bytes) in enumerate(images):
            try:
                frame, face = engine.extract_primary_face(raw_bytes)
            except ValueError as exc:
                return _error_response(f"Image {idx + 1}: {exc}", 400)
            rel_path = _save_enrolled_crop(frame, face.bbox, "person")
            if not primary_path:
                primary_path = rel_path
            embeddings.append({"vector": face.embedding.tolist(), "image_path": rel_path})

        try:
            person = db.create_recognized_person(
                name=name or "",
                designation=designation or "",
                employee_id=employee_id or "",
                embeddings=embeddings,
                primary_image_path=primary_path,
            )
        except ValueError as exc:
            status = 409 if "already enrolled" in str(exc).lower() else 400
            return _error_response(str(exc), status)

        engine.refresh_cache(db)
        return jsonify({"success": True, "person": person}), 201

    @app.route("/api/recognized_persons/<person_id>/angles", methods=["POST"])
    @login_required
    def add_recognized_person_angle(person_id: str) -> tuple[Response, int] | Response:
        existing = db.get_recognized_person(person_id)
        if not existing:
            return _error_response("Person not found", 404)

        try:
            images = _extract_images_from_request(max_image_bytes)
        except ValueError as exc:
            return _error_response(str(exc), 400)

        if not images:
            return _error_response("At least one image is required", 400)

        new_embeddings: list[dict[str, Any]] = []
        for idx, (_fname, raw_bytes) in enumerate(images):
            try:
                frame, face = engine.extract_primary_face(raw_bytes)
            except ValueError as exc:
                return _error_response(f"Image {idx + 1}: {exc}", 400)
            rel_path = _save_enrolled_crop(frame, face.bbox, f"person_{person_id[:6]}")
            new_embeddings.append({"vector": face.embedding.tolist(), "image_path": rel_path})

        updated = db.add_person_angles(person_id, new_embeddings)
        if not updated:
            return _error_response("Person not found", 404)

        engine.refresh_cache(db)
        return jsonify({"success": True, "person": updated})

    @app.route("/api/recognized_persons/<person_id>", methods=["PUT"])
    @login_required
    def update_recognized_person(person_id: str) -> tuple[Response, int] | Response:
        data = request.get_json(silent=True) or {}
        try:
            updated = db.update_recognized_person(
                person_id=person_id,
                name=data.get("name", ""),
                designation=data.get("designation", ""),
                employee_id=data.get("employee_id", ""),
            )
        except ValueError as exc:
            status = 409 if "already assigned" in str(exc).lower() else 400
            return _error_response(str(exc), status)

        if not updated:
            return _error_response("Person not found", 404)
        engine.refresh_cache(db)
        return jsonify({"success": True, "person": updated})

    @app.route("/api/recognized_persons/<person_id>", methods=["DELETE"])
    @login_required
    def delete_recognized_person(person_id: str) -> tuple[Response, int] | Response:
        deleted = db.delete_recognized_person(person_id)
        if not deleted:
            return _error_response("Person not found", 404)
        engine.refresh_cache(db)
        return jsonify({"success": True, "message": "Person deleted"})

    @app.route("/api/unrecognized_persons", methods=["GET"])
    @login_required
    def get_unrecognized_persons() -> Response:
        return jsonify({"persons": db.list_unrecognized_persons()})

    @app.route("/api/unrecognized_persons/identify", methods=["POST"])
    @login_required
    def identify_unrecognized_person() -> tuple[Response, int] | Response:
        data = request.get_json(silent=True) or {}
        unrec_id = data.get("id", "")
        name = data.get("name", "")
        employee_id = data.get("employee_id", "")
        designation = data.get("designation", "")
        try:
            promoted = db.promote_unrecognized_person(
                unrecognized_id=unrec_id,
                name=name,
                employee_id=employee_id,
                designation=designation,
            )
        except LookupError as exc:
            return _error_response(str(exc), 404)
        except ValueError as exc:
            status = 409 if "already enrolled" in str(exc).lower() else 400
            return _error_response(str(exc), status)

        engine.refresh_cache(db)
        socketio.emit("stats_update", db.get_dashboard_stats(local_today_str()))
        return jsonify({"success": True, "person": promoted})

    @app.route("/api/unrecognized_persons/<unrec_id>", methods=["DELETE"])
    @login_required
    def delete_unrecognized_person(unrec_id: str) -> tuple[Response, int] | Response:
        deleted = db.delete_unrecognized_person(unrec_id)
        if not deleted:
            return _error_response("Unrecognized person not found", 404)
        engine.refresh_cache(db)
        return jsonify({"success": True, "message": "Record deleted"})

    # ------------------------------------------------------------------
    # Attendance, Reports, Analytics & User Logs
    # ------------------------------------------------------------------
    @app.route("/api/attendance", methods=["GET"])
    @login_required
    def attendance() -> tuple[Response, int] | Response:
        date_str = request.args.get("date")
        if date_str:
            try:
                parse_local_date(date_str)
            except ValueError:
                return _error_response("Invalid date format; expected YYYY-MM-DD", 400)
        return jsonify(db.get_attendance(date_str))

    @app.route("/api/reports", methods=["GET"])
    @login_required
    def reports_meta() -> Response:
        return jsonify(
            {
                "designations": db.list_designations(),
                "selected_date": local_today_str(get_app_timezone()),
            }
        )

    @app.route("/api/reports/summary", methods=["GET"])
    @login_required
    def reports_summary() -> tuple[Response, int] | Response:
        date_str = request.args.get("date") or local_today_str()
        designation = request.args.get("designation", "")
        search = request.args.get("search", "")
        try:
            parse_local_date(date_str)
            page = int(request.args.get("page", "1"))
        except ValueError:
            return _error_response("Invalid date or page parameter", 400)

        try:
            summary = db.get_reports_summary(
                date_str=date_str,
                designation=designation,
                search=search,
                page=page,
            )
        except ValueError as exc:
            return _error_response(str(exc), 400)
        return jsonify(summary)

    @app.route("/api/reports/logs/<person_id>", methods=["GET"])
    @login_required
    def reports_person_logs(person_id: str) -> tuple[Response, int] | Response:
        date_str = request.args.get("date") or local_today_str()
        try:
            parse_local_date(date_str)
        except ValueError:
            return _error_response("Invalid date format; expected YYYY-MM-DD", 400)

        res = db.get_report_person_logs(person_id, date_str)
        if not res:
            return _error_response("Person not found", 404)
        return jsonify(res)

    @app.route("/api/download_reports", methods=["GET"])
    @login_required
    def download_reports() -> tuple[Response, int] | Response:
        start_date = request.args.get("start_date") or local_today_str()
        end_date = request.args.get("end_date") or start_date
        designation = request.args.get("designation", "")
        fmt = (request.args.get("format") or "csv").strip().lower()

        try:
            rows = db.get_reports_export_rows(
                start_date=start_date,
                end_date=end_date,
                designation=designation,
            )
        except ValueError as exc:
            return _error_response(str(exc), 400)

        headers = [
            "Date",
            "Employee ID",
            "Name",
            "Designation",
            "Status",
            "First Entry",
            "Last Exit",
            "Total Hours",
            "Detections",
        ]

        if fmt in ("xlsx", "excel"):
            wb = Workbook()
            ws = wb.active
            ws.title = "Attendance Report"
            ws.append(headers)
            for r in rows:
                ws.append(
                    [
                        r["date"],
                        r["employee_id"],
                        r["name"],
                        r["designation"],
                        r["status"],
                        r["first_entry"],
                        r["last_exit"],
                        r["total_hours"],
                        r["detections"],
                    ]
                )
            buf = io.BytesIO()
            wb.save(buf)
            buf.seek(0)
            filename = f"nexus_attendance_{start_date}_to_{end_date}.xlsx"
            return Response(
                buf.getvalue(),
                mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

        sio = io.StringIO()
        writer = csv.writer(sio)
        writer.writerow(headers)
        for r in rows:
            writer.writerow(
                [
                    r["date"],
                    r["employee_id"],
                    r["name"],
                    r["designation"],
                    r["status"],
                    r["first_entry"],
                    r["last_exit"],
                    r["total_hours"],
                    r["detections"],
                ]
            )
        filename = f"nexus_attendance_{start_date}_to_{end_date}.csv"
        return Response(
            sio.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.route("/api/analytics/trends", methods=["GET"])
    @login_required
    def analytics_trends() -> Response:
        range_key = request.args.get("range", "7days")
        return jsonify(db.get_analytics_trends(range_key))

    @app.route("/api/user_logs", methods=["GET"])
    @login_required
    def user_logs() -> tuple[Response, int] | Response:
        person_id = request.args.get("person_id", "")
        start_date = request.args.get("start_date") or local_today_str()
        end_date = request.args.get("end_date") or start_date
        log_type = request.args.get("log_type", "all")
        try:
            res = db.get_user_logs(
                person_id=person_id,
                start_date=start_date,
                end_date=end_date,
                log_type=log_type,
            )
        except ValueError as exc:
            return _error_response(str(exc), 400)
        return jsonify(res)

    @app.route("/api/download_user_logs", methods=["GET"])
    @login_required
    def download_user_logs() -> tuple[Response, int] | Response:
        person_id = request.args.get("person_id", "")
        start_date = request.args.get("start_date") or local_today_str()
        end_date = request.args.get("end_date") or start_date
        log_type = request.args.get("log_type", "all")
        try:
            res = db.get_user_logs(
                person_id=person_id,
                start_date=start_date,
                end_date=end_date,
                log_type=log_type,
                limit=5000,
            )
        except ValueError as exc:
            return _error_response(str(exc), 400)

        sio = io.StringIO()
        writer = csv.writer(sio)
        writer.writerow(
            [
                "Timestamp (Local)",
                "Employee ID",
                "Name",
                "Designation",
                "Log Type",
                "Camera",
                "Confidence",
            ]
        )
        for row in res["logs"]:
            writer.writerow(
                [
                    row["local_datetime"],
                    row["employee_id"],
                    row["name"],
                    row["designation"],
                    row["camera_type"],
                    row["camera_name"],
                    row["confidence"] if row["confidence"] is not None else "",
                ]
            )
        filename = f"nexus_user_logs_{start_date}_to_{end_date}.csv"
        return Response(
            sio.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # ------------------------------------------------------------------
    # Socket.IO Events
    # ------------------------------------------------------------------
    @socketio.on("connect")
    def handle_connect() -> bool | None:
        if not session.get("username"):
            return False
        socketio.emit("stats_update", db.get_dashboard_stats(local_today_str()))
        return True

    @socketio.on("request_stats")
    def handle_request_stats() -> None:
        if session.get("username"):
            socketio.emit("stats_update", db.get_dashboard_stats(local_today_str()))

    return app, socketio


if __name__ == "__main__":
    flask_app, sio = create_app()
    host = os.getenv("FLASK_HOST", "0.0.0.0")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = _env_bool("FLASK_DEBUG", False)
    logger.info("Starting Nexus Vision backend on %s:%d", host, port)
    sio.run(flask_app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
