"""Unified single-service runner for Nexus Vision.

Initializes MongoDB indexes/admin seed, mounts the pure-static frontend
alongside the Flask REST API + Socket.IO + MJPEG backend, and runs the
entire project from one process on a single port.

Usage:
    python run.py
    python run.py --port 5000
    python run.py --with-vite   # optional: also launch Vite HMR dev server
"""

from __future__ import annotations

import argparse
import logging
import mimetypes
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from flask import Response, abort, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
FRONTEND_PUBLIC_DIR = FRONTEND_DIR / "public"

# Ensure backend modules are importable from project root
sys.path.insert(0, str(BACKEND_DIR))

# Fix Windows registry MIME-type quirks for ES modules and fonts
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("font/woff2", ".woff2")

from app import create_app  # noqa: E402
from database_manager import DatabaseManager  # noqa: E402

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nexus_vision.service")

RESERVED_EXACT = {"login", "logout", "socket.io"}
RESERVED_PREFIXES = ("api/", "video_feed/", "static/", "socket.io/")


def _init_database(db: DatabaseManager) -> None:
    """Verify MongoDB connectivity, ensure indexes, and seed initial admin if configured."""
    db.ping()
    db.ensure_indexes()

    admin_username = os.getenv("ADMIN_USERNAME", "").strip()
    admin_password = os.getenv("ADMIN_PASSWORD", "")
    if admin_username and admin_password:
        existing = db.get_user_by_username(admin_username)
        if not existing:
            try:
                db.create_user(admin_username, admin_password, min_length=1)
                logger.info("Seeded initial admin user '%s'.", admin_username)
            except ValueError as exc:
                logger.warning("Skipped admin seed: %s", exc)
        elif (
            admin_password != "change-me-strong-password"
            and db.verify_user(admin_username, "change-me-strong-password")
        ):
            try:
                db.reset_user_password(admin_username, admin_password, min_length=1)
                logger.info(
                    "Updated '%s' password from .env (replaced initial placeholder).",
                    admin_username,
                )
            except ValueError as exc:
                logger.warning("Could not update '%s' password from .env: %s", admin_username, exc)
    else:
        logger.info(
            "ADMIN_USERNAME/ADMIN_PASSWORD not set; skipping admin seed "
            "(use backend/scripts/manage_users.py or /signup.html)."
        )


def _mount_static_frontend(app) -> None:
    """Serve static HTML, ES modules, and public vendor assets without Jinja."""

    @app.route("/", methods=["GET"])
    def serve_root() -> Response:
        return send_from_directory(str(FRONTEND_DIR), "index.html")

    @app.route("/<path:asset_path>", methods=["GET"])
    def serve_frontend_asset(asset_path: str) -> Response:
        normalized = asset_path.lstrip("/")
        if normalized in RESERVED_EXACT or any(
            normalized.startswith(p) for p in RESERVED_PREFIXES
        ):
            abort(404)

        for root in (FRONTEND_DIR, FRONTEND_PUBLIC_DIR):
            candidate = (root / normalized).resolve()
            try:
                candidate.relative_to(root.resolve())
            except ValueError:
                abort(403)
            if candidate.is_file():
                rel = candidate.relative_to(root).as_posix()
                return send_from_directory(str(root), rel)

        abort(404)


def _start_vite_if_requested() -> subprocess.Popen | None:
    npm_exe = shutil.which("npm")
    if not npm_exe:
        logger.warning("npm not found in PATH; skipping --with-vite.")
        return None
    if not (FRONTEND_DIR / "node_modules").exists():
        logger.info("Installing frontend npm dependencies...")
        subprocess.run([npm_exe, "install"], cwd=str(FRONTEND_DIR), check=True)
    logger.info("Starting Vite dev server in background...")
    return subprocess.Popen([npm_exe, "run", "dev"], cwd=str(FRONTEND_DIR))


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BACKEND_DIR / ".env")

    parser = argparse.ArgumentParser(description="Run full Nexus Vision service")
    parser.add_argument("--host", default=os.getenv("FLASK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("FLASK_PORT", "5000")))
    parser.add_argument(
        "--debug",
        action="store_true",
        default=os.getenv("FLASK_DEBUG", "false").strip().lower() in ("1", "true", "yes"),
    )
    parser.add_argument("--no-init", action="store_true", help="Skip DB index/admin initialization")
    parser.add_argument(
        "--with-vite",
        action="store_true",
        help="Also spawn Vite dev server on port 5173",
    )
    args = parser.parse_args()

    db = DatabaseManager()
    if not args.no_init:
        try:
            _init_database(db)
        except Exception as exc:
            logger.error("MongoDB initialization failed (%s): %s", db.mongo_uri, exc)
            return 1

    app, socketio = create_app(db_manager=db, start_camera_reset=True)
    _mount_static_frontend(app)

    vite_proc: subprocess.Popen | None = None
    if args.with_vite:
        vite_proc = _start_vite_if_requested()

    def _shutdown_handler(*_args) -> None:
        if vite_proc and vite_proc.poll() is None:
            vite_proc.terminate()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    display_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    logger.info("Nexus Vision unified service ready at http://%s:%d/login.html", display_host, args.port)
    try:
        socketio.run(
            app,
            host=args.host,
            port=args.port,
            debug=args.debug,
            allow_unsafe_werkzeug=True,
        )
    finally:
        if vite_proc and vite_proc.poll() is None:
            vite_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
