"""Initialize MongoDB collections, indexes, and seed the initial admin user."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from database_manager import DatabaseManager  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("init_db")


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BACKEND_DIR / ".env")

    db = DatabaseManager()
    try:
        db.ping()
    except Exception as exc:
        logger.error("Failed to connect to MongoDB (%s): %s", db.mongo_uri, exc)
        return 1

    db.ensure_indexes()

    admin_username = os.getenv("ADMIN_USERNAME", "").strip()
    admin_password = os.getenv("ADMIN_PASSWORD", "")

    if not admin_username or not admin_password:
        logger.warning(
            "ADMIN_USERNAME or ADMIN_PASSWORD not set in .env; skipping admin user seed. "
            "Use backend/scripts/manage_users.py to create an admin account."
        )
        return 0

    existing = db.get_user_by_username(admin_username)
    if existing:
        if (
            admin_password != "change-me-strong-password"
            and db.verify_user(admin_username, "change-me-strong-password")
        ):
            try:
                db.reset_user_password(admin_username, admin_password, min_length=1)
                logger.info("Updated '%s' password from .env.", admin_username)
            except ValueError as exc:
                logger.error("Could not update admin password: %s", exc)
                return 1
        else:
            logger.info("Admin user '%s' already exists; skipping seed.", admin_username)
    else:
        try:
            db.create_user(admin_username, admin_password, min_length=1)
            logger.info("Seeded initial admin user '%s'.", admin_username)
        except ValueError as exc:
            logger.error("Could not seed admin user: %s", exc)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
