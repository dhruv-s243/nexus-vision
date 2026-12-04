"""CLI script to create a new Nexus Vision user with secure password confirmation."""

from __future__ import annotations

import getpass
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

from database_manager import DatabaseManager  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("manage_users")


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BACKEND_DIR / ".env")

    db = DatabaseManager()
    try:
        db.ping()
        db.ensure_indexes()
    except Exception as exc:
        logger.error("Cannot connect to MongoDB: %s", exc)
        return 1

    username = input("Enter new username: ").strip()
    if not username:
        logger.error("Username cannot be empty.")
        return 1

    password = getpass.getpass("Enter password (min 6 chars): ")
    confirm = getpass.getpass("Confirm password: ")
    if password != confirm:
        logger.error("Passwords do not match.")
        return 1

    try:
        user = db.create_user(username, password)
        logger.info("User '%s' created successfully (id=%s).", user["username"], user["id"])
    except ValueError as exc:
        logger.error("Failed to create user: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
