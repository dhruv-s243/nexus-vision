"""CLI script to reset an existing Nexus Vision user's password."""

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
logger = logging.getLogger("reset_password")


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(BACKEND_DIR / ".env")

    db = DatabaseManager()
    try:
        db.ping()
    except Exception as exc:
        logger.error("Cannot connect to MongoDB: %s", exc)
        return 1

    username = input("Enter username to reset password: ").strip()
    if not username:
        logger.error("Username cannot be empty.")
        return 1

    if not db.get_user_by_username(username):
        logger.error("User '%s' does not exist.", username)
        return 1

    password = getpass.getpass("Enter new password (min 6 chars): ")
    confirm = getpass.getpass("Confirm new password: ")
    if password != confirm:
        logger.error("Passwords do not match.")
        return 1

    try:
        updated = db.reset_user_password(username, password)
    except ValueError as exc:
        logger.error("Failed to reset password: %s", exc)
        return 1

    if updated:
        logger.info("Password updated successfully for '%s'.", username)
        return 0
    logger.error("Failed to update password for '%s'.", username)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
