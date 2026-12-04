"""MongoDB database access layer for Nexus Vision."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, DESCENDING, TEXT, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError
from werkzeug.security import check_password_hash, generate_password_hash

logger = logging.getLogger(__name__)


def get_app_timezone() -> ZoneInfo:
    """Return configured local IANA timezone, falling back to UTC."""
    tz_name = os.getenv("APP_TIMEZONE", "Asia/Kolkata").strip() or "UTC"
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        logger.warning("Invalid APP_TIMEZONE '%s'; falling back to UTC", tz_name)
        return ZoneInfo("UTC")


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def ensure_utc(dt: datetime) -> datetime:
    """Normalize a datetime (naive assumed UTC) to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_local_dt(dt: datetime, tz: ZoneInfo | None = None) -> datetime:
    """Convert a UTC/aware datetime into the application's local timezone."""
    target_tz = tz or get_app_timezone()
    return ensure_utc(dt).astimezone(target_tz)


def format_local_time(dt: datetime | None, tz: ZoneInfo | None = None) -> str | None:
    """Format a datetime as local HH:MM:SS string, or None."""
    if dt is None:
        return None
    return to_local_dt(dt, tz).strftime("%H:%M:%S")


def format_local_datetime(dt: datetime | None, tz: ZoneInfo | None = None) -> str | None:
    """Format a datetime as local YYYY-MM-DD HH:MM:SS string, or None."""
    if dt is None:
        return None
    return to_local_dt(dt, tz).strftime("%Y-%m-%d %H:%M:%S")


def local_today_str(tz: ZoneInfo | None = None) -> str:
    """Return today's date string (YYYY-MM-DD) in the configured local timezone."""
    target_tz = tz or get_app_timezone()
    return datetime.now(target_tz).strftime("%Y-%m-%d")


def parse_local_date(date_str: str) -> datetime.date:
    """Parse a YYYY-MM-DD string into a date object, raising ValueError if invalid."""
    if not isinstance(date_str, str):
        raise ValueError("Date must be a string in YYYY-MM-DD format")
    return datetime.strptime(date_str.strip(), "%Y-%m-%d").date()


def local_date_bounds_utc(date_str: str, tz: ZoneInfo | None = None) -> tuple[datetime, datetime]:
    """Return [start_utc, end_utc) covering a single local calendar date."""
    target_tz = tz or get_app_timezone()
    d = parse_local_date(date_str)
    start_local = datetime.combine(d, time.min, tzinfo=target_tz)
    end_local = start_local + timedelta(days=1)
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def local_range_bounds_utc(
    start_date_str: str, end_date_str: str, tz: ZoneInfo | None = None
) -> tuple[datetime, datetime]:
    """Return [start_utc, end_utc) covering inclusive local dates start..end."""
    target_tz = tz or get_app_timezone()
    d_start = parse_local_date(start_date_str)
    d_end = parse_local_date(end_date_str)
    if d_end < d_start:
        raise ValueError("end_date must be on or after start_date")
    start_local = datetime.combine(d_start, time.min, tzinfo=target_tz)
    end_local = datetime.combine(d_end + timedelta(days=1), time.min, tzinfo=target_tz)
    return start_local.astimezone(timezone.utc), end_local.astimezone(timezone.utc)


def sanitize_str(value: Any, max_len: int = 200, field_name: str = "input") -> str:
    """Validate that value is a plain string (preventing NoSQL operator injection) and strip it."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if len(cleaned) > max_len:
        raise ValueError(f"{field_name} exceeds maximum length of {max_len}")
    return cleaned


def parse_object_id(value: Any) -> ObjectId | None:
    """Safely parse a string or ObjectId into an ObjectId, returning None if invalid."""
    if isinstance(value, ObjectId):
        return value
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not ObjectId.is_valid(candidate):
        return None
    try:
        return ObjectId(candidate)
    except InvalidId:
        return None


def serialize_value(val: Any) -> Any:
    """Recursively convert ObjectId and datetime instances into JSON-safe values."""
    if isinstance(val, ObjectId):
        return str(val)
    if isinstance(val, datetime):
        return ensure_utc(val).isoformat().replace("+00:00", "Z")
    if isinstance(val, list):
        return [serialize_value(item) for item in val]
    if isinstance(val, dict):
        return {k: serialize_value(v) for k, v in val.items()}
    return val


def serialize_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert a MongoDB document into a JSON-safe dict with string `id`."""
    if doc is None:
        return None
    out: dict[str, Any] = {}
    for key, val in doc.items():
        if key == "_id":
            out["id"] = str(val)
        else:
            out[key] = serialize_value(val)
    return out


def compute_attendance_summary(
    logs: list[dict[str, Any]], tz: ZoneInfo | None = None
) -> dict[str, Any]:
    """Compute first_entry, last_exit, total_hours, and formatted logs for one person.

    Expects `logs` sorted ascending by `detected_at`.
    Paired entry -> exit intervals are summed; a trailing entry without an exit
    is handled gracefully (ignored in total_hours while still preserving first_entry).
    """
    target_tz = tz or get_app_timezone()
    sorted_logs = sorted(logs, key=lambda item: ensure_utc(item["detected_at"]))

    first_entry_dt: datetime | None = None
    last_exit_dt: datetime | None = None
    open_entry_dt: datetime | None = None
    total_seconds = 0.0
    formatted_logs: list[dict[str, Any]] = []

    for log in sorted_logs:
        dt_utc = ensure_utc(log["detected_at"])
        cam_type = str(log.get("camera_type") or "").strip().lower()
        camera_name = log.get("camera_name") or "Unknown Camera"

        if cam_type == "entry":
            if first_entry_dt is None:
                first_entry_dt = dt_utc
            if open_entry_dt is None:
                open_entry_dt = dt_utc
        elif cam_type == "exit":
            last_exit_dt = dt_utc
            if open_entry_dt is not None:
                delta = (dt_utc - open_entry_dt).total_seconds()
                if delta > 0:
                    total_seconds += delta
                open_entry_dt = None

        formatted_logs.append(
            {
                "type": cam_type or "unknown",
                "time": format_local_time(dt_utc, target_tz),
                "detected_at": serialize_value(dt_utc),
                "camera": camera_name,
                "snapshot_path": log.get("snapshot_path"),
                "confidence": log.get("confidence"),
            }
        )

    total_hours = round(total_seconds / 3600.0, 2)
    return {
        "first_entry": format_local_time(first_entry_dt, target_tz),
        "last_exit": format_local_time(last_exit_dt, target_tz),
        "total_hours": total_hours,
        "logs": formatted_logs,
    }


class DatabaseManager:
    """Encapsulates all MongoDB operations, indexes, and aggregations."""

    def __init__(self, mongo_uri: str | None = None, db_name: str | None = None) -> None:
        self.mongo_uri = mongo_uri or os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
        self.db_name = db_name or os.getenv("DB_NAME", "nexus_vision")
        self.client: MongoClient = MongoClient(
            self.mongo_uri,
            serverSelectionTimeoutMS=5000,
            tz_aware=True,
        )
        self.db: Database = self.client[self.db_name]

    @property
    def users(self) -> Collection:
        return self.db["users"]

    @property
    def cameras(self) -> Collection:
        return self.db["cameras"]

    @property
    def recognized_persons(self) -> Collection:
        return self.db["recognized_persons"]

    @property
    def unrecognized_persons(self) -> Collection:
        return self.db["unrecognized_persons"]

    @property
    def detection_logs(self) -> Collection:
        return self.db["detection_logs"]

    def ping(self) -> bool:
        """Verify MongoDB connectivity."""
        self.client.admin.command("ping")
        return True

    def ensure_indexes(self) -> None:
        """Create required collections and indexes idempotently."""
        self.users.create_index([("username", ASCENDING)], unique=True, name="idx_users_username")

        self.recognized_persons.create_index(
            [("employee_id", ASCENDING)],
            unique=True,
            sparse=True,
            name="idx_recognized_employee_id",
        )
        self.recognized_persons.create_index(
            [("name", TEXT)],
            name="idx_recognized_name_text",
        )

        self.detection_logs.create_index(
            [("person_id", ASCENDING), ("detected_at", DESCENDING)],
            name="idx_logs_person_time",
        )
        self.detection_logs.create_index(
            [("detected_at", DESCENDING)],
            name="idx_logs_time_desc",
        )
        self.detection_logs.create_index(
            [("camera_id", ASCENDING), ("detected_at", ASCENDING)],
            name="idx_logs_camera_time",
        )
        self.cameras.create_index([("created_at", ASCENDING)], name="idx_cameras_created")
        self.unrecognized_persons.create_index(
            [("last_seen", DESCENDING)], name="idx_unrecognized_last_seen"
        )
        logger.info("MongoDB indexes ensured on database '%s'", self.db_name)

    def close(self) -> None:
        self.client.close()

    # ------------------------------------------------------------------
    # Users & Authentication
    # ------------------------------------------------------------------
    def create_user(
        self, username: str, password: str, min_length: int = 6
    ) -> dict[str, Any]:
        clean_user = sanitize_str(username, max_len=64, field_name="username")
        if len(clean_user) < 3:
            raise ValueError("Username must be at least 3 characters")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", clean_user):
            raise ValueError("Username may contain only letters, digits, _, ., and -")
        if not isinstance(password, str) or len(password) < min_length:
            raise ValueError(f"Password must be at least {min_length} characters")

        doc = {
            "username": clean_user,
            "password_hash": generate_password_hash(password),
            "created_at": utc_now(),
        }
        try:
            result = self.users.insert_one(doc)
        except DuplicateKeyError as exc:
            raise ValueError(f"Username '{clean_user}' already exists") from exc
        doc["_id"] = result.inserted_id
        serialized = serialize_doc(doc)
        assert serialized is not None
        serialized.pop("password_hash", None)
        return serialized

    def verify_user(self, username: str, password: str) -> dict[str, Any] | None:
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        clean_user = username.strip()
        if not clean_user or not password:
            return None
        user = self.users.find_one({"username": clean_user})
        if not user:
            return None
        if not check_password_hash(user["password_hash"], password):
            return None
        serialized = serialize_doc(user)
        assert serialized is not None
        serialized.pop("password_hash", None)
        return serialized

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        clean_user = sanitize_str(username, max_len=64, field_name="username")
        user = self.users.find_one({"username": clean_user}, {"password_hash": 0})
        return serialize_doc(user)

    def reset_user_password(
        self, username: str, new_password: str, min_length: int = 6
    ) -> bool:
        clean_user = sanitize_str(username, max_len=64, field_name="username")
        if not isinstance(new_password, str) or len(new_password) < min_length:
            raise ValueError(f"Password must be at least {min_length} characters")
        res = self.users.update_one(
            {"username": clean_user},
            {"$set": {"password_hash": generate_password_hash(new_password)}},
        )
        return res.matched_count > 0

    # ------------------------------------------------------------------
    # Cameras
    # ------------------------------------------------------------------
    def list_cameras(self) -> list[dict[str, Any]]:
        docs = self.cameras.find().sort("created_at", ASCENDING)
        return [serialize_doc(d) for d in docs if d is not None]

    def get_camera(self, camera_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(camera_id)
        if oid is None:
            return None
        return serialize_doc(self.cameras.find_one({"_id": oid}))

    def add_camera(self, name: str, rtsp_url: str | int, camera_type: str) -> dict[str, Any]:
        clean_name = sanitize_str(name, max_len=100, field_name="name")
        if not clean_name:
            raise ValueError("Camera name is required")

        if isinstance(rtsp_url, int) and not isinstance(rtsp_url, bool):
            parsed_source: str | int = rtsp_url
        elif isinstance(rtsp_url, str):
            stripped = rtsp_url.strip()
            if not stripped:
                raise ValueError("Camera RTSP URL or webcam index is required")
            if stripped.isdigit():
                parsed_source = int(stripped)
            else:
                if not re.match(r"^(rtsp|rtsps|http|https)://", stripped, re.IGNORECASE):
                    raise ValueError(
                        "Source must be a numeric webcam index or a valid rtsp/http URL"
                    )
                parsed_source = stripped
        else:
            raise ValueError("rtsp_url must be a string or integer webcam index")

        clean_type = sanitize_str(camera_type, max_len=40, field_name="camera_type").lower()
        if not clean_type:
            clean_type = "entry"

        doc = {
            "name": clean_name,
            "rtsp_url": parsed_source,
            "camera_type": clean_type,
            "is_running": False,
            "created_at": utc_now(),
        }
        res = self.cameras.insert_one(doc)
        doc["_id"] = res.inserted_id
        serialized = serialize_doc(doc)
        assert serialized is not None
        return serialized

    def set_camera_running(self, camera_id: str, is_running: bool) -> bool:
        oid = parse_object_id(camera_id)
        if oid is None:
            return False
        res = self.cameras.update_one(
            {"_id": oid},
            {"$set": {"is_running": bool(is_running)}},
        )
        return res.matched_count > 0

    def reset_all_cameras_stopped(self) -> None:
        """Reset all camera is_running flags on startup."""
        self.cameras.update_many({}, {"$set": {"is_running": False}})

    def delete_camera(self, camera_id: str) -> bool:
        oid = parse_object_id(camera_id)
        if oid is None:
            return False
        res = self.cameras.delete_one({"_id": oid})
        return res.deleted_count > 0

    # ------------------------------------------------------------------
    # Recognized Persons
    # ------------------------------------------------------------------
    def list_recognized_persons(self) -> list[dict[str, Any]]:
        cursor = self.recognized_persons.find(
            {},
            {
                "name": 1,
                "designation": 1,
                "employee_id": 1,
                "image_path": 1,
                "angle_count": 1,
                "embeddings": 1,
                "created_at": 1,
            },
        ).sort("name", ASCENDING)

        persons: list[dict[str, Any]] = []
        for doc in cursor:
            angle_count = doc.get("angle_count")
            if angle_count is None:
                angle_count = len(doc.get("embeddings") or [])
            persons.append(
                {
                    "id": str(doc["_id"]),
                    "name": doc.get("name", ""),
                    "designation": doc.get("designation", ""),
                    "employee_id": doc.get("employee_id", ""),
                    "image_path": doc.get("image_path", ""),
                    "angle_count": int(angle_count),
                    "created_at": serialize_value(doc.get("created_at")),
                }
            )
        return persons

    def get_recognized_person(self, person_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(person_id)
        if oid is None:
            return None
        doc = self.recognized_persons.find_one({"_id": oid})
        if not doc:
            return None
        out = serialize_doc(doc)
        assert out is not None
        if "embeddings" in out:
            out["angle_count"] = len(out["embeddings"])
            # Strip raw float vectors from standard API detail response to keep payloads light
            out["angles"] = [
                {
                    "image_path": e.get("image_path"),
                    "created_at": e.get("created_at"),
                }
                for e in out["embeddings"]
            ]
            out.pop("embeddings", None)
        return out

    def get_all_recognized_embeddings(self) -> list[dict[str, Any]]:
        """Load person metadata and all embedding vectors for in-memory matching cache."""
        cursor = self.recognized_persons.find(
            {},
            {"name": 1, "designation": 1, "employee_id": 1, "embeddings": 1},
        )
        records: list[dict[str, Any]] = []
        for doc in cursor:
            pid = str(doc["_id"])
            for emb in doc.get("embeddings") or []:
                vec = emb.get("vector")
                if vec:
                    records.append(
                        {
                            "person_id": pid,
                            "name": doc.get("name", "Unknown"),
                            "designation": doc.get("designation", ""),
                            "employee_id": doc.get("employee_id", ""),
                            "vector": vec,
                        }
                    )
        return records

    def create_recognized_person(
        self,
        name: str,
        designation: str,
        employee_id: str,
        embeddings: list[dict[str, Any]],
        primary_image_path: str,
    ) -> dict[str, Any]:
        clean_name = sanitize_str(name, max_len=120, field_name="name")
        clean_desig = sanitize_str(designation, max_len=120, field_name="designation")
        clean_emp = sanitize_str(employee_id, max_len=64, field_name="employee_id")
        if not clean_name:
            raise ValueError("Person name is required")
        if not clean_emp:
            raise ValueError("Employee ID is required")
        if not embeddings:
            raise ValueError("At least one valid face embedding is required")

        now = utc_now()
        emb_docs = [
            {
                "vector": [float(x) for x in item["vector"]],
                "image_path": item["image_path"],
                "created_at": item.get("created_at") or now,
            }
            for item in embeddings
        ]
        doc = {
            "name": clean_name,
            "designation": clean_desig,
            "employee_id": clean_emp,
            "image_path": primary_image_path,
            "embeddings": emb_docs,
            "angle_count": len(emb_docs),
            "created_at": now,
        }
        try:
            res = self.recognized_persons.insert_one(doc)
        except DuplicateKeyError as exc:
            raise ValueError(f"Employee ID '{clean_emp}' is already enrolled") from exc

        return {
            "id": str(res.inserted_id),
            "name": clean_name,
            "designation": clean_desig,
            "employee_id": clean_emp,
            "image_path": primary_image_path,
            "angle_count": len(emb_docs),
            "created_at": serialize_value(now),
        }

    def add_person_angles(
        self, person_id: str, new_embeddings: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        oid = parse_object_id(person_id)
        if oid is None:
            return None
        if not new_embeddings:
            raise ValueError("At least one valid face embedding is required")
        now = utc_now()
        emb_docs = [
            {
                "vector": [float(x) for x in item["vector"]],
                "image_path": item["image_path"],
                "created_at": item.get("created_at") or now,
            }
            for item in new_embeddings
        ]
        updated = self.recognized_persons.find_one_and_update(
            {"_id": oid},
            {
                "$push": {"embeddings": {"$each": emb_docs}},
                "$inc": {"angle_count": len(emb_docs)},
            },
            return_document=True,
        )
        if not updated:
            return None
        return {
            "id": str(updated["_id"]),
            "name": updated.get("name", ""),
            "designation": updated.get("designation", ""),
            "employee_id": updated.get("employee_id", ""),
            "image_path": updated.get("image_path", ""),
            "angle_count": len(updated.get("embeddings") or []),
        }

    def update_recognized_person(
        self, person_id: str, name: str, designation: str, employee_id: str
    ) -> dict[str, Any] | None:
        oid = parse_object_id(person_id)
        if oid is None:
            return None
        clean_name = sanitize_str(name, max_len=120, field_name="name")
        clean_desig = sanitize_str(designation, max_len=120, field_name="designation")
        clean_emp = sanitize_str(employee_id, max_len=64, field_name="employee_id")
        if not clean_name:
            raise ValueError("Person name is required")
        if not clean_emp:
            raise ValueError("Employee ID is required")

        try:
            updated = self.recognized_persons.find_one_and_update(
                {"_id": oid},
                {
                    "$set": {
                        "name": clean_name,
                        "designation": clean_desig,
                        "employee_id": clean_emp,
                    }
                },
                return_document=True,
            )
        except DuplicateKeyError as exc:
            raise ValueError(f"Employee ID '{clean_emp}' is already assigned to another person") from exc

        if not updated:
            return None
        return {
            "id": str(updated["_id"]),
            "name": updated.get("name", ""),
            "designation": updated.get("designation", ""),
            "employee_id": updated.get("employee_id", ""),
            "image_path": updated.get("image_path", ""),
            "angle_count": len(updated.get("embeddings") or []),
        }

    def delete_recognized_person(self, person_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(person_id)
        if oid is None:
            return None
        return self.recognized_persons.find_one_and_delete({"_id": oid})

    # ------------------------------------------------------------------
    # Unrecognized Persons
    # ------------------------------------------------------------------
    def count_unrecognized_persons(self) -> int:
        return self.unrecognized_persons.count_documents({})

    def list_unrecognized_persons(self, limit: int = 200) -> list[dict[str, Any]]:
        docs = self.unrecognized_persons.find().sort("last_seen", DESCENDING).limit(limit)
        out: list[dict[str, Any]] = []
        for doc in docs:
            out.append(
                {
                    "id": str(doc["_id"]),
                    "image_path": doc.get("image_path", ""),
                    "first_seen": serialize_value(doc.get("first_seen")),
                    "last_seen": serialize_value(doc.get("last_seen")),
                    "seen_count": int(doc.get("seen_count", 1)),
                }
            )
        return out

    def get_all_unrecognized_embeddings(self) -> list[dict[str, Any]]:
        cursor = self.unrecognized_persons.find({}, {"embedding": 1, "image_path": 1})
        out: list[dict[str, Any]] = []
        for doc in cursor:
            vec = doc.get("embedding")
            if vec:
                out.append(
                    {
                        "id": str(doc["_id"]),
                        "image_path": doc.get("image_path", ""),
                        "vector": vec,
                    }
                )
        return out

    def create_unrecognized_person(
        self, image_path: str, embedding: list[float]
    ) -> dict[str, Any]:
        now = utc_now()
        doc = {
            "image_path": image_path,
            "embedding": [float(x) for x in embedding],
            "first_seen": now,
            "last_seen": now,
            "seen_count": 1,
        }
        res = self.unrecognized_persons.insert_one(doc)
        doc["_id"] = res.inserted_id
        serialized = serialize_doc(doc)
        assert serialized is not None
        serialized.pop("embedding", None)
        return serialized

    def touch_unrecognized_person(self, unrecognized_id: str) -> bool:
        oid = parse_object_id(unrecognized_id)
        if oid is None:
            return False
        res = self.unrecognized_persons.update_one(
            {"_id": oid},
            {"$set": {"last_seen": utc_now()}, "$inc": {"seen_count": 1}},
        )
        return res.matched_count > 0

    def promote_unrecognized_person(
        self, unrecognized_id: str, name: str, employee_id: str, designation: str
    ) -> dict[str, Any]:
        oid = parse_object_id(unrecognized_id)
        if oid is None:
            raise ValueError("Invalid unrecognized person ID")

        unrec = self.unrecognized_persons.find_one({"_id": oid})
        if not unrec:
            raise LookupError("Unrecognized person not found")

        embedding = unrec.get("embedding")
        if not embedding:
            raise ValueError("Unrecognized record has no face embedding")

        image_path = unrec.get("image_path", "")
        created = self.create_recognized_person(
            name=name,
            designation=designation,
            employee_id=employee_id,
            embeddings=[
                {
                    "vector": embedding,
                    "image_path": image_path,
                    "created_at": unrec.get("first_seen") or utc_now(),
                }
            ],
            primary_image_path=image_path,
        )

        # Re-link prior detection logs from the unrecognized id to the new recognized person
        new_person_oid = ObjectId(created["id"])
        self.detection_logs.update_many(
            {"person_id": oid, "person_type": "unrecognized"},
            {"$set": {"person_id": new_person_oid, "person_type": "recognized"}},
        )
        self.unrecognized_persons.delete_one({"_id": oid})
        return created

    def delete_unrecognized_person(self, unrecognized_id: str) -> dict[str, Any] | None:
        oid = parse_object_id(unrecognized_id)
        if oid is None:
            return None
        return self.unrecognized_persons.find_one_and_delete({"_id": oid})

    # ------------------------------------------------------------------
    # Detection Logs & Dashboard Stats
    # ------------------------------------------------------------------
    def insert_detection_log(
        self,
        person_id: str | None,
        person_type: str,
        camera_id: str,
        camera_name: str,
        camera_type: str,
        snapshot_path: str | None,
        confidence: float | None,
        detected_at: datetime | None = None,
    ) -> dict[str, Any]:
        p_oid = parse_object_id(person_id) if person_id else None
        c_oid = parse_object_id(camera_id)
        ts = ensure_utc(detected_at) if detected_at else utc_now()
        doc = {
            "person_id": p_oid,
            "person_type": "recognized" if person_type == "recognized" else "unrecognized",
            "camera_id": c_oid if c_oid is not None else camera_id,
            "camera_name": camera_name,
            "camera_type": camera_type,
            "detected_at": ts,
            "snapshot_path": snapshot_path,
            "confidence": round(float(confidence), 4) if confidence is not None else None,
        }
        res = self.detection_logs.insert_one(doc)
        doc["_id"] = res.inserted_id
        serialized = serialize_doc(doc)
        assert serialized is not None
        return serialized

    def get_dashboard_stats(self, date_str: str | None = None) -> dict[str, int]:
        tz = get_app_timezone()
        target_date = date_str or local_today_str(tz)
        start_utc, end_utc = local_date_bounds_utc(target_date, tz)

        persons_count = self.recognized_persons.count_documents({})
        cameras_count = self.cameras.count_documents({})

        pipeline = [
            {"$match": {"detected_at": {"$gte": start_utc, "$lt": end_utc}}},
            {
                "$group": {
                    "_id": None,
                    "detections": {"$sum": 1},
                    "known_ids": {
                        "$addToSet": {
                            "$cond": [
                                {"$eq": ["$person_type", "recognized"]},
                                "$person_id",
                                "$$REMOVE",
                            ]
                        }
                    },
                    "unknown_ids": {
                        "$addToSet": {
                            "$cond": [
                                {"$eq": ["$person_type", "unrecognized"]},
                                "$person_id",
                                "$$REMOVE",
                            ]
                        }
                    },
                }
            },
        ]
        agg = list(self.detection_logs.aggregate(pipeline))
        if agg:
            row = agg[0]
            detections = int(row.get("detections", 0))
            unique_known = len([x for x in row.get("known_ids", []) if x is not None])
            unique_unknown = len([x for x in row.get("unknown_ids", []) if x is not None])
        else:
            detections = 0
            unique_known = 0
            unique_unknown = 0

        return {
            "persons": persons_count,
            "cameras": cameras_count,
            "detections": detections,
            "unique_known": unique_known,
            "unique_unknown": unique_unknown,
        }

    def get_recent_detections(self, limit: int = 15) -> list[dict[str, Any]]:
        tz = get_app_timezone()
        pipeline = [
            {"$sort": {"detected_at": -1}},
            {"$limit": int(limit)},
            {
                "$lookup": {
                    "from": "recognized_persons",
                    "localField": "person_id",
                    "foreignField": "_id",
                    "as": "person_doc",
                }
            },
            {"$unwind": {"path": "$person_doc", "preserveNullAndEmptyArrays": True}},
        ]
        rows = []
        for doc in self.detection_logs.aggregate(pipeline):
            person_doc = doc.get("person_doc") or {}
            rows.append(
                {
                    "id": str(doc["_id"]),
                    "person_id": str(doc["person_id"]) if doc.get("person_id") else None,
                    "person_type": doc.get("person_type"),
                    "person_name": person_doc.get("name")
                    if doc.get("person_type") == "recognized"
                    else "Unrecognized Visitor",
                    "employee_id": person_doc.get("employee_id"),
                    "camera_name": doc.get("camera_name"),
                    "camera_type": doc.get("camera_type"),
                    "detected_at": serialize_value(doc.get("detected_at")),
                    "local_time": format_local_time(doc.get("detected_at"), tz),
                    "snapshot_path": doc.get("snapshot_path"),
                    "confidence": doc.get("confidence"),
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Attendance Aggregation
    # ------------------------------------------------------------------
    def get_attendance(self, date_str: str | None = None) -> dict[str, Any]:
        tz = get_app_timezone()
        selected_date = date_str or local_today_str(tz)
        start_utc, end_utc = local_date_bounds_utc(selected_date, tz)

        pipeline = [
            {
                "$match": {
                    "detected_at": {"$gte": start_utc, "$lt": end_utc},
                    "person_type": "recognized",
                    "person_id": {"$ne": None},
                }
            },
            {"$sort": {"detected_at": 1}},
            {
                "$group": {
                    "_id": "$person_id",
                    "logs": {
                        "$push": {
                            "detected_at": "$detected_at",
                            "camera_type": "$camera_type",
                            "camera_name": "$camera_name",
                            "snapshot_path": "$snapshot_path",
                            "confidence": "$confidence",
                        }
                    },
                }
            },
            {
                "$lookup": {
                    "from": "recognized_persons",
                    "localField": "_id",
                    "foreignField": "_id",
                    "as": "person",
                }
            },
            {"$unwind": "$person"},
            {"$sort": {"person.name": 1}},
        ]

        attendance_data: list[dict[str, Any]] = []
        for row in self.detection_logs.aggregate(pipeline):
            person = row["person"]
            summary = compute_attendance_summary(row.get("logs") or [], tz)
            attendance_data.append(
                {
                    "person_id": str(person["_id"]),
                    "name": person.get("name", ""),
                    "designation": person.get("designation", ""),
                    "employee_id": person.get("employee_id", ""),
                    "image_path": person.get("image_path", ""),
                    "first_entry": summary["first_entry"],
                    "last_exit": summary["last_exit"],
                    "total_hours": summary["total_hours"],
                    "logs": summary["logs"],
                }
            )

        return {
            "selected_date": selected_date,
            "attendance_data": attendance_data,
        }

    # ------------------------------------------------------------------
    # Reports & Exports
    # ------------------------------------------------------------------
    def list_designations(self) -> list[str]:
        vals = self.recognized_persons.distinct("designation")
        return sorted([v for v in vals if isinstance(v, str) and v.strip()])

    def get_reports_summary(
        self,
        date_str: str | None = None,
        designation: str | None = None,
        search: str | None = None,
        page: int = 1,
        per_page: int = 15,
    ) -> dict[str, Any]:
        tz = get_app_timezone()
        selected_date = date_str or local_today_str(tz)
        start_utc, end_utc = local_date_bounds_utc(selected_date, tz)

        match_person: dict[str, Any] = {}
        if designation and designation.strip():
            match_person["designation"] = sanitize_str(designation, 120, "designation")
        if search and search.strip():
            escaped = re.escape(sanitize_str(search, 120, "search"))
            match_person["$or"] = [
                {"name": {"$regex": escaped, "$options": "i"}},
                {"employee_id": {"$regex": escaped, "$options": "i"}},
                {"designation": {"$regex": escaped, "$options": "i"}},
            ]

        total = self.recognized_persons.count_documents(match_person)
        safe_page = max(1, int(page))
        safe_per_page = max(1, min(100, int(per_page)))
        total_pages = max(1, (total + safe_per_page - 1) // safe_per_page)
        skip = (safe_page - 1) * safe_per_page

        persons_cursor = (
            self.recognized_persons.find(
                match_person,
                {"name": 1, "designation": 1, "employee_id": 1, "image_path": 1},
            )
            .sort("name", ASCENDING)
            .skip(skip)
            .limit(safe_per_page)
        )
        persons = list(persons_cursor)
        person_ids = [p["_id"] for p in persons]

        logs_by_person: dict[ObjectId, list[dict[str, Any]]] = {pid: [] for pid in person_ids}
        if person_ids:
            logs_cursor = self.detection_logs.find(
                {
                    "person_id": {"$in": person_ids},
                    "person_type": "recognized",
                    "detected_at": {"$gte": start_utc, "$lt": end_utc},
                }
            ).sort("detected_at", ASCENDING)
            for log in logs_cursor:
                pid = log.get("person_id")
                if pid in logs_by_person:
                    logs_by_person[pid].append(log)

        items: list[dict[str, Any]] = []
        for p in persons:
            p_logs = logs_by_person.get(p["_id"], [])
            summary = compute_attendance_summary(p_logs, tz)
            items.append(
                {
                    "person_id": str(p["_id"]),
                    "name": p.get("name", ""),
                    "designation": p.get("designation", ""),
                    "employee_id": p.get("employee_id", ""),
                    "image_path": p.get("image_path", ""),
                    "first_entry": summary["first_entry"],
                    "last_exit": summary["last_exit"],
                    "total_hours": summary["total_hours"],
                    "log_count": len(p_logs),
                    "status": "Present" if p_logs else "Absent",
                }
            )

        return {
            "selected_date": selected_date,
            "items": items,
            "total": total,
            "page": safe_page,
            "per_page": safe_per_page,
            "total_pages": total_pages,
        }

    def get_report_person_logs(
        self, person_id: str, date_str: str | None = None
    ) -> dict[str, Any] | None:
        tz = get_app_timezone()
        oid = parse_object_id(person_id)
        if oid is None:
            return None
        person = self.recognized_persons.find_one(
            {"_id": oid}, {"name": 1, "designation": 1, "employee_id": 1, "image_path": 1}
        )
        if not person:
            return None

        selected_date = date_str or local_today_str(tz)
        start_utc, end_utc = local_date_bounds_utc(selected_date, tz)
        logs = list(
            self.detection_logs.find(
                {
                    "person_id": oid,
                    "person_type": "recognized",
                    "detected_at": {"$gte": start_utc, "$lt": end_utc},
                }
            ).sort("detected_at", ASCENDING)
        )
        summary = compute_attendance_summary(logs, tz)
        return {
            "person": {
                "id": str(person["_id"]),
                "name": person.get("name", ""),
                "designation": person.get("designation", ""),
                "employee_id": person.get("employee_id", ""),
                "image_path": person.get("image_path", ""),
            },
            "selected_date": selected_date,
            "first_entry": summary["first_entry"],
            "last_exit": summary["last_exit"],
            "total_hours": summary["total_hours"],
            "logs": summary["logs"],
        }

    def get_reports_export_rows(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        designation: str | None = None,
    ) -> list[dict[str, Any]]:
        tz = get_app_timezone()
        today = local_today_str(tz)
        s_date = start_date or today
        e_date = end_date or s_date
        start_utc, end_utc = local_range_bounds_utc(s_date, e_date, tz)

        person_filter: dict[str, Any] = {}
        if designation and designation.strip():
            person_filter["designation"] = sanitize_str(designation, 120, "designation")

        persons = list(
            self.recognized_persons.find(
                person_filter, {"name": 1, "designation": 1, "employee_id": 1}
            ).sort("name", ASCENDING)
        )
        person_map = {p["_id"]: p for p in persons}
        if not person_map:
            return []

        logs_cursor = self.detection_logs.find(
            {
                "person_id": {"$in": list(person_map.keys())},
                "person_type": "recognized",
                "detected_at": {"$gte": start_utc, "$lt": end_utc},
            }
        ).sort("detected_at", ASCENDING)

        grouped: dict[tuple[ObjectId, str], list[dict[str, Any]]] = {}
        for log in logs_cursor:
            pid = log.get("person_id")
            if pid not in person_map:
                continue
            day_key = to_local_dt(log["detected_at"], tz).strftime("%Y-%m-%d")
            grouped.setdefault((pid, day_key), []).append(log)

        d_cur = parse_local_date(s_date)
        d_end = parse_local_date(e_date)
        rows: list[dict[str, Any]] = []
        while d_cur <= d_end:
            day_str = d_cur.strftime("%Y-%m-%d")
            for p in persons:
                p_logs = grouped.get((p["_id"], day_str), [])
                summary = compute_attendance_summary(p_logs, tz)
                rows.append(
                    {
                        "date": day_str,
                        "employee_id": p.get("employee_id", ""),
                        "name": p.get("name", ""),
                        "designation": p.get("designation", ""),
                        "status": "Present" if p_logs else "Absent",
                        "first_entry": summary["first_entry"] or "",
                        "last_exit": summary["last_exit"] or "",
                        "total_hours": summary["total_hours"],
                        "detections": len(p_logs),
                    }
                )
            d_cur += timedelta(days=1)
        return rows

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------
    def get_analytics_trends(self, range_key: str = "7days") -> dict[str, Any]:
        tz = get_app_timezone()
        tz_name = str(tz)
        days_map = {"7days": 7, "14days": 14, "30days": 30, "90days": 90}
        num_days = days_map.get((range_key or "7days").lower(), 7)

        today_local = datetime.now(tz).date()
        start_local = today_local - timedelta(days=num_days - 1)
        start_utc, end_utc = local_range_bounds_utc(
            start_local.strftime("%Y-%m-%d"), today_local.strftime("%Y-%m-%d"), tz
        )

        # Daily known vs unknown
        daily_pipeline = [
            {"$match": {"detected_at": {"$gte": start_utc, "$lt": end_utc}}},
            {
                "$group": {
                    "_id": {
                        "day": {
                            "$dateToString": {
                                "format": "%Y-%m-%d",
                                "date": "$detected_at",
                                "timezone": tz_name,
                            }
                        },
                        "type": "$person_type",
                    },
                    "count": {"$sum": 1},
                }
            },
        ]
        daily_raw: dict[str, dict[str, int]] = {}
        for d_offset in range(num_days):
            day_s = (start_local + timedelta(days=d_offset)).strftime("%Y-%m-%d")
            daily_raw[day_s] = {"recognized": 0, "unrecognized": 0}

        for row in self.detection_logs.aggregate(daily_pipeline):
            day_s = row["_id"]["day"]
            ptype = row["_id"]["type"]
            if day_s in daily_raw and ptype in ("recognized", "unrecognized"):
                daily_raw[day_s][ptype] = int(row["count"])

        labels = list(daily_raw.keys())
        known_series = [daily_raw[d]["recognized"] for d in labels]
        unknown_series = [daily_raw[d]["unrecognized"] for d in labels]

        # Hourly distribution
        hourly_pipeline = [
            {"$match": {"detected_at": {"$gte": start_utc, "$lt": end_utc}}},
            {
                "$group": {
                    "_id": {
                        "$hour": {"date": "$detected_at", "timezone": tz_name}
                    },
                    "count": {"$sum": 1},
                }
            },
        ]
        hourly_counts = [0] * 24
        for row in self.detection_logs.aggregate(hourly_pipeline):
            hour = int(row["_id"])
            if 0 <= hour < 24:
                hourly_counts[hour] = int(row["count"])

        # Top recognized persons
        top_pipeline = [
            {
                "$match": {
                    "detected_at": {"$gte": start_utc, "$lt": end_utc},
                    "person_type": "recognized",
                    "person_id": {"$ne": None},
                }
            },
            {"$group": {"_id": "$person_id", "count": {"$sum": 1}}},
            {"$sort": {"count": -1}},
            {"$limit": 10},
            {
                "$lookup": {
                    "from": "recognized_persons",
                    "localField": "_id",
                    "foreignField": "_id",
                    "as": "person",
                }
            },
            {"$unwind": "$person"},
        ]
        top_persons = [
            {
                "person_id": str(row["_id"]),
                "name": row["person"].get("name", ""),
                "employee_id": row["person"].get("employee_id", ""),
                "designation": row["person"].get("designation", ""),
                "count": int(row["count"]),
            }
            for row in self.detection_logs.aggregate(top_pipeline)
        ]

        return {
            "range": f"{num_days}days",
            "daily": {
                "labels": labels,
                "known": known_series,
                "unknown": unknown_series,
            },
            "hourly": {
                "labels": [f"{h:02d}:00" for h in range(24)],
                "counts": hourly_counts,
            },
            "top_persons": top_persons,
            "totals": {
                "known": sum(known_series),
                "unknown": sum(unknown_series),
            },
        }

    # ------------------------------------------------------------------
    # User Logs
    # ------------------------------------------------------------------
    def get_user_logs(
        self,
        person_id: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        log_type: str | None = None,
        limit: int = 300,
    ) -> dict[str, Any]:
        tz = get_app_timezone()
        today = local_today_str(tz)
        s_date = start_date or today
        e_date = end_date or s_date
        start_utc, end_utc = local_range_bounds_utc(s_date, e_date, tz)

        query: dict[str, Any] = {
            "detected_at": {"$gte": start_utc, "$lt": end_utc},
            "person_type": "recognized",
        }
        selected_pid: str = ""
        if person_id and person_id.strip():
            oid = parse_object_id(person_id)
            if oid is None:
                raise ValueError("Invalid person_id")
            query["person_id"] = oid
            selected_pid = str(oid)

        clean_type = ""
        if log_type and log_type.strip() and log_type.strip().lower() != "all":
            clean_type = sanitize_str(log_type, 40, "log_type").lower()
            query["camera_type"] = clean_type

        pipeline = [
            {"$match": query},
            {"$sort": {"detected_at": -1}},
            {"$limit": int(limit)},
            {
                "$lookup": {
                    "from": "recognized_persons",
                    "localField": "person_id",
                    "foreignField": "_id",
                    "as": "person",
                }
            },
            {"$unwind": {"path": "$person", "preserveNullAndEmptyArrays": True}},
        ]

        logs: list[dict[str, Any]] = []
        for doc in self.detection_logs.aggregate(pipeline):
            person = doc.get("person") or {}
            dt_utc = doc["detected_at"]
            logs.append(
                {
                    "id": str(doc["_id"]),
                    "person_id": str(doc["person_id"]) if doc.get("person_id") else None,
                    "name": person.get("name", "Unknown"),
                    "employee_id": person.get("employee_id", ""),
                    "designation": person.get("designation", ""),
                    "camera_name": doc.get("camera_name", ""),
                    "camera_type": doc.get("camera_type", ""),
                    "detected_at": serialize_value(dt_utc),
                    "local_datetime": format_local_datetime(dt_utc, tz),
                    "snapshot_path": doc.get("snapshot_path") or person.get("image_path") or "",
                    "confidence": doc.get("confidence"),
                }
            )

        persons = [
            {
                "id": p["id"],
                "name": p["name"],
                "employee_id": p["employee_id"],
                "designation": p["designation"],
            }
            for p in self.list_recognized_persons()
        ]

        return {
            "persons": persons,
            "logs": logs,
            "person_id": selected_pid,
            "log_type": clean_type or "all",
            "start_date": s_date,
            "end_date": e_date,
        }
