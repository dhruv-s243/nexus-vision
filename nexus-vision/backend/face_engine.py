"""Face detection, embedding extraction, and vectorized similarity matching."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """Single detected face with bounding box, score, and normalized embedding."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray  # 1-D L2-normalized float32 vector


def l2_normalize(vector: np.ndarray | list[float]) -> np.ndarray:
    """Return L2-normalized float32 1-D vector (or zero vector if norm is 0)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def cosine_similarity(vec_a: np.ndarray | list[float], vec_b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two vectors."""
    a = l2_normalize(vec_a)
    b = l2_normalize(vec_b)
    if a.shape != b.shape or a.size == 0:
        return -1.0
    return float(np.dot(a, b))


def crop_face(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_ratio: float = 0.2,
) -> np.ndarray:
    """Crop face region with optional padding clamped to frame dimensions."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(bw * pad_ratio)
    py = int(bh * pad_ratio)
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    return frame[cy1:cy2, cx1:cx2].copy()


def decode_image_bytes(image_bytes: bytes) -> np.ndarray | None:
    """Decode raw JPEG/PNG image bytes into a BGR OpenCV ndarray."""
    if not image_bytes:
        return None
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frame


class FaceEngine:
    """Thread-safe face detector, embedder, and in-memory NumPy embedding matcher."""

    def __init__(
        self,
        backend: str | None = None,
        recognition_threshold: float | None = None,
        unrecognized_threshold: float | None = None,
        insightface_model: str | None = None,
    ) -> None:
        self.requested_backend = (backend or os.getenv("FACE_BACKEND", "auto")).strip().lower()
        self.recognition_threshold = float(
            recognition_threshold
            if recognition_threshold is not None
            else os.getenv("DETECTION_THRESHOLD", "0.45")
        )
        self.unrecognized_threshold = float(
            unrecognized_threshold
            if unrecognized_threshold is not None
            else os.getenv("UNRECOGNIZED_DEDUP_THRESHOLD", "0.52")
        )
        self.insightface_model = insightface_model or os.getenv("INSIGHTFACE_MODEL", "buffalo_l")

        self._lock = threading.RLock()
        self._detector_lock = threading.Lock()
        self._active_backend: str | None = None
        self._insight_app: Any = None
        self._face_recognition_mod: Any = None
        self._haar_cascade: Any = None

        # Cached normalized matrices
        self._known_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._known_meta: list[dict[str, Any]] = []

        self._unrec_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._unrec_meta: list[dict[str, Any]] = []

    def _ensure_backend(self) -> str:
        """Lazily initialize the computer vision detection/embedding backend."""
        if self._active_backend is not None:
            return self._active_backend

        with self._detector_lock:
            if self._active_backend is not None:
                return self._active_backend

            order = (
                ["insightface", "face_recognition", "opencv_fallback"]
                if self.requested_backend == "auto"
                else [self.requested_backend]
            )

            for candidate in order:
                if candidate == "insightface":
                    try:
                        from insightface.app import FaceAnalysis

                        app = FaceAnalysis(
                            name=self.insightface_model,
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                        )
                        app.prepare(ctx_id=0, det_size=(640, 640))
                        self._insight_app = app
                        self._active_backend = "insightface"
                        logger.info(
                            "FaceEngine initialized with InsightFace (%s)", self.insightface_model
                        )
                        return self._active_backend
                    except Exception as exc:
                        logger.warning("InsightFace unavailable (%s)", exc)

                elif candidate == "face_recognition":
                    try:
                        import face_recognition  # type: ignore

                        self._face_recognition_mod = face_recognition
                        self._active_backend = "face_recognition"
                        logger.info("FaceEngine initialized with face_recognition (dlib)")
                        return self._active_backend
                    except Exception as exc:
                        logger.warning("face_recognition unavailable (%s)", exc)

                elif candidate in ("opencv_fallback", "opencv_sface"):
                    cascade_path = os.path.join(
                        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
                    )
                    cascade = cv2.CascadeClassifier(cascade_path)
                    if not cascade.empty():
                        self._haar_cascade = cascade
                        self._active_backend = "opencv_fallback"
                        logger.warning(
                            "Using OpenCV Haar fallback embedder; install insightface for production accuracy."
                        )
                        return self._active_backend

            raise RuntimeError(
                "No face detection backend could be initialized. Install insightface + onnxruntime."
            )

    def detect_and_embed(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR image and return bounding boxes + L2-normalized embeddings."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        backend = self._ensure_backend()
        results: list[DetectedFace] = []

        if backend == "insightface":
            with self._detector_lock:
                faces = self._insight_app.get(frame_bgr)
            for face in faces:
                bbox_arr = getattr(face, "bbox", None)
                emb_arr = getattr(face, "normed_embedding", None)
                if emb_arr is None:
                    emb_arr = getattr(face, "embedding", None)
                if bbox_arr is None or emb_arr is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bbox_arr[:4]]
                score = float(getattr(face, "det_score", 1.0))
                results.append(
                    DetectedFace(
                        bbox=(x1, y1, x2, y2),
                        det_score=score,
                        embedding=l2_normalize(emb_arr),
                    )
                )
            return results

        if backend == "face_recognition":
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            locations = self._face_recognition_mod.face_locations(rgb, model="hog")
            encodings = self._face_recognition_mod.face_encodings(rgb, locations)
            for (top, right, bottom, left), enc in zip(locations, encodings):
                results.append(
                    DetectedFace(
                        bbox=(int(left), int(top), int(right), int(bottom)),
                        det_score=1.0,
                        embedding=l2_normalize(enc),
                    )
                )
            return results

        # OpenCV fallback (deterministic 128-d grayscale histogram/spatial descriptor)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        rects = self._haar_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48)
        )
        for (x, y, w, h) in rects:
            roi = cv2.resize(gray[y : y + h, x : x + w], (16, 8)).astype(np.float32)
            roi = (roi - float(roi.mean())) / (float(roi.std()) + 1e-6)
            results.append(
                DetectedFace(
                    bbox=(int(x), int(y), int(x + w), int(y + h)),
                    det_score=0.9,
                    embedding=l2_normalize(roi.reshape(-1)),
                )
            )
        return results

    def extract_primary_face(self, image_bytes: bytes) -> tuple[np.ndarray, DetectedFace]:
        """Decode image bytes, detect faces, and return (frame_bgr, largest_face)."""
        frame = decode_image_bytes(image_bytes)
        if frame is None:
            raise ValueError("Invalid or corrupted image file")
        faces = self.detect_and_embed(frame)
        if not faces:
            raise ValueError("No face detected in the provided image")
        # Choose largest bounding box by area
        primary = max(
            faces,
            key=lambda f: max(1, f.bbox[2] - f.bbox[0]) * max(1, f.bbox[3] - f.bbox[1]),
        )
        return frame, primary

    # ------------------------------------------------------------------
    # Embedding Cache Management
    # ------------------------------------------------------------------
    def refresh_cache(self, db_manager: Any) -> tuple[int, int]:
        """Reload all known and unrecognized embeddings from MongoDB into NumPy matrices."""
        known_rows = db_manager.get_all_recognized_embeddings()
        unrec_rows = db_manager.get_all_unrecognized_embeddings()

        known_vecs: list[np.ndarray] = []
        known_meta: list[dict[str, Any]] = []
        for row in known_rows:
            vec = l2_normalize(row["vector"])
            if vec.size > 0:
                known_vecs.append(vec)
                known_meta.append(
                    {
                        "person_id": row["person_id"],
                        "name": row["name"],
                        "designation": row.get("designation", ""),
                        "employee_id": row.get("employee_id", ""),
                    }
                )

        unrec_vecs: list[np.ndarray] = []
        unrec_meta: list[dict[str, Any]] = []
        for row in unrec_rows:
            vec = l2_normalize(row["vector"])
            if vec.size > 0:
                unrec_vecs.append(vec)
                unrec_meta.append(
                    {
                        "id": row["id"],
                        "image_path": row.get("image_path", ""),
                    }
                )

        with self._lock:
            self._known_matrix = (
                np.vstack(known_vecs).astype(np.float32)
                if known_vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._known_meta = known_meta
            self._unrec_matrix = (
                np.vstack(unrec_vecs).astype(np.float32)
                if unrec_vecs
                else np.empty((0, 0), dtype=np.float32)
            )
            self._unrec_meta = unrec_meta

        logger.info(
            "Embedding cache refreshed: %d known vectors, %d unrecognized vectors",
            len(known_meta),
            len(unrec_meta),
        )
        return len(known_meta), len(unrec_meta)

    def add_unrecognized_to_cache(
        self, unrec_id: str, image_path: str, embedding: np.ndarray | list[float]
    ) -> None:
        """Append a newly captured unrecognized face embedding to the in-memory cache."""
        vec = l2_normalize(embedding)
        if vec.size == 0:
            return
        with self._lock:
            if self._unrec_matrix.size == 0:
                self._unrec_matrix = vec.reshape(1, -1).astype(np.float32)
            elif self._unrec_matrix.shape[1] == vec.shape[0]:
                self._unrec_matrix = np.vstack([self._unrec_matrix, vec.reshape(1, -1)]).astype(
                    np.float32
                )
            else:
                return
            self._unrec_meta.append({"id": unrec_id, "image_path": image_path})

    def load_known_embeddings_direct(self, items: list[dict[str, Any]]) -> None:
        """Directly populate known cache (useful in unit tests without MongoDB)."""
        vecs: list[np.ndarray] = []
        meta: list[dict[str, Any]] = []
        for row in items:
            vec = l2_normalize(row["vector"])
            if vec.size > 0:
                vecs.append(vec)
                meta.append(
                    {
                        "person_id": row["person_id"],
                        "name": row["name"],
                        "designation": row.get("designation", ""),
                        "employee_id": row.get("employee_id", ""),
                    }
                )
        with self._lock:
            self._known_matrix = (
                np.vstack(vecs).astype(np.float32) if vecs else np.empty((0, 0), dtype=np.float32)
            )
            self._known_meta = meta

    def match_embedding(
        self, embedding: np.ndarray | list[float], threshold: float | None = None
    ) -> tuple[dict[str, Any] | None, float]:
        """Match an embedding against cached recognized persons via cosine similarity."""
        thresh = self.recognition_threshold if threshold is None else float(threshold)
        vec = l2_normalize(embedding)
        if vec.size == 0:
            return None, 0.0

        with self._lock:
            if self._known_matrix.size == 0 or self._known_matrix.shape[1] != vec.shape[0]:
                return None, 0.0
            scores = self._known_matrix @ vec
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            if best_score >= thresh:
                return dict(self._known_meta[best_idx]), best_score
            return None, best_score

    def match_unrecognized(
        self, embedding: np.ndarray | list[float], threshold: float | None = None
    ) -> tuple[dict[str, Any] | None, float]:
        """Match an embedding against cached unrecognized faces for de-duplication."""
        thresh = self.unrecognized_threshold if threshold is None else float(threshold)
        vec = l2_normalize(embedding)
        if vec.size == 0:
            return None, 0.0

        with self._lock:
            if self._unrec_matrix.size == 0 or self._unrec_matrix.shape[1] != vec.shape[0]:
                return None, 0.0
            scores = self._unrec_matrix @ vec
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])
            if best_score >= thresh:
                return dict(self._unrec_meta[best_idx]), best_score
            return None, best_score
