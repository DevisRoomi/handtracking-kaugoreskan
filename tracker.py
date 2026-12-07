"""MediaPipe Tasks API hand tracker and skeleton renderer."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
FINGERTIP_INDICES: frozenset[int] = frozenset({4, 8, 12, 16, 20})


@dataclass(frozen=True)
class Landmark:
    """Normalized 3D hand landmark coordinate."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class TrackedHand:
    """Single detected hand with normalized and pixel-space landmarks."""

    side_id: str
    landmarks: list[Landmark]
    pixel_points: list[tuple[int, int]]
    palm_scale: float
    score: float


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Hand Effects] Mengunduh model MediaPipe (~7.8 MB) ke {path} ...")
    tmp_path = path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(MODEL_URL, tmp_path)
    if not tmp_path.exists() or tmp_path.stat().st_size <= 1_000_000:
        raise RuntimeError(f"Failed to download valid MediaPipe model from {MODEL_URL}")
    tmp_path.replace(path)
    print("[Hand Effects] Model siap.")
    return path


def _map_side_id(category_name: str, mirrored: bool) -> str:
    """Map MediaPipe handedness label to Indonesian 'Kiri'/'Kanan'."""
    is_right_label = category_name.lower() == "right"
    if mirrored:
        # Horizontal mirror flips anatomical left/right in camera space.
        return "Kiri" if is_right_label else "Kanan"
    return "Kanan" if is_right_label else "Kiri"


class HandTracker:
    """Wrapper around MediaPipe Tasks HandLandmarker in VIDEO running mode."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        max_hands: int = 2,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        resolved_model = ensure_model_file(Path(model_path))
        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def detect(self, frame_bgr: np.ndarray, mirrored: bool = True) -> list[TrackedHand]:
        """Detect up to max_hands in a BGR frame and return TrackedHand objects."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts

        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.hand_landmarks:
            return []

        hands: list[TrackedHand] = []
        handedness_list = result.handedness or []
        for idx, raw_lms in enumerate(result.hand_landmarks):
            lms = [Landmark(float(p.x), float(p.y), float(p.z)) for p in raw_lms]
            pixel_points = [(int(p.x * w), int(p.y * h)) for p in lms]
            palm_scale = max(math.hypot(lms[0].x - lms[9].x, lms[0].y - lms[9].y), 1e-4)

            category_name = "Right"
            score = 1.0
            if idx < len(handedness_list) and handedness_list[idx]:
                cat = handedness_list[idx][0]
                category_name = cat.category_name or "Right"
                score = float(cat.score)

            side_id = _map_side_id(category_name, mirrored=mirrored)
            hands.append(
                TrackedHand(
                    side_id=side_id,
                    landmarks=lms,
                    pixel_points=pixel_points,
                    palm_scale=palm_scale,
                    score=score,
                )
            )

        hands.sort(key=lambda hand: hand.landmarks[0].x)
        return hands

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_hand_skeleton(frame: np.ndarray, hand: TrackedHand, ui_scale: float = 1.0) -> None:
    """Draw a high-contrast anti-aliased hand skeleton with red joint dots."""
    pts = hand.pixel_points
    if len(pts) < 21:
        return

    line_thick = max(1, round(2.0 * ui_scale))
    shadow_thick = line_thick + max(2, round(2.0 * ui_scale))
    joint_radius = max(3, round(4.0 * ui_scale))
    tip_ring_radius = joint_radius + max(1, round(2.0 * ui_scale))

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (25, 25, 30), shadow_thick, cv2.LINE_AA)
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (245, 245, 250), line_thick, cv2.LINE_AA)

    for idx, pt in enumerate(pts):
        if idx in FINGERTIP_INDICES:
            cv2.circle(frame, pt, tip_ring_radius, (250, 250, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, joint_radius, (45, 45, 255), -1, cv2.LINE_AA)
