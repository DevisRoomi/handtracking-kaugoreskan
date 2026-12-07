"""Scale-invariant hand gesture classification and temporal smoothing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from tracker import Landmark, TrackedHand

FINGER_NAMES: tuple[str, ...] = (
    "Jempol",
    "Telunjuk",
    "Tengah",
    "Manis",
    "Kelingking",
)


@dataclass(frozen=True)
class HandGestureState:
    """Per-hand finger state and classified gesture."""

    hand: TrackedHand
    fingers_up: list[bool]
    finger_count: int
    active_finger_names: list[str]
    gesture: str | None


@dataclass(frozen=True)
class FrameGestureAnalysis:
    """Aggregated gesture analysis for all hands in a single frame."""

    hand_states: list[HandGestureState]
    rain_active: bool
    disco_active: bool
    love_one_hand_points: list[tuple[float, float]]
    love_two_hand_center: tuple[float, float] | None


def dist_2d(a: Landmark, b: Landmark) -> float:
    """Euclidean distance between two normalized landmarks in XY plane."""
    return math.hypot(a.x - b.x, a.y - b.y)


def compute_palm_scale(lm: Sequence[Landmark]) -> float:
    """Reference palm size (wrist 0 to middle MCP 9) for scale invariance."""
    return max(dist_2d(lm[0], lm[9]), 1e-4)


def detect_fingers_up(lm: Sequence[Landmark]) -> list[bool]:
    """Return [thumb, index, middle, ring, pinky] extension flags."""
    palm = compute_palm_scale(lm)

    thumb_up = (
        dist_2d(lm[4], lm[17]) > dist_2d(lm[3], lm[17]) * 1.08
        and dist_2d(lm[4], lm[5]) > 0.35 * palm
    )

    fingers = [thumb_up]
    for mcp_idx, pip_idx, tip_idx in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        is_up = (
            dist_2d(lm[tip_idx], lm[0]) > dist_2d(lm[pip_idx], lm[0]) * 1.12
            and dist_2d(lm[tip_idx], lm[mcp_idx]) > dist_2d(lm[pip_idx], lm[mcp_idx]) * 1.18
        )
        fingers.append(is_up)
    return fingers


def is_thumb_down(
    lm: Sequence[Landmark],
    up: Sequence[bool],
    palm_scale: float | None = None,
) -> bool:
    """Detect 'Jempol bawah' (thumbs down) gesture."""
    palm = palm_scale if palm_scale is not None else compute_palm_scale(lm)
    if up[1] or up[2] or up[3] or up[4]:
        return False

    thumb_descending = lm[4].y > lm[3].y > lm[2].y
    drop = lm[4].y - lm[2].y
    dx = abs(lm[4].x - lm[2].x)
    return (
        thumb_descending
        and drop > 0.30 * palm
        and drop > dx * 0.90
        and lm[4].y > lm[9].y + 0.12 * palm
    )


def is_rock(
    lm: Sequence[Landmark],
    up: Sequence[bool],
    palm_scale: float | None = None,
) -> bool:
    """Detect 'Metal' (rock / horns / ILY sign) gesture."""
    _ = palm_scale
    if not (up[1] and up[4] and (not up[2]) and (not up[3])):
        return False
    return lm[8].y < lm[5].y and lm[20].y < lm[17].y


def is_finger_heart(
    lm: Sequence[Landmark],
    up: Sequence[bool],
    palm_scale: float | None = None,
) -> bool:
    """Detect 1-hand Korean finger heart ('Love') gesture."""
    palm = palm_scale if palm_scale is not None else compute_palm_scale(lm)
    if is_thumb_down(lm, up, palm):
        return False

    pinch_dist = dist_2d(lm[4], lm[8])
    if pinch_dist >= 0.42 * palm:
        return False

    tips_above_wrist = (
        lm[8].y < lm[0].y - 0.18 * palm
        and lm[4].y < lm[0].y - 0.08 * palm
    )
    if not tips_above_wrist:
        return False

    knuckle_elevated = (
        lm[6].y < lm[0].y - 0.28 * palm
        or dist_2d(lm[8], lm[0]) > 0.92 * palm
    )
    if not knuckle_elevated:
        return False

    # Reject closed fists where index tip curls back down below PIP
    if dist_2d(lm[8], lm[0]) < dist_2d(lm[6], lm[0]) * 0.88:
        return False

    if up[2] or up[3]:
        return False

    return (not up[4]) or (pinch_dist < 0.30 * palm)


def detect_two_hand_love(
    hand_a: TrackedHand,
    hand_b: TrackedHand,
    frame_w: int,
    frame_h: int,
) -> tuple[float, float] | None:
    """Detect two-hand big heart ('Love 2 tangan') and return pixel center."""
    a = hand_a.landmarks
    b = hand_b.landmarks
    scale = (hand_a.palm_scale + hand_b.palm_scale) * 0.5

    if dist_2d(a[8], b[8]) >= 0.85 * scale:
        return None
    if dist_2d(a[4], b[4]) >= 0.85 * scale:
        return None
    if abs(a[0].x - b[0].x) <= 0.42 * scale:
        return None

    avg_index_y = (a[8].y + b[8].y) * 0.5
    avg_thumb_y = (a[4].y + b[4].y) * 0.5
    if avg_index_y >= avg_thumb_y - 0.15 * scale:
        return None

    cx = ((a[8].x + b[8].x + a[4].x + b[4].x) * 0.25) * frame_w
    cy = ((avg_index_y + avg_thumb_y) * 0.5) * frame_h
    return (cx, cy)


class _HysteresisLatch:
    """Debounce binary activation using separate trigger and release thresholds."""

    def __init__(self, trigger_frames: int = 2, hold_frames: int = 3) -> None:
        self._trigger_frames = max(1, trigger_frames)
        self._hold_frames = max(1, hold_frames)
        self._active = False
        self._on_streak = 0
        self._off_streak = 0

    def update(self, detected: bool) -> bool:
        if detected:
            self._off_streak = 0
            self._on_streak += 1
            if self._on_streak >= self._trigger_frames:
                self._active = True
        else:
            self._on_streak = 0
            if self._active:
                self._off_streak += 1
                if self._off_streak >= self._hold_frames:
                    self._active = False
        return self._active


class GestureAnalyzer:
    """Classifies gestures per frame with optional temporal smoothing."""

    def __init__(
        self,
        smoothing: bool = True,
        trigger_frames: int = 2,
        hold_frames: int = 3,
    ) -> None:
        self._smoothing = smoothing
        self._rain_latch = _HysteresisLatch(trigger_frames, hold_frames)
        self._disco_latch = _HysteresisLatch(trigger_frames, hold_frames)

    def analyze(
        self,
        hands: Sequence[TrackedHand],
        frame_w: int,
        frame_h: int,
    ) -> FrameGestureAnalysis:
        """Analyze tracked hands and return gestures and effect triggers."""
        two_hand_center: tuple[float, float] | None = None
        if len(hands) >= 2:
            for i in range(len(hands)):
                for j in range(i + 1, len(hands)):
                    center = detect_two_hand_love(hands[i], hands[j], frame_w, frame_h)
                    if center is not None:
                        two_hand_center = center
                        break
                if two_hand_center is not None:
                    break

        hand_states: list[HandGestureState] = []
        love_one_hand_points: list[tuple[float, float]] = []
        raw_rain = False
        raw_disco = False

        for hand in hands:
            lm = hand.landmarks
            up = detect_fingers_up(lm)
            active_names = [FINGER_NAMES[i] for i, flag in enumerate(up) if flag]

            gesture: str | None = None
            if two_hand_center is not None:
                gesture = "Love 2 tangan"
            elif is_finger_heart(lm, up, hand.palm_scale):
                gesture = "Love"
                px = ((lm[4].x + lm[8].x) * 0.5) * frame_w
                py = ((lm[4].y + lm[8].y) * 0.5) * frame_h
                love_one_hand_points.append((px, py))
            elif is_thumb_down(lm, up, hand.palm_scale):
                gesture = "Jempol bawah"
                raw_rain = True
            elif is_rock(lm, up, hand.palm_scale):
                gesture = "Metal"
                raw_disco = True

            hand_states.append(
                HandGestureState(
                    hand=hand,
                    fingers_up=up,
                    finger_count=sum(up),
                    active_finger_names=active_names,
                    gesture=gesture,
                )
            )

        if self._smoothing:
            rain_active = self._rain_latch.update(raw_rain)
            disco_active = self._disco_latch.update(raw_disco)
        else:
            rain_active = raw_rain
            disco_active = raw_disco

        return FrameGestureAnalysis(
            hand_states=hand_states,
            rain_active=rain_active,
            disco_active=disco_active,
            love_one_hand_points=love_one_hand_points,
            love_two_hand_center=two_hand_center,
        )
