"""Unit tests for scale-invariant hand gesture classification."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gestures import (  # noqa: E402
    FINGER_NAMES,
    GestureAnalyzer,
    detect_fingers_up,
    detect_two_hand_love,
    is_finger_heart,
    is_rock,
    is_thumb_down,
)
from tracker import Landmark, TrackedHand  # noqa: E402


def _make_hand(
    points: dict[int, tuple[float, float]],
    side_id: str = "Kiri",
    origin: tuple[float, float] = (0.5, 0.7),
    scale: float = 0.22,
    w: int = 1280,
    h: int = 720,
) -> TrackedHand:
    """Build a TrackedHand from normalized palm-relative offsets."""
    ox, oy = origin
    lms: list[Landmark] = []
    for idx in range(21):
        dx, dy = points[idx]
        lms.append(Landmark(ox + dx * scale, oy + dy * scale, 0.0))
    px = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
    palm = max(math.hypot(lms[0].x - lms[9].x, lms[0].y - lms[9].y), 1e-4)
    return TrackedHand(
        side_id=side_id,
        landmarks=lms,
        pixel_points=px,
        palm_scale=palm,
        score=0.98,
    )


def _pose_open_five() -> dict[int, tuple[float, float]]:
    return {
        0: (0.0, 0.0),
        1: (-0.28, -0.22),
        2: (-0.48, -0.45),
        3: (-0.68, -0.65),
        4: (-0.88, -0.82),
        5: (-0.28, -0.88),
        6: (-0.30, -1.28),
        7: (-0.31, -1.56),
        8: (-0.32, -1.82),
        9: (-0.02, -1.00),
        10: (-0.02, -1.45),
        11: (-0.02, -1.78),
        12: (-0.02, -2.05),
        13: (0.24, -0.92),
        14: (0.26, -1.34),
        15: (0.27, -1.64),
        16: (0.28, -1.88),
        17: (0.46, -0.76),
        18: (0.50, -1.10),
        19: (0.53, -1.34),
        20: (0.56, -1.55),
    }


def _pose_closed_fist() -> dict[int, tuple[float, float]]:
    return {
        0: (0.0, 0.0),
        1: (-0.25, -0.22),
        2: (-0.36, -0.46),
        3: (-0.20, -0.62),
        4: (-0.02, -0.66),
        5: (-0.24, -0.82),
        6: (-0.22, -0.96),
        7: (-0.20, -0.76),
        8: (-0.18, -0.58),
        9: (0.0, -0.88),
        10: (0.0, -1.02),
        11: (0.0, -0.80),
        12: (0.0, -0.60),
        13: (0.22, -0.82),
        14: (0.22, -0.96),
        15: (0.20, -0.76),
        16: (0.18, -0.56),
        17: (0.42, -0.70),
        18: (0.40, -0.84),
        19: (0.36, -0.68),
        20: (0.32, -0.52),
    }


def _pose_thumb_down() -> dict[int, tuple[float, float]]:
    return {
        0: (0.0, 0.0),
        1: (0.02, 0.25),
        2: (0.04, 0.50),
        3: (0.06, 0.88),
        4: (0.08, 1.26),
        5: (0.32, -0.18),
        6: (0.55, -0.20),
        7: (0.42, -0.06),
        8: (0.28, -0.02),
        9: (0.34, 0.08),
        10: (0.56, 0.08),
        11: (0.44, 0.20),
        12: (0.30, 0.20),
        13: (0.34, 0.34),
        14: (0.54, 0.34),
        15: (0.42, 0.44),
        16: (0.28, 0.44),
        17: (0.32, 0.56),
        18: (0.50, 0.56),
        19: (0.40, 0.64),
        20: (0.26, 0.62),
    }


def _pose_finger_heart() -> dict[int, tuple[float, float]]:
    return {
        0: (0.0, 0.0),
        1: (-0.22, -0.30),
        2: (-0.34, -0.62),
        3: (-0.28, -0.98),
        4: (-0.18, -1.28),
        5: (-0.26, -0.86),
        6: (-0.25, -1.24),
        7: (-0.22, -1.36),
        8: (-0.14, -1.32),
        9: (0.02, -0.88),
        10: (0.04, -1.00),
        11: (0.04, -0.78),
        12: (0.02, -0.58),
        13: (0.22, -0.82),
        14: (0.22, -0.94),
        15: (0.20, -0.74),
        16: (0.18, -0.54),
        17: (0.40, -0.70),
        18: (0.38, -0.82),
        19: (0.34, -0.66),
        20: (0.30, -0.50),
    }


def _pose_metal(with_thumb: bool) -> dict[int, tuple[float, float]]:
    pose = _pose_closed_fist()
    # Raise index & pinky
    pose[5] = (-0.28, -0.88)
    pose[6] = (-0.30, -1.30)
    pose[7] = (-0.31, -1.60)
    pose[8] = (-0.32, -1.86)
    pose[17] = (0.46, -0.76)
    pose[18] = (0.50, -1.14)
    pose[19] = (0.53, -1.40)
    pose[20] = (0.56, -1.64)
    if with_thumb:
        pose[2] = (-0.48, -0.45)
        pose[3] = (-0.68, -0.65)
        pose[4] = (-0.88, -0.82)
    return pose


def _pose_two_hand_love_pair(scale: float = 0.22) -> tuple[TrackedHand, TrackedHand]:
    left_pts = {
        0: (-0.95, 0.25),
        1: (-0.62, 0.20),
        2: (-0.42, 0.10),
        3: (-0.24, 0.02),
        4: (-0.08, -0.05),
        5: (-0.68, -0.55),
        6: (-0.52, -0.92),
        7: (-0.28, -1.04),
        8: (-0.06, -0.86),
        9: (-0.60, -0.42),
        10: (-0.48, -0.52),
        11: (-0.36, -0.38),
        12: (-0.30, -0.24),
        13: (-0.54, -0.28),
        14: (-0.42, -0.36),
        15: (-0.32, -0.24),
        16: (-0.28, -0.14),
        17: (-0.52, -0.14),
        18: (-0.42, -0.22),
        19: (-0.34, -0.12),
        20: (-0.30, -0.04),
    }
    right_pts = {idx: (-x, y) for idx, (x, y) in left_pts.items()}
    # Ensure palm scale (0 -> 9) is well-defined
    return (
        _make_hand(left_pts, side_id="Kiri", origin=(0.5, 0.6), scale=scale),
        _make_hand(right_pts, side_id="Kanan", origin=(0.5, 0.6), scale=scale),
    )


@pytest.mark.parametrize("scale", [0.12, 0.22, 0.35])
def test_open_five_and_closed_fist_scale_invariant(scale: float) -> None:
    open_hand = _make_hand(_pose_open_five(), scale=scale)
    up_open = detect_fingers_up(open_hand.landmarks)
    assert up_open == [True, True, True, True, True]
    assert not is_thumb_down(open_hand.landmarks, up_open, open_hand.palm_scale)
    assert not is_rock(open_hand.landmarks, up_open, open_hand.palm_scale)
    assert not is_finger_heart(open_hand.landmarks, up_open, open_hand.palm_scale)

    analyzer = GestureAnalyzer(smoothing=False)
    res_open = analyzer.analyze([open_hand], 1280, 720)
    assert res_open.hand_states[0].finger_count == 5
    assert res_open.hand_states[0].active_finger_names == list(FINGER_NAMES)
    assert res_open.hand_states[0].gesture is None

    fist = _make_hand(_pose_closed_fist(), scale=scale)
    up_fist = detect_fingers_up(fist.landmarks)
    assert up_fist == [False, False, False, False, False]
    res_fist = analyzer.analyze([fist], 1280, 720)
    assert res_fist.hand_states[0].finger_count == 0
    assert res_fist.hand_states[0].gesture is None


@pytest.mark.parametrize("scale", [0.12, 0.22, 0.35])
def test_thumb_down_detection(scale: float) -> None:
    hand = _make_hand(_pose_thumb_down(), origin=(0.45, 0.45), scale=scale)
    up = detect_fingers_up(hand.landmarks)
    assert is_thumb_down(hand.landmarks, up, hand.palm_scale)
    assert not is_rock(hand.landmarks, up, hand.palm_scale)
    assert not is_finger_heart(hand.landmarks, up, hand.palm_scale)

    res = GestureAnalyzer(smoothing=False).analyze([hand], 1280, 720)
    assert res.rain_active is True
    assert res.disco_active is False
    assert res.hand_states[0].gesture == "Jempol bawah"


@pytest.mark.parametrize("scale", [0.12, 0.22, 0.35])
def test_finger_heart_detection(scale: float) -> None:
    hand = _make_hand(_pose_finger_heart(), scale=scale)
    up = detect_fingers_up(hand.landmarks)
    assert is_finger_heart(hand.landmarks, up, hand.palm_scale)
    assert not is_thumb_down(hand.landmarks, up, hand.palm_scale)
    assert not is_rock(hand.landmarks, up, hand.palm_scale)

    res = GestureAnalyzer(smoothing=False).analyze([hand], 1280, 720)
    assert res.hand_states[0].gesture == "Love"
    assert len(res.love_one_hand_points) == 1
    assert res.love_two_hand_center is None


@pytest.mark.parametrize("with_thumb", [False, True])
def test_metal_rock_two_and_three_fingers(with_thumb: bool) -> None:
    hand = _make_hand(_pose_metal(with_thumb=with_thumb))
    up = detect_fingers_up(hand.landmarks)
    assert is_rock(hand.landmarks, up, hand.palm_scale)
    assert not is_thumb_down(hand.landmarks, up, hand.palm_scale)

    res = GestureAnalyzer(smoothing=False).analyze([hand], 1280, 720)
    assert res.disco_active is True
    assert res.rain_active is False
    assert res.hand_states[0].gesture == "Metal"
    assert res.hand_states[0].finger_count == (3 if with_thumb else 2)


@pytest.mark.parametrize("scale", [0.12, 0.22, 0.35])
def test_two_hand_love_priority(scale: float) -> None:
    left, right = _pose_two_hand_love_pair(scale=scale)
    center = detect_two_hand_love(left, right, 1280, 720)
    assert center is not None
    assert 500 < center[0] < 780
    assert 200 < center[1] < 500

    res = GestureAnalyzer(smoothing=False).analyze([left, right], 1280, 720)
    assert res.love_two_hand_center is not None
    assert all(st.gesture == "Love 2 tangan" for st in res.hand_states)
    assert res.love_one_hand_points == []


def test_temporal_debounce_filters_glitch_and_holds_drop() -> None:
    analyzer = GestureAnalyzer(smoothing=True, trigger_frames=2, hold_frames=3)
    rain_hand = _make_hand(_pose_thumb_down(), origin=(0.45, 0.45))
    neutral_hand = _make_hand(_pose_open_five())

    # Single noisy rain frame should not trigger yet
    assert analyzer.analyze([rain_hand], 1280, 720).rain_active is False
    # Reset back to neutral
    assert analyzer.analyze([neutral_hand], 1280, 720).rain_active is False

    # Two consecutive rain frames activate it
    assert analyzer.analyze([rain_hand], 1280, 720).rain_active is False
    assert analyzer.analyze([rain_hand], 1280, 720).rain_active is True

    # Single-frame drop stays active during hold window (< 3 frames)
    assert analyzer.analyze([neutral_hand], 1280, 720).rain_active is True
    assert analyzer.analyze([neutral_hand], 1280, 720).rain_active is True
    # Third consecutive neutral frame turns it off
    assert analyzer.analyze([neutral_hand], 1280, 720).rain_active is False
