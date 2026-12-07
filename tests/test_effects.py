"""Smoke, boundary, performance, and tracker integration tests."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from effects import DiscoLaserEffect, EffectManager, HeartSpamEffect, RainLightningEffect  # noqa: E402
from gestures import FrameGestureAnalysis, GestureAnalyzer  # noqa: E402
from hud import draw_bottom_hud, draw_hand_labels  # noqa: E402
from tests.test_gestures import _make_hand, _pose_open_five  # noqa: E402
from tracker import HandTracker, draw_hand_skeleton  # noqa: E402


def _base_frame(w: int = 1280, h: int = 720) -> np.ndarray:
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = (40, 44, 52)
    return frame


def test_rain_lightning_effect_renders_and_changes_pixels() -> None:
    eff = RainLightningEffect(seed=42)
    base = _base_frame()
    out = base
    for _ in range(30):
        eff.update(True, 1.0 / 30.0, 1280, 720)
        out = eff.render(base)
        assert out.shape == (720, 1280, 3)
        assert out.dtype == np.uint8
    assert not np.array_equal(out, base)


def test_heart_spam_effect_and_edge_clipping() -> None:
    eff = HeartSpamEffect(seed=7)
    base = _base_frame()
    # Include corners (0,0) and (1279,719) to ensure boundary clipping never fails
    edge_pts = [(0.0, 0.0), (1279.0, 719.0), (640.0, 360.0)]
    out = base
    for i in range(30):
        two_hand = (640.0, 360.0) if i < 15 else None
        eff.update(edge_pts, two_hand, 1.0 / 30.0)
        out = eff.render(base)
        assert out.shape == (720, 1280, 3)
        assert out.dtype == np.uint8
    assert not np.array_equal(out, base)


def test_disco_laser_effect_renders_and_changes_pixels() -> None:
    eff = DiscoLaserEffect(seed=11)
    base = _base_frame()
    out = base
    for _ in range(30):
        eff.update(True, 1.0 / 30.0)
        out = eff.render(base)
        assert out.shape == (720, 1280, 3)
        assert out.dtype == np.uint8
    assert not np.array_equal(out, base)


def test_effect_manager_performance_under_budget() -> None:
    manager = EffectManager(seed=99)
    base = _base_frame()
    hand = _make_hand(_pose_open_five(), origin=(0.92, 0.72))  # near right edge for HUD clamp check
    hand_state = GestureAnalyzer(smoothing=False).analyze([hand], 1280, 720).hand_states

    analysis = FrameGestureAnalysis(
        hand_states=hand_state,
        rain_active=True,
        disco_active=True,
        love_one_hand_points=[(320.0, 360.0)],
        love_two_hand_center=(640.0, 360.0),
    )

    # Warm up caches
    for _ in range(3):
        frame = manager.update_and_render(base, analysis, 1.0 / 30.0)
        draw_hand_skeleton(frame, hand, ui_scale=1.1)
        draw_hand_labels(frame, hand_state, ui_scale=1.1)
        draw_bottom_hud(frame, ui_scale=1.1, fps=30.0, status_toast="Test")

    t0 = time.perf_counter()
    frames = 30
    for _ in range(frames):
        frame = manager.update_and_render(base, analysis, 1.0 / 30.0)
        draw_hand_skeleton(frame, hand, ui_scale=1.1)
        draw_hand_labels(frame, hand_state, ui_scale=1.1)
        draw_bottom_hud(frame, ui_scale=1.1, fps=30.0, status_toast="Test")
        assert frame.shape == (720, 1280, 3)
        assert frame.dtype == np.uint8
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / frames
    print(f"Average combined VFX+HUD frame render time (1280x720): {avg_ms:.2f} ms")
    assert avg_ms < 25.0


def test_hand_tracker_loads_model_and_processes_consecutive_frames() -> None:
    dummy = _base_frame(640, 480)
    with HandTracker() as tracker:
        res1 = tracker.detect(dummy, mirrored=True)
        res2 = tracker.detect(dummy, mirrored=True)
    assert isinstance(res1, list)
    assert isinstance(res2, list)
