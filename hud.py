"""HUD rendering with shadowed labels, edge clamping, and semi-transparent backdrop."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from gestures import HandGestureState

LEGEND_TEXT = "Jempol bawah=Hujan+Petir | Love=Spam love | Metal=Disko+Laser"
CONTROLS_TEXT = "f=layar penuh | +/-=ukuran | c=ganti kamera | h=HUD | q=keluar"


def _put_shadowed_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    ox, oy = org
    cv2.putText(
        frame,
        text,
        (ox + 1, oy + 1),
        font,
        font_scale,
        (8, 10, 14),
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        (ox, oy),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _clamp_text_x(x: int, text_w: int, frame_w: int, margin: int) -> int:
    max_x = max(margin, frame_w - text_w - margin)
    return max(margin, min(x, max_x))


def draw_hand_labels(
    frame: np.ndarray,
    hand_states: Sequence[HandGestureState],
    ui_scale: float = 1.0,
) -> None:
    """Draw per-hand finger count, active gesture, and finger names near wrist."""
    if not hand_states:
        return

    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    margin = max(10, int(12 * ui_scale))
    bottom_guard = int(76 * ui_scale)

    header_scale = 0.62 * ui_scale
    header_thick = max(1, round(1.8 * ui_scale))
    sub_scale = 0.46 * ui_scale
    sub_thick = max(1, round(1.2 * ui_scale))

    for state in hand_states:
        wx, wy = state.hand.pixel_points[0]
        header = f"{state.hand.side_id}: {state.finger_count} jari"
        if state.gesture:
            header += f" | {state.gesture}"

        sub = ", ".join(state.active_finger_names) if state.active_finger_names else "Mengepal"

        (hw, hh), _ = cv2.getTextSize(header, font, header_scale, header_thick)
        (sw, sh), _ = cv2.getTextSize(sub, font, sub_scale, sub_thick)
        block_w = max(hw, sw)

        desired_x = int(wx - 60 * ui_scale)
        tx = _clamp_text_x(desired_x, block_w, w, margin)

        # Prefer below wrist; flip above if near bottom HUD
        ty = int(wy + 38 * ui_scale)
        if ty + sh + int(24 * ui_scale) > h - bottom_guard:
            ty = max(margin + hh, int(wy - 34 * ui_scale))

        header_color = (90, 255, 130) if state.gesture else (70, 235, 95)
        _put_shadowed_text(frame, header, (tx, ty), header_scale, header_color, header_thick)

        sub_y = min(h - bottom_guard - 6, ty + int(24 * ui_scale))
        _put_shadowed_text(frame, sub, (tx, sub_y), sub_scale, (245, 245, 250), sub_thick)


def draw_bottom_hud(
    frame: np.ndarray,
    ui_scale: float = 1.0,
    fps: float | None = None,
    status_toast: str | None = None,
) -> None:
    """Draw the bottom legend bar, keyboard hints, FPS pill, and optional toast."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    legend_scale = 0.54 * ui_scale
    legend_thick = max(1, round(1.5 * ui_scale))
    ctrl_scale = 0.44 * ui_scale
    ctrl_thick = max(1, round(1.1 * ui_scale))

    (lw, lh), _ = cv2.getTextSize(LEGEND_TEXT, font, legend_scale, legend_thick)
    (cw, ch), _ = cv2.getTextSize(CONTROLS_TEXT, font, ctrl_scale, ctrl_thick)

    pad_y = max(8, int(10 * ui_scale))
    gap_y = max(6, int(8 * ui_scale))
    bar_h = lh + ch + pad_y * 2 + gap_y + 4
    bar_y0 = max(0, h - bar_h)

    # Sleek semi-transparent dark backdrop strip
    roi = frame[bar_y0:h, 0:w]
    cv2.convertScaleAbs(roi, alpha=0.55, beta=7, dst=roi)

    legend_x = max(12, (w - lw) // 2)
    legend_y = bar_y0 + pad_y + lh
    _put_shadowed_text(frame, LEGEND_TEXT, (legend_x, legend_y), legend_scale, (255, 255, 255), legend_thick)

    ctrl_x = max(12, (w - cw) // 2)
    ctrl_y = legend_y + gap_y + ch
    _put_shadowed_text(frame, CONTROLS_TEXT, (ctrl_x, ctrl_y), ctrl_scale, (205, 210, 220), ctrl_thick)

    # Top-right FPS pill
    if fps is not None and fps > 0:
        fps_text = f"{fps:.0f} FPS"
        fps_scale = 0.48 * ui_scale
        fps_thick = max(1, round(1.3 * ui_scale))
        (fw, fh), _ = cv2.getTextSize(fps_text, font, fps_scale, fps_thick)
        px0 = max(8, w - fw - int(26 * ui_scale))
        py0 = int(12 * ui_scale)
        px1 = min(w - 8, w - int(8 * ui_scale))
        py1 = py0 + fh + int(12 * ui_scale)
        pill_roi = frame[py0:py1, px0:px1]
        if pill_roi.size > 0:
            cv2.convertScaleAbs(pill_roi, alpha=0.45, beta=10, dst=pill_roi)
        _put_shadowed_text(
            frame,
            fps_text,
            (px0 + int(9 * ui_scale), py1 - int(6 * ui_scale)),
            fps_scale,
            (135, 255, 160),
            fps_thick,
        )

    # Optional center-top status toast
    if status_toast:
        t_scale = 0.55 * ui_scale
        t_thick = max(1, round(1.5 * ui_scale))
        (tw, th), _ = cv2.getTextSize(status_toast, font, t_scale, t_thick)
        tx = max(12, (w - tw) // 2)
        ty = int(34 * ui_scale)
        box_x0 = max(4, tx - int(14 * ui_scale))
        box_y0 = max(4, ty - th - int(8 * ui_scale))
        box_x1 = min(w - 4, tx + tw + int(14 * ui_scale))
        box_y1 = min(h - 4, ty + int(8 * ui_scale))
        toast_roi = frame[box_y0:box_y1, box_x0:box_x1]
        if toast_roi.size > 0:
            cv2.convertScaleAbs(toast_roi, alpha=0.35, beta=14, dst=toast_roi)
        _put_shadowed_text(frame, status_toast, (tx, ty), t_scale, (255, 240, 175), t_thick)
