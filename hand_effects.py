"""Hand Effects — Real-time webcam hand tracking and visual effects app."""

from __future__ import annotations

import argparse
import os
import time

import cv2

from effects import EffectManager
from gestures import GestureAnalyzer
from hud import draw_bottom_hud, draw_hand_labels
from tracker import HandTracker, draw_hand_skeleton

WIN_NAME = "Hand Effects"


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture | None:
    """Open a webcam capture device using DirectShow first on Windows."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap
        cap.release()
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hand Effects — Real-time webcam hand tracking VFX"
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirror flip",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Start with HUD and hand skeleton hidden",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mirrored = not args.no_mirror
    show_hud = not args.no_hud
    camera_idx = args.camera

    cap = open_camera(camera_idx, args.width, args.height)
    if cap is None:
        print(f"[ERROR] Tidak bisa membuka kamera index {camera_idx}.")
        return 1

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    window_scale = 1.0
    is_fullscreen = False
    base_w, base_h = args.width, args.height
    cv2.resizeWindow(WIN_NAME, base_w, base_h)

    analyzer = GestureAnalyzer(smoothing=True)
    effects = EffectManager()

    toast_msg: str | None = f"Kamera #{camera_idx} aktif"
    toast_until = time.perf_counter() + 1.8
    prev_t = time.perf_counter()
    fps_smooth = 30.0

    tracker: HandTracker | None = None
    try:
        tracker = HandTracker(max_hands=2)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            if mirrored:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(0.001, min(0.1, now - prev_t))
            prev_t = now
            fps_smooth = fps_smooth * 0.88 + (1.0 / dt) * 0.12

            fh, fw = frame.shape[:2]
            ui_scale = max(0.7, min(1.5, fw / 1100.0))

            hands = tracker.detect(frame, mirrored=mirrored)
            analysis = analyzer.analyze(hands, fw, fh)
            output = effects.update_and_render(frame, analysis, dt)

            if show_hud:
                for state in analysis.hand_states:
                    draw_hand_skeleton(output, state.hand, ui_scale=ui_scale)
                draw_hand_labels(output, analysis.hand_states, ui_scale=ui_scale)
                active_toast = toast_msg if now < toast_until else None
                draw_bottom_hud(output, ui_scale=ui_scale, fps=fps_smooth, status_toast=active_toast)

            cv2.imshow(WIN_NAME, output)

            # Exit if window closed via 'X' button
            if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WIN_NAME, cv2.WND_PROP_FULLSCREEN, mode)
                if not is_fullscreen:
                    cv2.resizeWindow(
                        WIN_NAME,
                        int(base_w * window_scale),
                        int(base_h * window_scale),
                    )
                toast_msg = "Layar penuh" if is_fullscreen else "Mode jendela"
                toast_until = now + 1.5
            elif key in (ord("+"), ord("=")):
                window_scale = min(1.6, round(window_scale + 0.1, 2))
                if not is_fullscreen:
                    cv2.resizeWindow(
                        WIN_NAME,
                        int(base_w * window_scale),
                        int(base_h * window_scale),
                    )
                toast_msg = f"Ukuran {int(window_scale * 100)}%"
                toast_until = now + 1.5
            elif key in (ord("-"), ord("_")):
                window_scale = max(0.6, round(window_scale - 0.1, 2))
                if not is_fullscreen:
                    cv2.resizeWindow(
                        WIN_NAME,
                        int(base_w * window_scale),
                        int(base_h * window_scale),
                    )
                toast_msg = f"Ukuran {int(window_scale * 100)}%"
                toast_until = now + 1.5
            elif key in (ord("h"), ord("H")):
                show_hud = not show_hud
                toast_msg = "HUD aktif" if show_hud else "HUD disembunyikan"
                toast_until = now + 1.5
            elif key in (ord("c"), ord("C")):
                switched = False
                for offset in range(1, 4):
                    candidate = (camera_idx + offset) % 4
                    new_cap = open_camera(candidate, args.width, args.height)
                    if new_cap is not None:
                        cap.release()
                        cap = new_cap
                        camera_idx = candidate
                        switched = True
                        toast_msg = f"Kamera #{camera_idx}"
                        toast_until = now + 1.5
                        break
                if not switched:
                    toast_msg = f"Hanya Kamera #{camera_idx} tersedia"
                    toast_until = now + 1.5
    finally:
        if cap is not None:
            cap.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
