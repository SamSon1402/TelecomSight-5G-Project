"""Inspection HUD — orbit progress, defect counts, telemetry."""

import time
from typing import List
import cv2
import numpy as np

from .detector import Defect
from .orbit_planner import OrbitState


class InspectionHUD:
    """Renders a heads-up display for the tower inspection feed."""

    def __init__(self):
        self._frame_times: List[float] = []
        self._start_time: float = time.time()

    def draw(
        self,
        frame: np.ndarray,
        orbit: OrbitState,
        defects_total: int = 0,
        critical_total: int = 0,
        inference_ms: float = 0.0,
        zones_scanned: int = 0,
        zones_total: int = 12,
        mode: str = "RGB",
    ) -> np.ndarray:
        """Draw inspection HUD on frame."""
        h, w = frame.shape[:2]
        now = time.time()

        # FPS
        self._frame_times.append(now)
        self._frame_times = [t for t in self._frame_times if now - t < 1.0]
        fps = len(self._frame_times)

        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.42

        # --- Top bar ---
        bar_h = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        y_text = 20
        items = [
            (f"ORBIT: {orbit.position_label}", (200, 130, 50)),
            (f"DIST: {orbit.radius_m:.1f}m", (150, 180, 200)),
            (f"ALT: {orbit.altitude_m:.0f}m", (150, 180, 200)),
            (f"MODE: {mode}", (100, 220, 200) if mode == "RGB" else (50, 100, 255)),
            (f"FPS: {fps}", (0, 220, 200)),
            (f"INF: {inference_ms:.0f}ms", (200, 200, 0)),
        ]

        x = 170  # leave room for zone map
        for text, color in items:
            cv2.putText(frame, text, (x, y_text), font, fs, color, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text, font, fs, 1)
            x += tw + 18

        # --- Bottom bar ---
        bot_y = h - 35
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, bot_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)

        bot_items = [
            (f"DEFECTS: {defects_total}", (11, 158, 245)),
            (f"CRITICAL: {critical_total}", (68, 68, 239)),
            (f"ZONES: {zones_scanned}/{zones_total}", (94, 197, 34)),
            (f"COVERAGE: {orbit.coverage_label}", (180, 120, 255)),
        ]

        x = 170
        for text, color in bot_items:
            cv2.putText(frame, text, (x, h - 12), font, fs, color, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text, font, fs, 1)
            x += tw + 24

        # --- Orbit progress arc (bottom right) ---
        arc_center = (w - 50, h - 50)
        arc_r = 30
        cv2.ellipse(frame, arc_center, (arc_r, arc_r), -90, 0, 360, (40, 50, 60), 2)
        end_angle = int((orbit.angle / 360.0) * 360)
        cv2.ellipse(frame, arc_center, (arc_r, arc_r), -90, 0, end_angle, (94, 197, 34), 3)
        cv2.putText(
            frame, f"{orbit.coverage_pct:.0f}%", (arc_center[0] - 15, arc_center[1] + 5),
            font, 0.35, (200, 220, 240), 1,
        )

        return frame

    def reset(self) -> None:
        self._frame_times.clear()
        self._start_time = time.time()
