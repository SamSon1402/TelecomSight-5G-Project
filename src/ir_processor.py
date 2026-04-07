"""Infrared thermal image processor.

Simulates IR processing by applying thermal colormaps and detecting
temperature anomalies (hotspots) that may indicate electrical faults,
overheating components, or insulation breakdown.
"""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np


@dataclass
class ThermalHotspot:
    """A detected thermal anomaly."""

    center: Tuple[int, int]
    radius: int
    temperature: float         # estimated temperature in °C
    bbox: List[float]          # [x1, y1, x2, y2]
    severity: str              # "normal", "elevated", "critical"

    def __repr__(self) -> str:
        return f"Hotspot({self.temperature:.1f}°C, {self.severity})"


# OpenCV colormap constants
COLORMAP_OPTIONS = {
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "hot": cv2.COLORMAP_HOT,
    "turbo": cv2.COLORMAP_TURBO,
}


class IRProcessor:
    """Processes frames to simulate infrared thermal imaging.

    In production, this would ingest actual IR camera frames (e.g.,
    FLIR Lepton). For demo purposes, it converts RGB to a simulated
    thermal representation and detects bright regions as hotspots.
    """

    def __init__(
        self,
        colormap: str = "jet",
        temp_range: Tuple[float, float] = (15.0, 55.0),
        hotspot_thresh: float = 40.0,
        min_hotspot_area: int = 200,
    ):
        self.colormap = COLORMAP_OPTIONS.get(colormap, cv2.COLORMAP_JET)
        self.temp_min, self.temp_max = temp_range
        self.hotspot_thresh = hotspot_thresh
        self.min_hotspot_area = min_hotspot_area
        self._hotspot_history: List[ThermalHotspot] = []

    def apply_thermal_view(self, frame: np.ndarray) -> np.ndarray:
        """Convert an RGB frame to simulated thermal colormap.

        Args:
            frame: BGR input frame.

        Returns:
            Thermal-colorized frame (same shape).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Enhance contrast for thermal simulation
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Apply thermal colormap
        thermal = cv2.applyColorMap(enhanced, self.colormap)

        return thermal

    def detect_hotspots(self, frame: np.ndarray) -> List[ThermalHotspot]:
        """Detect thermal hotspots (bright regions) in a frame.

        Args:
            frame: BGR input frame.

        Returns:
            List of ThermalHotspot objects.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Simulate temperature: map pixel intensity to temp range
        temp_map = (gray.astype(np.float32) / 255.0) * (
            self.temp_max - self.temp_min
        ) + self.temp_min

        # Threshold for hotspots
        hotspot_mask = (temp_map >= self.hotspot_thresh).astype(np.uint8) * 255

        # Clean up with morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hotspot_mask = cv2.morphologyEx(hotspot_mask, cv2.MORPH_OPEN, kernel)
        hotspot_mask = cv2.morphologyEx(hotspot_mask, cv2.MORPH_CLOSE, kernel)

        # Find contours
        contours, _ = cv2.findContours(
            hotspot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        hotspots: List[ThermalHotspot] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_hotspot_area:
                continue

            # Bounding circle and box
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            x, y, bw, bh = cv2.boundingRect(contour)

            # Estimate temperature from region
            mask_roi = hotspot_mask[y : y + bh, x : x + bw]
            temp_roi = temp_map[y : y + bh, x : x + bw]
            if mask_roi.sum() > 0:
                mean_temp = float(np.mean(temp_roi[mask_roi > 0]))
            else:
                mean_temp = self.hotspot_thresh

            # Classify severity
            if mean_temp >= self.temp_max * 0.85:
                severity = "critical"
            elif mean_temp >= self.hotspot_thresh:
                severity = "elevated"
            else:
                severity = "normal"

            hotspot = ThermalHotspot(
                center=(int(cx), int(cy)),
                radius=int(radius),
                temperature=mean_temp,
                bbox=[float(x), float(y), float(x + bw), float(y + bh)],
                severity=severity,
            )
            hotspots.append(hotspot)

        self._hotspot_history.extend(hotspots)
        return hotspots

    def draw_hotspots(
        self, frame: np.ndarray, hotspots: List[ThermalHotspot]
    ) -> np.ndarray:
        """Draw hotspot markers on a frame."""
        for hs in hotspots:
            color = {
                "critical": (0, 0, 255),
                "elevated": (0, 165, 255),
                "normal": (0, 255, 0),
            }.get(hs.severity, (200, 200, 200))

            # Circle
            cv2.circle(frame, hs.center, hs.radius, color, 2)
            cv2.circle(frame, hs.center, 3, color, -1)

            # Temperature label
            label = f"{hs.temperature:.1f}C"
            cv2.putText(
                frame, label,
                (hs.center[0] - 20, hs.center[1] - hs.radius - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1,
            )

        return frame

    @property
    def total_hotspots(self) -> int:
        return len(self._hotspot_history)

    def reset(self) -> None:
        self._hotspot_history.clear()
