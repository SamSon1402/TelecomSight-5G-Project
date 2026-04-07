"""Visualization engine for tower inspection overlays."""

from typing import Dict, List, Tuple
import cv2
import numpy as np

from .detector import Defect
from .zone_mapper import TowerZone


# Default BGR colors
DEFAULT_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Corrosion": (11, 158, 245),
    "Crack": (68, 68, 239),
    "Loose Component": (180, 63, 244),
    "Missing Part": (68, 68, 239),
    "Cable Damage": (11, 158, 245),
    "OK": (94, 197, 34),
}

SEVERITY_COLORS: Dict[str, Tuple[int, int, int]] = {
    "critical": (68, 68, 239),
    "warning": (11, 158, 245),
    "minor": (245, 206, 11),
    "ok": (94, 197, 34),
}


class InspectionVisualizer:
    """Renders defect bounding boxes and zone map onto inspection frames."""

    def __init__(
        self,
        colors: Dict[str, Tuple[int, int, int]] = None,
        bbox_thickness: int = 2,
        font_scale: float = 0.55,
        show_zone_map: bool = True,
        zone_map_width: int = 160,
    ):
        self.colors = colors or DEFAULT_COLORS
        self.bbox_thickness = bbox_thickness
        self.font_scale = font_scale
        self.show_zone_map = show_zone_map
        self.zone_map_width = zone_map_width

    def draw(
        self,
        frame: np.ndarray,
        defects: List[Defect],
        zones: List[TowerZone] = None,
    ) -> np.ndarray:
        """Draw all inspection overlays onto a frame.

        Args:
            frame: BGR image (modified in-place).
            defects: List of Defect objects to draw.
            zones: Optional list of TowerZone for zone map overlay.

        Returns:
            Annotated frame.
        """
        for defect in defects:
            self._draw_defect_box(frame, defect)

        if self.show_zone_map and zones:
            self._draw_zone_map(frame, zones)

        return frame

    def _draw_defect_box(self, frame: np.ndarray, defect: Defect) -> None:
        """Draw a single defect bounding box with label."""
        x1, y1, x2, y2 = [int(v) for v in defect.bbox]
        color = self.colors.get(defect.defect_type, (200, 200, 200))

        # Filled semi-transparent box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

        # Border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.bbox_thickness)

        # Pulsing corners for critical defects
        if defect.severity == "critical":
            cl = min(20, int((x2 - x1) * 0.3))
            t = self.bbox_thickness + 2
            for (px, py) in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                dx = cl if px == x1 else -cl
                dy = cl if py == y1 else -cl
                cv2.line(frame, (px, py), (px + dx, py), (0, 0, 255), t)
                cv2.line(frame, (px, py), (px, py + dy), (0, 0, 255), t)

        # Label
        sev_icon = {"critical": "🔴", "warning": "🟡", "minor": "🟠", "ok": "🟢"}.get(defect.severity, "")
        label = f"{defect.defect_type} {defect.confidence:.0%}"
        zone_label = f" [{defect.zone_name}]" if defect.zone_name else ""

        (tw, th), _ = cv2.getTextSize(
            label + zone_label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
        )
        label_y = max(y1 - 8, th + 6)

        # Label background
        cv2.rectangle(
            frame, (x1, label_y - th - 6), (x1 + tw + 10, label_y + 2),
            color, -1,
        )
        cv2.putText(
            frame, label + zone_label, (x1 + 4, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, (255, 255, 255), 1,
        )

    def _draw_zone_map(
        self, frame: np.ndarray, zones: List[TowerZone]
    ) -> None:
        """Draw a vertical zone map on the left side of the frame."""
        h, w = frame.shape[:2]
        zw = self.zone_map_width
        n = len(zones)
        cell_h = h // n

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (zw, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(
            frame, "ZONE MAP", (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 170, 200), 1,
        )

        for i, zone in enumerate(zones):
            y_top = 24 + i * cell_h
            y_bot = y_top + cell_h - 2

            # Zone cell background
            status_color = {
                "pending": (40, 45, 55),
                "scanning": (100, 60, 20),
                "ok": (20, 60, 30),
                "issue": (40, 25, 60),
            }.get(zone.status, (40, 45, 55))

            cv2.rectangle(frame, (4, y_top), (zw - 4, y_bot), status_color, -1)

            # Border color by status
            border_color = {
                "pending": (60, 70, 80),
                "scanning": (200, 130, 50),
                "ok": (94, 197, 34),
                "issue": (68, 68, 239),
            }.get(zone.status, (60, 70, 80))
            cv2.rectangle(frame, (4, y_top), (zw - 4, y_bot), border_color, 1)

            # Zone name
            short_name = zone.name[:12]
            cv2.putText(
                frame, short_name, (10, y_top + cell_h // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 210, 220), 1,
            )

            # Status indicator on right
            icon_text = {"pending": "-", "scanning": "...", "ok": "OK", "issue": "!!"}.get(zone.status, "-")
            icon_color = border_color
            cv2.putText(
                frame, icon_text, (zw - 28, y_top + cell_h // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, icon_color, 1,
            )
