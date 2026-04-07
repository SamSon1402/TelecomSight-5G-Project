"""Secondary defect classifier with severity scoring.

After the detector finds a region of interest, the classifier refines
the defect type and assigns a severity score based on visual features
like area coverage, edge density, and color deviation.
"""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np

from .detector import Defect


@dataclass
class SeverityScore:
    """Detailed severity analysis for a defect."""

    overall: float           # 0.0 → 1.0 (1.0 = most severe)
    area_ratio: float        # defect area / zone area
    edge_density: float      # edge pixel density inside defect region
    color_deviation: float   # how far defect color is from expected
    label: str               # "critical", "warning", "minor", "ok"

    def __repr__(self) -> str:
        return f"Severity({self.label}, score={self.overall:.2f})"


class DefectClassifier:
    """Refines defect type and computes severity scores.

    Uses handcrafted image features (edge density, color histogram,
    texture analysis) to assign severity. In production, replace with
    a fine-tuned classification head.
    """

    # Severity thresholds
    CRITICAL_THRESH = 0.7
    WARNING_THRESH = 0.4
    MINOR_THRESH = 0.15

    def __init__(self):
        self._history: List[SeverityScore] = []

    def score_defect(
        self, frame: np.ndarray, defect: Defect
    ) -> SeverityScore:
        """Compute severity score for a single defect.

        Args:
            frame: Full BGR frame.
            defect: Detected defect with bounding box.

        Returns:
            SeverityScore with detailed breakdown.
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in defect.bbox]

        # Clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return SeverityScore(0.0, 0.0, 0.0, 0.0, "ok")

        roi = frame[y1:y2, x1:x2]

        # 1. Area ratio (defect area vs frame area)
        area_ratio = min(1.0, defect.area / (h * w))

        # 2. Edge density (more edges = more severe crack/damage)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        total_pixels = roi.shape[0] * roi.shape[1]
        edge_density = np.count_nonzero(edges) / max(total_pixels, 1)

        # 3. Color deviation from expected tower color (gray/silver)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mean_sat = np.mean(hsv[:, :, 1]) / 255.0
        mean_val = np.mean(hsv[:, :, 2]) / 255.0
        # High saturation = likely rust/corrosion (not normal gray metal)
        color_deviation = mean_sat * 0.6 + (1.0 - mean_val) * 0.4

        # Combine into overall score
        weights = self._get_weights(defect.defect_type)
        overall = (
            weights[0] * area_ratio +
            weights[1] * edge_density +
            weights[2] * color_deviation +
            weights[3] * defect.confidence
        )
        overall = min(1.0, max(0.0, overall))

        # Classify severity
        if overall >= self.CRITICAL_THRESH:
            label = "critical"
        elif overall >= self.WARNING_THRESH:
            label = "warning"
        elif overall >= self.MINOR_THRESH:
            label = "minor"
        else:
            label = "ok"

        score = SeverityScore(
            overall=overall,
            area_ratio=area_ratio,
            edge_density=edge_density,
            color_deviation=color_deviation,
            label=label,
        )
        self._history.append(score)
        return score

    def score_batch(
        self, frame: np.ndarray, defects: List[Defect]
    ) -> List[SeverityScore]:
        """Score multiple defects at once."""
        return [self.score_defect(frame, d) for d in defects]

    @staticmethod
    def _get_weights(defect_type: str) -> Tuple[float, float, float, float]:
        """Get feature weights per defect type.

        Returns (area_w, edge_w, color_w, conf_w).
        """
        weights = {
            "Corrosion":       (0.15, 0.10, 0.45, 0.30),
            "Crack":           (0.10, 0.50, 0.10, 0.30),
            "Loose Component": (0.20, 0.20, 0.20, 0.40),
            "Missing Part":    (0.35, 0.15, 0.15, 0.35),
            "Cable Damage":    (0.15, 0.35, 0.20, 0.30),
        }
        return weights.get(defect_type, (0.25, 0.25, 0.25, 0.25))

    @property
    def average_severity(self) -> float:
        if not self._history:
            return 0.0
        return sum(s.overall for s in self._history) / len(self._history)

    def reset(self) -> None:
        self._history.clear()
