"""YOLOv8-based defect detector for telecom tower inspection imagery."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from ultralytics import YOLO


# When fine-tuned on tower defect data these would be custom classes.
# For demo/pretrained usage we map COCO classes to simulate defect detection.
COCO_TO_DEFECT_MAP: Dict[int, str] = {
    0: "Corrosion",       # person → simulates corrosion region
    2: "Crack",           # car → simulates crack region
    56: "Loose Component",  # chair → simulates loose hardware
    39: "Cable Damage",   # bottle → simulates cable issue
}


@dataclass
class Defect:
    """Single detected defect on a tower."""

    bbox: List[float]          # [x1, y1, x2, y2] absolute pixels
    confidence: float
    defect_type: str           # Corrosion, Crack, Loose Component, etc.
    severity: str              # critical, warning, minor, ok
    zone_name: str = ""        # filled in later by ZoneMapper

    def to_ltwh(self) -> List[float]:
        x1, y1, x2, y2 = self.bbox
        return [x1, y1, x2 - x1, y2 - y1]

    @property
    def center(self):
        return (int((self.bbox[0] + self.bbox[2]) / 2),
                int((self.bbox[1] + self.bbox[3]) / 2))

    @property
    def area(self) -> float:
        return max(0, self.bbox[2] - self.bbox[0]) * max(0, self.bbox[3] - self.bbox[1])

    def __repr__(self) -> str:
        return (f"Defect({self.defect_type}, sev={self.severity}, "
                f"conf={self.confidence:.2f}, zone={self.zone_name})")


# Default severity assignments
DEFAULT_SEVERITY: Dict[str, str] = {
    "Corrosion": "warning",
    "Crack": "critical",
    "Loose Component": "minor",
    "Missing Part": "critical",
    "Cable Damage": "warning",
}


class TowerDefectDetector:
    """Detects structural defects on telecom tower imagery.

    Uses YOLOv8 as the backbone. In production, fine-tune on a tower defect
    dataset (corrosion, cracks, loose bolts, cable damage). For demo, maps
    COCO detections to defect types.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_thresh: float = 0.40,
        iou_thresh: float = 0.45,
        input_size: int = 640,
        defect_classes: Optional[Dict[int, str]] = None,
        severity_map: Optional[Dict[str, str]] = None,
        device: str = "auto",
    ):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.input_size = input_size
        self.defect_classes = defect_classes or COCO_TO_DEFECT_MAP
        self.severity_map = severity_map or DEFAULT_SEVERITY
        self.device = self._resolve_device(device)

        # Track cumulative stats
        self.total_detections = 0
        self.detection_history: List[Defect] = []

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        return device

    def detect(self, frame: np.ndarray) -> List[Defect]:
        """Run defect detection on a single frame.

        Args:
            frame: BGR image from drone camera.

        Returns:
            List of Defect objects found in this frame.
        """
        classes_filter = list(self.defect_classes.keys())

        results = self.model.predict(
            source=frame,
            imgsz=self.input_size,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            classes=classes_filter,
            device=self.device,
            verbose=False,
        )

        defects: List[Defect] = []
        if not results or len(results) == 0:
            return defects

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return defects

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for bbox, conf, cls_id in zip(boxes, confs, cls_ids):
            defect_type = self.defect_classes.get(cls_id)
            if defect_type is None:
                continue

            severity = self.severity_map.get(defect_type, "minor")

            defect = Defect(
                bbox=bbox.tolist(),
                confidence=float(conf),
                defect_type=defect_type,
                severity=severity,
            )
            defects.append(defect)

        self.total_detections += len(defects)
        self.detection_history.extend(defects)

        return defects

    def get_severity_counts(self) -> Dict[str, int]:
        """Get cumulative severity breakdown."""
        counts = {"critical": 0, "warning": 0, "minor": 0, "ok": 0}
        for d in self.detection_history:
            counts[d.severity] = counts.get(d.severity, 0) + 1
        return counts

    def export_onnx(self, output_path: str = "telecomsight.onnx") -> str:
        """Export to ONNX for AIRLink edge deployment."""
        self.model.export(format="onnx", imgsz=self.input_size)
        print(f"[TowerDetector] ONNX exported → {output_path}")
        return output_path
