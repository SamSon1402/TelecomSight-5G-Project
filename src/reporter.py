"""Inspection report generator — CSV, JSON export."""

import csv
import json
import time
from pathlib import Path
from typing import Dict, List

from .detector import Defect
from .zone_mapper import ZoneMapper


class InspectionReporter:
    """Accumulates inspection data and exports reports."""

    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._defect_records: List[Dict] = []
        self._frame_idx: int = 0
        self._start_time: float = time.time()
        self._total_frames: int = 0

    def record_frame(
        self, frame_idx: int, defects: List[Defect], orbit_angle: float
    ) -> None:
        """Record defects found in a single frame."""
        self._frame_idx = frame_idx
        self._total_frames = max(self._total_frames, frame_idx + 1)
        timestamp = time.time() - self._start_time

        for defect in defects:
            self._defect_records.append({
                "frame": frame_idx,
                "timestamp": round(timestamp, 3),
                "orbit_angle": round(orbit_angle, 1),
                "defect_type": defect.defect_type,
                "severity": defect.severity,
                "confidence": round(defect.confidence, 3),
                "zone": defect.zone_name,
                "x1": int(defect.bbox[0]),
                "y1": int(defect.bbox[1]),
                "x2": int(defect.bbox[2]),
                "y2": int(defect.bbox[3]),
            })

    def export_csv(self, filename: str = "inspection_defects.csv") -> str:
        """Export all defect records to CSV."""
        path = self.output_dir / filename
        if not self._defect_records:
            print(f"[Reporter] No defects to export.")
            return str(path)

        fieldnames = list(self._defect_records[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._defect_records)

        print(f"[Reporter] CSV → {path} ({len(self._defect_records)} defects)")
        return str(path)

    def export_json(
        self,
        zone_mapper: ZoneMapper = None,
        filename: str = "inspection_report.json",
    ) -> str:
        """Export full inspection summary as JSON."""
        path = self.output_dir / filename

        # Severity breakdown
        sev_counts: Dict[str, int] = {}
        type_counts: Dict[str, int] = {}
        for r in self._defect_records:
            sev_counts[r["severity"]] = sev_counts.get(r["severity"], 0) + 1
            type_counts[r["defect_type"]] = type_counts.get(r["defect_type"], 0) + 1

        report = {
            "pipeline": "TelecomSight-5G",
            "version": "1.0.0",
            "inspection_summary": {
                "total_frames": self._total_frames,
                "total_defects": len(self._defect_records),
                "duration_seconds": round(time.time() - self._start_time, 2),
            },
            "severity_breakdown": sev_counts,
            "defect_type_breakdown": type_counts,
        }

        if zone_mapper:
            report["zone_summary"] = zone_mapper.get_summary()

        # Worst findings
        critical = [
            r for r in self._defect_records if r["severity"] == "critical"
        ]
        report["critical_findings"] = critical[:10]  # top 10

        with open(path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"[Reporter] JSON report → {path}")
        return str(path)

    def reset(self) -> None:
        self._defect_records.clear()
        self._frame_idx = 0
        self._total_frames = 0
        self._start_time = time.time()
