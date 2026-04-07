"""End-to-end tower inspection pipeline.

Orchestrates: video → detect → classify → zone map → visualize → report.
"""

import time
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import yaml

from .detector import TowerDefectDetector
from .classifier import DefectClassifier
from .orbit_planner import OrbitPlanner
from .zone_mapper import ZoneMapper
from .visualizer import InspectionVisualizer
from .hud import InspectionHUD
from .ir_processor import IRProcessor
from .reporter import InspectionReporter


class InspectionPipeline:
    """Full tower inspection pipeline.

    Video → Detect defects → Classify severity → Assign zones
    → Visualize → HUD → Export report.
    """

    def __init__(self, config_path: str = "configs/default.yaml", **overrides):
        cfg = self._load_config(config_path)
        cfg.update({k: v for k, v in overrides.items() if v is not None})
        self.cfg = cfg

        # Components
        self.detector = TowerDefectDetector(
            model_path=cfg.get("model", "yolov8n.pt"),
            conf_thresh=cfg.get("conf_thresh", 0.40),
            iou_thresh=cfg.get("iou_thresh", 0.45),
            input_size=cfg.get("input_size", 640),
            device=cfg.get("device", "auto"),
        )

        self.classifier = DefectClassifier()

        self.orbit = OrbitPlanner(
            total_degrees=cfg.get("orbit_total_degrees", 360),
            step_degrees=cfg.get("orbit_step_degrees", 2),
            radius_m=cfg.get("orbit_radius_meters", 8.0),
            altitude_m=cfg.get("orbit_altitude_meters", 30.0),
        )

        self.zone_mapper = ZoneMapper(cfg.get("zones"))

        colors = cfg.get("colors")
        if colors:
            colors = {k: tuple(v) for k, v in colors.items()}

        self.visualizer = InspectionVisualizer(
            colors=colors,
            bbox_thickness=cfg.get("bbox_thickness", 2),
            font_scale=cfg.get("font_scale", 0.55),
            show_zone_map=cfg.get("show_zones", True),
        )

        self.hud = InspectionHUD() if cfg.get("show_hud", True) else None
        self.ir = IRProcessor(
            colormap=cfg.get("ir_colormap", "jet"),
            temp_range=tuple(cfg.get("ir_temp_range", [15.0, 55.0])),
            hotspot_thresh=cfg.get("ir_hotspot_thresh", 40.0),
        )

        out_dir = str(Path(cfg.get("output", "output/inspection.mp4")).parent)
        self.reporter = InspectionReporter(output_dir=out_dir)

        self.export_csv = cfg.get("export_csv", False)
        self.export_json = cfg.get("export_json", False)
        self.export_report = cfg.get("export_report", False)
        self.ir_mode = False

    @staticmethod
    def _load_config(path: str) -> dict:
        p = Path(path)
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}
        return {}

    def run(
        self,
        source: str,
        output: Optional[str] = None,
        display: bool = True,
    ) -> None:
        """Run the full inspection pipeline.

        Args:
            source: Video path, webcam index, or RTSP URL.
            output: Output video path.
            display: Show live preview window.
        """
        src = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"[Pipeline] Source: {source} ({w}x{h} @ {fps_in:.0f}fps)")

        out_path = output or self.cfg.get("output", "output/inspection.mp4")
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps_in, (w, h))

        frame_idx = 0
        prev_zone_idx = -1
        print("[Pipeline] Inspecting... (press 'q' to stop, 'i' to toggle IR)")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.time()

                # Advance orbit
                orbit_state = self.orbit.advance()

                # Current zone
                zone_idx = self.orbit.get_current_zone_index(
                    self.zone_mapper.total_zones
                )
                if zone_idx != prev_zone_idx:
                    if prev_zone_idx >= 0:
                        self.zone_mapper.finalize_zone(prev_zone_idx)
                    self.zone_mapper.mark_scanning(zone_idx)
                    prev_zone_idx = zone_idx

                # IR mode
                display_frame = frame.copy()
                if self.ir_mode:
                    display_frame = self.ir.apply_thermal_view(frame)
                    hotspots = self.ir.detect_hotspots(frame)
                    self.ir.draw_hotspots(display_frame, hotspots)

                # Detect defects
                defects = self.detector.detect(frame)

                # Classify severity
                scores = self.classifier.score_batch(frame, defects)
                for defect, score in zip(defects, scores):
                    defect.severity = score.label

                # Assign to zones
                self.zone_mapper.assign_defects(defects, h)

                inference_ms = (time.time() - t0) * 1000

                # Visualize
                self.visualizer.draw(
                    display_frame, defects, self.zone_mapper.zones
                )

                # HUD
                if self.hud:
                    sev = self.detector.get_severity_counts()
                    self.hud.draw(
                        display_frame,
                        orbit=orbit_state,
                        defects_total=self.detector.total_detections,
                        critical_total=sev.get("critical", 0),
                        inference_ms=inference_ms,
                        zones_scanned=self.zone_mapper.scanned_count,
                        zones_total=self.zone_mapper.total_zones,
                        mode="IR" if self.ir_mode else "RGB",
                    )

                # Record
                self.reporter.record_frame(
                    frame_idx, defects, orbit_state.angle
                )

                # Write
                writer.write(display_frame)

                # Display
                if display:
                    cv2.imshow("TelecomSight-5G", display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print("[Pipeline] Stopped by user.")
                        break
                    elif key == ord("i"):
                        self.ir_mode = not self.ir_mode
                        print(f"[Pipeline] IR mode: {'ON' if self.ir_mode else 'OFF'}")

                frame_idx += 1

                # Progress
                if total_frames > 0 and frame_idx % 100 == 0:
                    pct = frame_idx / total_frames * 100
                    print(
                        f"  [{pct:5.1f}%] Frame {frame_idx}/{total_frames} "
                        f"| {len(defects)} defects | {inference_ms:.0f}ms "
                        f"| orbit {orbit_state.angle:.0f}°"
                    )

                # Auto-stop at full orbit
                if orbit_state.is_complete:
                    print("[Pipeline] Full 360° orbit complete.")
                    break

        finally:
            # Finalize last zone
            if prev_zone_idx >= 0:
                self.zone_mapper.finalize_zone(prev_zone_idx)

            cap.release()
            writer.release()
            if display:
                cv2.destroyAllWindows()

            print(f"\n[Pipeline] Processed {frame_idx} frames.")
            print(f"[Pipeline] Output → {out_path}")
            print(f"[Pipeline] Zones scanned: {self.zone_mapper.scanned_count}/{self.zone_mapper.total_zones}")
            print(f"[Pipeline] Total defects: {self.detector.total_detections}")
            print(f"[Pipeline] Severity: {self.detector.get_severity_counts()}")

            if self.export_csv or self.export_report:
                self.reporter.export_csv()
            if self.export_json or self.export_report:
                self.reporter.export_json(zone_mapper=self.zone_mapper)

            print("[Pipeline] Done.")
