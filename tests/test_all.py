"""Tests for TelecomSight-5G components."""

import numpy as np
import pytest


class TestDefect:
    def test_center(self):
        from src.detector import Defect
        d = Defect(bbox=[100, 200, 300, 400], confidence=0.9,
                   defect_type="Crack", severity="critical")
        assert d.center == (200, 300)

    def test_area(self):
        from src.detector import Defect
        d = Defect(bbox=[0, 0, 100, 50], confidence=0.8,
                   defect_type="Corrosion", severity="warning")
        assert d.area == 5000

    def test_to_ltwh(self):
        from src.detector import Defect
        d = Defect(bbox=[10, 20, 110, 120], confidence=0.9,
                   defect_type="Crack", severity="critical")
        assert d.to_ltwh() == [10, 20, 100, 100]


class TestTowerDefectDetector:
    def test_init(self):
        from src.detector import TowerDefectDetector
        det = TowerDefectDetector(device="cpu")
        assert det.conf_thresh == 0.40

    def test_detect_returns_list(self):
        from src.detector import TowerDefectDetector
        det = TowerDefectDetector(device="cpu")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = det.detect(frame)
        assert isinstance(result, list)

    def test_severity_counts(self):
        from src.detector import TowerDefectDetector
        det = TowerDefectDetector(device="cpu")
        counts = det.get_severity_counts()
        assert "critical" in counts


class TestDefectClassifier:
    def test_score_defect(self):
        from src.classifier import DefectClassifier
        from src.detector import Defect
        clf = DefectClassifier()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        d = Defect(bbox=[100, 100, 200, 200], confidence=0.9,
                   defect_type="Corrosion", severity="warning")
        score = clf.score_defect(frame, d)
        assert 0.0 <= score.overall <= 1.0
        assert score.label in ("critical", "warning", "minor", "ok")

    def test_score_batch(self):
        from src.classifier import DefectClassifier
        from src.detector import Defect
        clf = DefectClassifier()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        defects = [
            Defect([50, 50, 150, 150], 0.9, "Crack", "critical"),
            Defect([200, 200, 300, 300], 0.7, "Corrosion", "warning"),
        ]
        scores = clf.score_batch(frame, defects)
        assert len(scores) == 2


class TestOrbitPlanner:
    def test_advance(self):
        from src.orbit_planner import OrbitPlanner
        orbit = OrbitPlanner(step_degrees=10)
        state = orbit.advance()
        assert state.angle == 10
        assert not state.is_complete

    def test_full_orbit(self):
        from src.orbit_planner import OrbitPlanner
        orbit = OrbitPlanner(step_degrees=180)
        orbit.advance()
        state = orbit.advance()
        assert state.is_complete
        assert state.coverage_pct == 100.0

    def test_zone_index(self):
        from src.orbit_planner import OrbitPlanner
        orbit = OrbitPlanner(step_degrees=180)
        orbit.advance()  # 180°
        idx = orbit.get_current_zone_index(12)
        assert idx == 5  # halfway through 12 zones

    def test_camera_position(self):
        from src.orbit_planner import OrbitPlanner
        orbit = OrbitPlanner(radius_m=10.0, altitude_m=25.0)
        x, y, z = orbit.get_camera_position()
        assert z == 25.0

    def test_reset(self):
        from src.orbit_planner import OrbitPlanner
        orbit = OrbitPlanner(step_degrees=90)
        orbit.advance()
        orbit.reset()
        assert orbit.current_angle == 0.0


class TestZoneMapper:
    def test_init_default(self):
        from src.zone_mapper import ZoneMapper
        zm = ZoneMapper()
        assert zm.total_zones == 12

    def test_assign_defects(self):
        from src.zone_mapper import ZoneMapper
        from src.detector import Defect
        zm = ZoneMapper()
        d = Defect(bbox=[100, 10, 200, 30], confidence=0.9,
                   defect_type="Crack", severity="critical")
        zm.assign_defects([d], frame_height=480)
        assert d.zone_name != ""

    def test_scan_lifecycle(self):
        from src.zone_mapper import ZoneMapper
        zm = ZoneMapper()
        zm.mark_scanning(0)
        assert zm.zones[0].status == "scanning"
        zm.finalize_zone(0)
        assert zm.zones[0].status == "ok"

    def test_reset(self):
        from src.zone_mapper import ZoneMapper
        zm = ZoneMapper()
        zm.mark_scanning(0)
        zm.finalize_zone(0)
        zm.reset()
        assert all(z.status == "pending" for z in zm.zones)


class TestIRProcessor:
    def test_thermal_view(self):
        from src.ir_processor import IRProcessor
        ir = IRProcessor()
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        thermal = ir.apply_thermal_view(frame)
        assert thermal.shape == frame.shape

    def test_detect_hotspots(self):
        from src.ir_processor import IRProcessor
        ir = IRProcessor(hotspot_thresh=30.0)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        hotspots = ir.detect_hotspots(frame)
        assert isinstance(hotspots, list)


class TestReporter:
    def test_export(self, tmp_path):
        from src.reporter import InspectionReporter
        from src.detector import Defect
        reporter = InspectionReporter(output_dir=str(tmp_path))
        d = Defect([10, 20, 110, 120], 0.92, "Crack", "critical", "Upper Mast")
        reporter.record_frame(0, [d], 45.0)
        reporter.record_frame(1, [d], 47.0)

        csv_path = reporter.export_csv("test.csv")
        json_path = reporter.export_json(filename="test.json")

        assert (tmp_path / "test.csv").exists()
        assert (tmp_path / "test.json").exists()

        import json
        with open(json_path) as f:
            report = json.load(f)
        assert report["inspection_summary"]["total_defects"] == 2
