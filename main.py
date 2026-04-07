#!/usr/bin/env python3
"""TelecomSight-5G — Automated Telecom Tower Inspection.

CLI entry point. Run `python main.py --help` for usage.

Example:
    python main.py --source tower_video.mp4 --show-zones --show-hud --export-report
"""

import argparse
from src.pipeline import InspectionPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TelecomSight-5G: Automated Telecom Tower Defect Detection",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("--source", required=True, help="Video path, webcam (0), or RTSP URL")
    parser.add_argument("--output", default=None, help="Output video path")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML")

    # Detection
    parser.add_argument("--model", default=None, help="YOLOv8 model path")
    parser.add_argument("--conf-thresh", type=float, default=None, help="Detection confidence")
    parser.add_argument("--iou-thresh", type=float, default=None, help="NMS IoU threshold")

    # Orbit
    parser.add_argument("--orbit-step", type=float, default=None, help="Degrees per frame step")
    parser.add_argument("--orbit-radius", type=float, default=None, help="Orbit radius in meters")

    # Visualization
    parser.add_argument("--show-zones", action="store_true", help="Show zone map overlay")
    parser.add_argument("--no-zones", action="store_true", help="Hide zone map")
    parser.add_argument("--show-hud", action="store_true", help="Show inspection HUD")
    parser.add_argument("--no-hud", action="store_true", help="Hide HUD")
    parser.add_argument("--ir-mode", action="store_true", help="Start in infrared mode")
    parser.add_argument("--no-display", action="store_true", help="Run headless")

    # Export
    parser.add_argument("--export-csv", action="store_true", help="Export defects CSV")
    parser.add_argument("--export-json", action="store_true", help="Export JSON report")
    parser.add_argument("--export-report", action="store_true", help="Export both CSV + JSON")

    # Device
    parser.add_argument("--device", default=None, help="cuda:0, cpu, or auto")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    overrides = {}
    if args.model: overrides["model"] = args.model
    if args.conf_thresh is not None: overrides["conf_thresh"] = args.conf_thresh
    if args.iou_thresh is not None: overrides["iou_thresh"] = args.iou_thresh
    if args.orbit_step is not None: overrides["orbit_step_degrees"] = args.orbit_step
    if args.orbit_radius is not None: overrides["orbit_radius_meters"] = args.orbit_radius
    if args.device: overrides["device"] = args.device
    if args.output: overrides["output"] = args.output

    if args.show_zones: overrides["show_zones"] = True
    if args.no_zones: overrides["show_zones"] = False
    if args.show_hud: overrides["show_hud"] = True
    if args.no_hud: overrides["show_hud"] = False
    if args.export_csv: overrides["export_csv"] = True
    if args.export_json: overrides["export_json"] = True
    if args.export_report: overrides["export_report"] = True

    print("=" * 60)
    print("  📡 TelecomSight-5G — Tower Inspection System")
    print("     Sky-Drones Technologies")
    print("=" * 60)
    print()

    pipeline = InspectionPipeline(config_path=args.config, **overrides)

    if args.ir_mode:
        pipeline.ir_mode = True

    pipeline.run(
        source=args.source,
        output=args.output,
        display=not args.no_display,
    )


if __name__ == "__main__":
    main()
