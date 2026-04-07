"""Tower zone mapper — divides the tower into inspectable zones
and assigns defects to the zone where they were found."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .detector import Defect


@dataclass
class TowerZone:
    """A vertical zone on the tower."""

    name: str
    y_start: float             # 0.0 → 1.0 (fraction of frame height)
    y_end: float
    index: int
    status: str = "pending"    # pending, scanning, ok, issue
    defect_count: int = 0
    worst_severity: str = "ok"
    defects: List[Defect] = field(default_factory=list)

    @property
    def is_scanned(self) -> bool:
        return self.status in ("ok", "issue")

    @property
    def status_icon(self) -> str:
        icons = {"pending": "⬜", "scanning": "🔵", "ok": "✅", "issue": "⚠️"}
        return icons.get(self.status, "⬜")


# Default 12-zone layout
DEFAULT_ZONES = [
    ("Top Antenna",   0.00, 0.08),
    ("Upper Mast",    0.08, 0.20),
    ("Mid Section",   0.20, 0.35),
    ("Lower Mast",    0.35, 0.50),
    ("Cable Tray",    0.50, 0.58),
    ("Junction Box",  0.58, 0.65),
    ("Base Plate",    0.65, 0.72),
    ("Guy Wire A",    0.72, 0.78),
    ("Guy Wire B",    0.78, 0.84),
    ("Power Unit",    0.84, 0.90),
    ("Shelter",       0.90, 0.95),
    ("Ground Ring",   0.95, 1.00),
]

SEVERITY_RANK = {"ok": 0, "minor": 1, "warning": 2, "critical": 3}


class ZoneMapper:
    """Maps the tower into vertical zones and assigns defects.

    Each zone spans a Y-range of the frame. Defects are assigned
    to the zone whose range contains the defect's center Y coordinate.
    """

    def __init__(self, zone_config: Optional[List[Dict]] = None):
        if zone_config:
            self.zones = [
                TowerZone(
                    name=z["name"],
                    y_start=z["y_range"][0],
                    y_end=z["y_range"][1],
                    index=i,
                )
                for i, z in enumerate(zone_config)
            ]
        else:
            self.zones = [
                TowerZone(name=name, y_start=ys, y_end=ye, index=i)
                for i, (name, ys, ye) in enumerate(DEFAULT_ZONES)
            ]

    def assign_defects(
        self, defects: List[Defect], frame_height: int
    ) -> List[Defect]:
        """Assign each defect to the zone containing its center.

        Modifies defect.zone_name in place and updates zone stats.

        Args:
            defects: List of detected defects.
            frame_height: Height of the video frame in pixels.

        Returns:
            Same defects list with zone_name populated.
        """
        for defect in defects:
            cy_frac = defect.center[1] / frame_height
            assigned = False

            for zone in self.zones:
                if zone.y_start <= cy_frac < zone.y_end:
                    defect.zone_name = zone.name
                    zone.defects.append(defect)
                    zone.defect_count += 1
                    zone.status = "issue"

                    # Track worst severity
                    if SEVERITY_RANK.get(defect.severity, 0) > SEVERITY_RANK.get(zone.worst_severity, 0):
                        zone.worst_severity = defect.severity

                    assigned = True
                    break

            if not assigned:
                defect.zone_name = "Unknown"

        return defects

    def mark_scanning(self, zone_index: int) -> None:
        """Mark a zone as currently being scanned."""
        if 0 <= zone_index < len(self.zones):
            zone = self.zones[zone_index]
            if zone.status == "pending":
                zone.status = "scanning"

    def finalize_zone(self, zone_index: int) -> None:
        """Finalize a zone scan — set to ok if no issues found."""
        if 0 <= zone_index < len(self.zones):
            zone = self.zones[zone_index]
            if zone.status == "scanning":
                zone.status = "ok" if zone.defect_count == 0 else "issue"

    @property
    def scanned_count(self) -> int:
        return sum(1 for z in self.zones if z.is_scanned)

    @property
    def total_zones(self) -> int:
        return len(self.zones)

    @property
    def issue_count(self) -> int:
        return sum(1 for z in self.zones if z.status == "issue")

    def get_summary(self) -> Dict[str, dict]:
        """Get a summary dict of all zones."""
        return {
            z.name: {
                "status": z.status,
                "defects": z.defect_count,
                "worst_severity": z.worst_severity,
            }
            for z in self.zones
        }

    def reset(self) -> None:
        for z in self.zones:
            z.status = "pending"
            z.defect_count = 0
            z.worst_severity = "ok"
            z.defects.clear()
