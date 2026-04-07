"""Orbit flight planner for 360° tower inspection.

Tracks the drone's progress around the tower and computes
the current orbit angle, coverage percentage, and estimated
time remaining.
"""

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass
class OrbitState:
    """Current state of the inspection orbit."""

    angle: float             # Current orbit angle in degrees (0 → 360)
    coverage_pct: float      # 0.0 → 100.0
    radius_m: float          # Distance from tower center
    altitude_m: float        # Current altitude
    heading: float           # Camera heading (pointing at tower)
    speed_dps: float         # Degrees per second
    is_complete: bool        # True when full 360° is done

    @property
    def position_label(self) -> str:
        return f"{self.angle:.0f}°/360°"

    @property
    def coverage_label(self) -> str:
        return f"{self.coverage_pct:.0f}%"


class OrbitPlanner:
    """Plans and tracks a 360° inspection orbit around a tower.

    The drone flies a circular path at a fixed radius and altitude,
    keeping the camera pointed inward at the tower. Each frame
    advances the orbit by a configurable step.
    """

    def __init__(
        self,
        total_degrees: float = 360.0,
        step_degrees: float = 2.0,
        radius_m: float = 8.0,
        altitude_m: float = 30.0,
    ):
        self.total_degrees = total_degrees
        self.step_degrees = step_degrees
        self.radius_m = radius_m
        self.altitude_m = altitude_m

        self._current_angle: float = 0.0
        self._frames_processed: int = 0

    def advance(self) -> OrbitState:
        """Advance the orbit by one step and return current state.

        Returns:
            OrbitState with updated position and coverage.
        """
        self._current_angle = min(
            self._current_angle + self.step_degrees,
            self.total_degrees,
        )
        self._frames_processed += 1

        coverage = (self._current_angle / self.total_degrees) * 100.0
        heading = (self._current_angle + 180.0) % 360.0  # pointing inward

        return OrbitState(
            angle=self._current_angle,
            coverage_pct=coverage,
            radius_m=self.radius_m,
            altitude_m=self.altitude_m,
            heading=heading,
            speed_dps=self.step_degrees,
            is_complete=self._current_angle >= self.total_degrees,
        )

    def get_camera_position(self) -> Tuple[float, float, float]:
        """Get simulated camera position (x, y, z) in meters.

        Useful for 3D visualization or mapping defects to tower coordinates.
        """
        rad = math.radians(self._current_angle)
        x = self.radius_m * math.cos(rad)
        y = self.radius_m * math.sin(rad)
        z = self.altitude_m
        return (x, y, z)

    def get_current_zone_index(self, num_zones: int = 12) -> int:
        """Get which tower zone the camera is currently scanning.

        Maps orbit angle to vertical zone index. In reality this would
        combine angle + gimbal tilt; here we simulate sequential scanning.
        """
        progress = self._current_angle / self.total_degrees
        return min(int(progress * num_zones), num_zones - 1)

    @property
    def is_complete(self) -> bool:
        return self._current_angle >= self.total_degrees

    @property
    def current_angle(self) -> float:
        return self._current_angle

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    def reset(self) -> None:
        self._current_angle = 0.0
        self._frames_processed = 0
