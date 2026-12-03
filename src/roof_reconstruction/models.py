"""Core data structures shared by the processing stages."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class Plane:
    normal: np.ndarray
    offset: float
    indices: np.ndarray
    rmse: float

    def z_at(self, xy: np.ndarray) -> np.ndarray:
        """Evaluate the plane at one or more XY locations."""
        if abs(float(self.normal[2])) < 1e-8:
            raise ValueError("Cannot evaluate a near-vertical plane as a roof")
        xy = np.asarray(xy, dtype=float)
        return -(self.normal[0] * xy[..., 0] + self.normal[1] * xy[..., 1] + self.offset) / self.normal[2]


@dataclass(frozen=True, slots=True)
class RoofFace:
    geometry: Any
    plane_index: int
    coordinates: np.ndarray
    support_count: int
    support_rmse: float


@dataclass(slots=True)
class ReconstructionResult:
    building_id: str
    footprint: Any
    planes: list[Plane] = field(default_factory=list)
    faces: list[RoofFace] = field(default_factory=list)
    walls: list[np.ndarray] = field(default_factory=list)
    unassigned_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    metrics: dict[str, float | int | None] = field(default_factory=dict)
