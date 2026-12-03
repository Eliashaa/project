"""Typed configuration for the reconstruction workflow."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class SegmentationConfig:
    max_slope_degrees: float = 65.0
    distance_threshold: float = 0.12
    min_inliers: int = 40
    max_planes: int = 12
    iterations: int = 1_000
    min_remaining_ratio: float = 0.03
    seed: int = 4251


@dataclass(frozen=True, slots=True)
class GeometryConfig:
    search_radius: float = 10.0
    hull_buffer: float = 2.0
    line_snap_tolerance: float = 0.25
    line_extension: float = 100.0
    min_cell_area: float = 0.5
    cell_point_buffer: float = 0.20
    min_cell_points: int = 3


@dataclass(frozen=True, slots=True)
class WallConfig:
    enabled: bool = True
    ground_z: float | None = None
    inferred_height: float = 3.0


@dataclass(frozen=True, slots=True)
class ReconstructionConfig:
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    walls: WallConfig = field(default_factory=WallConfig)

