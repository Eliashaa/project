"""End-to-end orchestration for one building point cloud."""

import numpy as np
from shapely.geometry import MultiPoint

from .config import ReconstructionConfig
from .evaluation import evaluate
from .footprints import footprint_from_lines, repair_footprint, select_near_cloud
from .geometry import (
    assign_cells,
    merge_coplanar_faces,
    prepare_split_lines,
    split_at_plane_intersections,
    split_footprint,
    stitch_roof_faces,
)
from .models import ReconstructionResult
from .segmentation import segment_planes
from .walls import create_walls


class ReconstructionError(RuntimeError):
    """Raised when input is valid but a model cannot be reconstructed."""


class RoofReconstructor:
    def __init__(self, vector_layers: dict | None, config: ReconstructionConfig | None = None):
        self.layers = vector_layers
        self.config = config or ReconstructionConfig()

    def reconstruct(self, points: np.ndarray, building_id: str) -> ReconstructionResult:
        points = np.asarray(points, dtype=float)
        planes, leftover = segment_planes(points, self.config.segmentation)
        if not planes:
            raise ReconstructionError("no roof planes met the support threshold")

        geo = self.config.geometry
        nearby = {
            name: select_near_cloud(layer, points, geo.search_radius, geo.hull_buffer)
            for name, layer in (self.layers or {}).items()
        }
        footprint_repaired = False
        if self.layers is None:
            roof_xy = points[np.concatenate([plane.indices for plane in planes]), :2]
            footprint = MultiPoint(roof_xy).convex_hull.simplify(0.15)
            if footprint.geom_type != "Polygon" or footprint.area < geo.min_cell_area:
                raise ReconstructionError("roof points do not form a usable footprint")
        else:
            footprint = footprint_from_lines(nearby["boundary"], points, geo.min_cell_area)
            if footprint is None:
                footprint = repair_footprint(
                    nearby["boundary"], points, geo.min_cell_area, geo.line_snap_tolerance
                )
                footprint_repaired = footprint is not None
        if footprint is None:
            raise ReconstructionError("nearby boundary lines do not form a footprint")
        split_lines = prepare_split_lines(
            [nearby.get("ridge"), nearby.get("building_line")], footprint, geo
        )
        if self.layers is not None:
            cells = split_footprint(footprint, split_lines, geo.min_cell_area)
        else:
            cells = split_at_plane_intersections(footprint, planes, points, geo)
        faces = merge_coplanar_faces(assign_cells(cells, planes, points, geo), planes)
        if not faces:
            raise ReconstructionError("no footprint cells have sufficient plane support")
        faces = stitch_roof_faces(faces)

        result = ReconstructionResult(building_id, footprint, planes, faces, [], leftover)
        if self.config.walls.enabled:
            ground = self.config.walls.ground_z
            if ground is None:
                ground = min(float(face.coordinates[:, 2].min()) for face in faces) - self.config.walls.inferred_height
            result.walls = create_walls(footprint, faces, ground)
        result.metrics = evaluate(result, len(points))
        result.metrics["footprint_repaired"] = int(footprint_repaired)
        return result

