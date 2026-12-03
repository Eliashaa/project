"""Quality measures for reconstructed roof models."""

import numpy as np
from shapely.ops import unary_union

from .models import ReconstructionResult


def evaluate(result: ReconstructionResult, point_count: int) -> dict[str, float | int | None]:
    roof_union = unary_union([face.geometry for face in result.faces]) if result.faces else None
    covered_area = 0.0 if roof_union is None else roof_union.intersection(result.footprint).area
    footprint_area = float(result.footprint.area)
    used = sum(len(plane.indices) for plane in result.planes)
    weights = np.asarray([face.support_count for face in result.faces], dtype=float)
    residuals = np.asarray([face.support_rmse for face in result.faces], dtype=float)
    weighted_rmse = (
        float(np.average(residuals, weights=weights)) if len(residuals) and weights.sum() else None
    )
    return {
        "point_count": point_count,
        "plane_count": len(result.planes),
        "roof_face_count": len(result.faces),
        "wall_count": len(result.walls),
        "footprint_area": footprint_area,
        "roof_coverage": covered_area / footprint_area if footprint_area else 0.0,
        "segmented_point_ratio": used / point_count if point_count else 0.0,
        "roof_rmse": weighted_rmse,
    }

