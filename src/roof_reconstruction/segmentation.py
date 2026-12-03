"""Deterministic planar segmentation of roof point clouds."""

import numpy as np

from .config import SegmentationConfig
from .models import Plane


def _validate_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError("at least three finite points are required")
    return points


def plane_from_points(points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fit a total-least-squares plane; return None for degenerate samples."""
    points = _validate_points(points)
    centre = points.mean(axis=0)
    _, singular_values, vh = np.linalg.svd(points - centre, full_matrices=False)
    if len(singular_values) < 2 or singular_values[1] < 1e-10:
        return None
    normal = vh[-1]
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:  # stable orientation simplifies comparison and export
        normal = -normal
    return normal, -float(normal @ centre)


def point_plane_distances(points: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    return np.abs(np.asarray(points) @ normal + offset)


def _ransac(
    points: np.ndarray,
    config: SegmentationConfig,
    rng: np.random.Generator,
) -> tuple[tuple[np.ndarray, float] | None, np.ndarray]:
    best = np.empty(0, dtype=np.int64)
    best_error = np.inf
    min_vertical_normal = np.cos(np.deg2rad(config.max_slope_degrees))

    for _ in range(config.iterations):
        sample = points[rng.choice(len(points), 3, replace=False)]
        model = plane_from_points(sample)
        if model is None:
            continue
        normal, offset = model
        # Roofs cannot be vertical; rejecting them also prevents unstable z evaluation.
        if normal[2] < min_vertical_normal:
            continue
        distances = point_plane_distances(points, normal, offset)
        inliers = np.flatnonzero(distances <= config.distance_threshold)
        error = float(np.mean(distances[inliers])) if len(inliers) else np.inf
        if len(inliers) > len(best) or (len(inliers) == len(best) and error < best_error):
            best, best_error = inliers, error

    if len(best) < config.min_inliers:
        return None, np.empty(0, dtype=np.int64)
    refined = plane_from_points(points[best])
    if refined is None or refined[0][2] < min_vertical_normal:
        return None, np.empty(0, dtype=np.int64)
    return refined, best


def segment_planes(
    points: np.ndarray,
    config: SegmentationConfig | None = None,
) -> tuple[list[Plane], np.ndarray]:
    """Extract dominant planes until support becomes too small."""
    config = config or SegmentationConfig()
    points = _validate_points(points)
    remaining_indices = np.arange(len(points))
    planes: list[Plane] = []
    rng = np.random.default_rng(config.seed)
    minimum_remaining = max(3, int(np.ceil(len(points) * config.min_remaining_ratio)))

    for _ in range(config.max_planes):
        if len(remaining_indices) < max(config.min_inliers, minimum_remaining):
            break
        current = points[remaining_indices]
        model, local_inliers = _ransac(current, config, rng)
        if model is None:
            break
        normal, offset = model
        global_inliers = remaining_indices[local_inliers]
        residuals = point_plane_distances(points[global_inliers], normal, offset)
        planes.append(
            Plane(
                normal=normal,
                offset=offset,
                indices=global_inliers,
                rmse=float(np.sqrt(np.mean(residuals**2))),
            )
        )
        keep = np.ones(len(remaining_indices), dtype=bool)
        keep[local_inliers] = False
        remaining_indices = remaining_indices[keep]

    return planes, points[remaining_indices]

