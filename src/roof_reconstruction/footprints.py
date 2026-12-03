"""Spatial selection and footprint construction from FKB-style line layers."""

from collections.abc import Iterable

import numpy as np
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import polygonize, unary_union


def select_near_cloud(gdf, points: np.ndarray, search_radius: float, hull_buffer: float):
    """Select vector features intersecting a buffered cloud hull."""
    if gdf is None or gdf.empty:
        return gdf
    hull = MultiPoint(np.asarray(points)[:, :2]).convex_hull.buffer(hull_buffer)
    selected = gdf.loc[gdf.geometry.intersects(hull)].copy()
    if selected.empty:
        centre = hull.centroid
        distances = gdf.geometry.distance(centre)
        selected = gdf.loc[distances <= search_radius].copy()
        selected["_distance"] = distances.loc[selected.index]
        selected = selected.sort_values("_distance").drop(columns="_distance")
    return selected


def _iter_lines(geometries: Iterable):
    for geometry in geometries:
        if geometry is None or geometry.is_empty:
            continue
        if geometry.geom_type in {"LineString", "LinearRing"}:
            yield geometry
        elif geometry.geom_type == "MultiLineString":
            yield from geometry.geoms


def footprint_from_lines(boundaries, points: np.ndarray, min_area: float = 1.0) -> Polygon | None:
    """Polygonize boundary lines and select the polygon best matching the cloud."""
    if boundaries is None or boundaries.empty:
        return None
    candidates = [p.buffer(0) for p in polygonize(unary_union(list(_iter_lines(boundaries.geometry))))]
    candidates = [p for p in candidates if not p.is_empty and p.area >= min_area]
    if not candidates:
        return None
    cloud_hull = MultiPoint(np.asarray(points)[:, :2]).convex_hull

    def score(polygon: Polygon) -> tuple[float, float]:
        overlap = polygon.intersection(cloud_hull).area / max(cloud_hull.area, 1e-9)
        return overlap, -polygon.centroid.distance(cloud_hull.centroid)

    return max(candidates, key=score)

