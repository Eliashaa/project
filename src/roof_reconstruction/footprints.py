"""Spatial selection and footprint construction from FKB-style line layers."""

from collections.abc import Iterable
from itertools import combinations

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon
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

    best = max(candidates, key=score)
    return best if score(best)[0] > 0 else None


def repair_footprint(
    boundaries, points: np.ndarray, min_area: float, snap_tolerance: float
) -> Polygon | None:
    """Close unambiguous gaps without shifting the original FKB linework."""
    if boundaries is None or boundaries.empty:
        return None
    network = unary_union(list(_iter_lines(boundaries.geometry)))
    hull = MultiPoint(points[:, :2]).convex_hull
    if hull.area < min_area:
        return None

    ends = {}
    for line in _iter_lines([network]):
        coords = np.asarray(line.coords)[:, :2]
        for endpoint, neighbor in ((coords[0], coords[1]), (coords[-1], coords[-2])):
            ends.setdefault(tuple(endpoint), []).append(endpoint - neighbor)
    dangling = {xy: vectors[0] for xy, vectors in ends.items() if len(vectors) == 1}
    candidates = {xy: [] for xy in dangling}
    hull_band = hull.boundary.buffer(2 * snap_tolerance)
    maximum_gap = min(5.0, 0.65 * np.sqrt(hull.area))

    for first, second in combinations(dangling, 2):
        delta = np.asarray(second) - first
        length = np.linalg.norm(delta)
        if length > maximum_gap or not length:
            continue
        if any(
            vector @ direction < -0.15 * np.linalg.norm(vector) * length
            for vector, direction in ((dangling[first], delta), (dangling[second], -delta))
        ):
            continue
        bridge = LineString([first, second])
        if length > snap_tolerance and bridge.intersection(hull_band).length < 0.9 * length:
            continue
        interior = LineString([bridge.interpolate(t, normalized=True) for t in (0.001, 0.999)])
        if interior.intersects(network):
            continue
        candidates[first].append(second)
        candidates[second].append(first)

    bridges = [
        LineString([first, second])
        for first, matches in candidates.items()
        if len(matches) == 1
        for second in matches
        if first < second and candidates[second] == [first]
    ]
    bridges = [bridge for bridge in bridges if not any(bridge.crosses(other) for other in bridges)]
    if not bridges:
        return None

    def overlap(polygon: Polygon) -> float:
        return polygon.intersection(hull).area / polygon.union(hull).area

    repaired = [
        polygon for polygon in polygonize(unary_union([network, *bridges]))
        if polygon.area >= min_area and any(polygon.boundary.covers(bridge) for bridge in bridges)
    ]
    best = max(repaired, key=overlap, default=None)
    return best if best is not None and overlap(best) >= 0.5 else None

