"""Footprint subdivision and construction of three-dimensional roof faces."""

from collections.abc import Iterable
from dataclasses import replace
from itertools import combinations, pairwise

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.ops import nearest_points, polygonize, snap, split, unary_union

from .config import GeometryConfig
from .models import Plane, RoofFace


def _line_parts(geometry) -> Iterable[LineString]:
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        yield geometry
    elif geometry.geom_type in {"MultiLineString", "GeometryCollection"}:
        for part in geometry.geoms:
            yield from _line_parts(part)


def prepare_split_lines(line_layers: Iterable, footprint: Polygon, config: GeometryConfig) -> list[LineString]:
    """Keep mapped lines and bridge only short forward gaps at dangling ends."""
    lines: list[LineString] = []
    for layer in line_layers:
        if layer is None or layer.empty:
            continue
        for geometry in layer.geometry:
            for line in _line_parts(geometry):
                lines.extend(_line_parts(line.intersection(footprint)))

    bridges = []
    for index, line in enumerate(lines):
        coords = np.asarray(line.coords)[:, :2]
        if line.is_ring:
            continue
        neighbors = [other for i, other in enumerate(lines) if i != index]
        targets = unary_union([footprint.boundary, *neighbors])
        for end, previous in ((coords[0], coords[1]), (coords[-1], coords[-2])):
            point = Point(end)
            distance = targets.distance(point)
            if not 1e-7 < distance <= config.line_snap_tolerance:
                continue
            _, target = nearest_points(point, targets)
            delta = np.asarray(target.coords[0]) - end
            heading = end - previous
            if delta @ heading < 0.5 * distance * np.linalg.norm(heading):
                continue
            bridge = LineString([point, target])
            if footprint.buffer(1e-7).covers(bridge):
                bridges.append(bridge)
    if not bridges:
        return lines
    # Insert numerically coincident attachment points into the target lines.
    attachments = MultiPoint([bridge.coords[-1] for bridge in bridges])
    return [snap(line, attachments, 1e-7) for line in lines] + bridges


def split_footprint(footprint: Polygon, lines: list[LineString], min_area: float) -> list[Polygon]:
    if not lines:
        return [footprint]
    endpoints = MultiPoint([xy for line in lines for xy in (line.coords[0], line.coords[-1])])
    boundary = snap(footprint.boundary, endpoints, 1e-7)
    noded = unary_union([boundary, *lines])
    cells = [p.intersection(footprint).buffer(0) for p in polygonize(noded)]
    return [p for p in cells if p.geom_type == "Polygon" and p.area >= min_area]


def split_at_plane_intersections(
    footprint: Polygon, planes: list[Plane], points: np.ndarray, config: GeometryConfig
) -> list[Polygon]:
    """Use a plane intersection as a ridge where both segments support it."""
    origin = np.asarray(footprint.centroid.coords[0])
    xmin, ymin, xmax, ymax = footprint.bounds
    span = np.hypot(xmax - xmin, ymax - ymin)
    slopes = [-plane.normal[:2] / plane.normal[2] for plane in planes]
    samples = [points[plane.indices, :2] for plane in planes]
    tolerance = max(0.5, 2 * config.cell_point_buffer)
    supports = [MultiPoint(xy).convex_hull.buffer(tolerance + 1e-8) for xy in samples]
    cells = [footprint]
    for i, j in combinations(range(len(planes)), 2):
        gradient = slopes[i] - slopes[j]
        magnitude = np.linalg.norm(gradient)
        if magnitude < 0.05:
            continue
        normal = gradient / magnitude
        shift = float((planes[i].z_at(origin) - planes[j].z_at(origin)) / magnitude)
        if abs(shift) > span:
            continue
        anchor = origin - shift * normal
        direction = np.array([-normal[1], normal[0]])
        line = LineString([anchor - 2 * span * direction, anchor + 2 * span * direction])
        if line.intersection(supports[i]).intersection(supports[j]).length < tolerance:
            continue
        side_i, side_j = [np.median((samples[k] - anchor) @ normal) for k in (i, j)]
        if side_i * side_j >= 0:
            continue
        refined = []
        for cell in cells:
            parts = list(split(cell, line).geoms)
            refined.extend(parts if all(p.area >= config.min_cell_area for p in parts) else [cell])
        cells = refined
    return cells


def assign_cells(
    cells: list[Polygon],
    planes: list[Plane],
    points: np.ndarray,
    config: GeometryConfig,
) -> list[RoofFace]:
    """Assign cells by point support and analytically lift them onto planes."""
    faces: list[RoofFace] = []
    for cell in cells:
        test_area = cell.buffer(config.cell_point_buffer)
        best: tuple[int, int, float] | None = None
        best_score = -np.inf
        for plane_index, plane in enumerate(planes):
            segment = points[plane.indices]
            inside = np.fromiter(
                (test_area.covers(Point(x, y)) for x, y in segment[:, :2]),
                dtype=bool,
                count=len(segment),
            )
            support = segment[inside]
            count = len(support)
            if count < config.min_cell_points:
                continue
            residual = support @ plane.normal + plane.offset
            rmse = float(np.sqrt(np.mean(residual**2)))
            score = 2 * count - 15 * rmse + 30 * count / len(segment)
            if score > best_score:
                best, best_score = (plane_index, count, rmse), score
        if best is None:
            continue
        plane_index, count, rmse = best
        xy = np.asarray(cell.exterior.coords[:-1], dtype=float)
        z = planes[plane_index].z_at(xy)
        xyz = np.column_stack((xy, z))
        faces.append(
            RoofFace(
                geometry=cell,
                plane_index=plane_index,
                coordinates=xyz,
                support_count=count,
                support_rmse=rmse,
            )
        )
    return faces


def merge_coplanar_faces(faces: list[RoofFace], planes: list[Plane]) -> list[RoofFace]:
    """Merge adjacent cells assigned to the same plane while preserving metadata."""
    merged: list[RoofFace] = []
    for plane_index in sorted({face.plane_index for face in faces}):
        group = [face for face in faces if face.plane_index == plane_index]
        geometry = unary_union([face.geometry for face in group])
        polygons = [geometry] if geometry.geom_type == "Polygon" else list(geometry.geoms)
        for polygon in polygons:
            xy = np.asarray(polygon.exterior.coords[:-1], dtype=float)
            xyz = np.column_stack((xy, planes[plane_index].z_at(xy)))
            weight = sum(face.support_count for face in group)
            rmse = sum(face.support_count * face.support_rmse for face in group) / max(weight, 1)
            merged.append(RoofFace(polygon, plane_index, xyz, weight, rmse))
    return merged


def stitch_roof_faces(faces: list[RoofFace]) -> list[RoofFace]:
    """Share XYZ vertices at ridges, including vertices along a neighbor's edge."""
    if len(faces) < 2:
        return faces
    vertices = np.unique(np.round(np.vstack([f.coordinates[:, :2] for f in faces]), 6), axis=0)
    rings = []
    heights: dict[tuple[float, float], list[float]] = {}
    for face in faces:
        ring = []
        closed = np.vstack((face.coordinates, face.coordinates[0]))
        for start, end in pairwise(closed):
            delta = end[:2] - start[:2]
            length = np.linalg.norm(delta)
            if length < 1e-6:
                continue
            relative = vertices - start[:2]
            fraction = relative @ delta / length**2
            distance = np.linalg.norm(relative - fraction[:, None] * delta, axis=1)
            on_edge = np.flatnonzero(
                (distance < 1e-6) & (fraction >= -1e-6 / length) & (fraction < 1 - 1e-6 / length)
            )
            for index in on_edge[np.argsort(fraction[on_edge])]:
                xy = tuple(vertices[index])
                ring.append(xy)
                z = start[2] + fraction[index] * (end[2] - start[2])
                heights.setdefault(xy, []).append(float(z))
        rings.append(ring)
    return [
        replace(face, coordinates=np.array([[*xy, np.mean(heights[xy])] for xy in ring]))
        for face, ring in zip(faces, rings, strict=True)
    ]

