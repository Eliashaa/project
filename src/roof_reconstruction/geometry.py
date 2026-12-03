"""Footprint subdivision and construction of three-dimensional roof faces."""

from collections.abc import Iterable

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, snap, unary_union

from .config import GeometryConfig
from .models import Plane, RoofFace


def _line_parts(geometry) -> Iterable[LineString]:
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "LineString":
        yield geometry
    elif geometry.geom_type == "MultiLineString":
        yield from geometry.geoms


def _extend_line(line: LineString, distance: float) -> LineString:
    coords = np.asarray(line.coords, dtype=float)
    if len(coords) < 2:
        return line
    start_direction = coords[0] - coords[1]
    end_direction = coords[-1] - coords[-2]
    if np.linalg.norm(start_direction) < 1e-12 or np.linalg.norm(end_direction) < 1e-12:
        return line
    start = coords[0] + distance * start_direction / np.linalg.norm(start_direction)
    end = coords[-1] + distance * end_direction / np.linalg.norm(end_direction)
    return LineString(np.vstack((start, coords[1:-1], end)))


def prepare_split_lines(line_layers: Iterable, footprint: Polygon, config: GeometryConfig) -> list[LineString]:
    """Extend, clip, and snap structural lines so they divide the footprint."""
    result: list[LineString] = []
    for layer in line_layers:
        if layer is None or layer.empty:
            continue
        for geometry in layer.geometry:
            for line in _line_parts(geometry):
                clipped = _extend_line(line, config.line_extension).intersection(footprint)
                for part in _line_parts(clipped):
                    aligned = snap(part, footprint.boundary, config.line_snap_tolerance)
                    if aligned.length > config.line_snap_tolerance:
                        result.append(aligned)
    return result


def split_footprint(footprint: Polygon, lines: list[LineString], min_area: float) -> list[Polygon]:
    if not lines:
        return [footprint]
    noded = unary_union([footprint.boundary, *lines])
    cells = [p.intersection(footprint).buffer(0) for p in polygonize(noded)]
    return [p for p in cells if p.geom_type == "Polygon" and p.area >= min_area]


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
        best: tuple[int, np.ndarray] | None = None
        for plane_index, plane in enumerate(planes):
            segment = points[plane.indices]
            inside = np.fromiter(
                (test_area.covers(Point(x, y)) for x, y in segment[:, :2]),
                dtype=bool,
                count=len(segment),
            )
            support = segment[inside]
            if best is None or len(support) > len(best[1]):
                best = plane_index, support
        if best is None or len(best[1]) < config.min_cell_points:
            continue
        plane_index, support = best
        xy = np.asarray(cell.exterior.coords[:-1], dtype=float)
        z = planes[plane_index].z_at(xy)
        xyz = np.column_stack((xy, z))
        residual = np.abs(support @ planes[plane_index].normal + planes[plane_index].offset)
        faces.append(
            RoofFace(
                geometry=cell,
                plane_index=plane_index,
                coordinates=xyz,
                support_count=len(support),
                support_rmse=float(np.sqrt(np.mean(residual**2))),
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

