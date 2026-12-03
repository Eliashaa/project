"""Construct vertical wall faces along a reconstructed footprint."""

from itertools import pairwise

import numpy as np
from shapely.geometry import Point

from .models import RoofFace


def roof_height(xy: np.ndarray, faces: list[RoofFace]) -> float:
    point = Point(float(xy[0]), float(xy[1]))
    candidates = [face for face in faces if face.geometry.buffer(1e-7).covers(point)]
    if not candidates:
        candidates = sorted(faces, key=lambda face: face.geometry.distance(point))[:1]
    if not candidates:
        raise ValueError("No roof face is available for wall construction")
    face = candidates[0]
    index = int(np.argmin(np.linalg.norm(face.coordinates[:, :2] - xy, axis=1)))
    return float(face.coordinates[index, 2])


def create_walls(footprint, faces: list[RoofFace], ground_z: float) -> list[np.ndarray]:
    walls: list[np.ndarray] = []
    coords = np.asarray(footprint.exterior.coords, dtype=float)
    for start, end in pairwise(coords):
        z1, z2 = roof_height(start, faces), roof_height(end, faces)
        if max(z1, z2) <= ground_z + 0.1:
            continue
        walls.append(
            np.asarray(
                [
                    [start[0], start[1], ground_z],
                    [end[0], end[1], ground_z],
                    [end[0], end[1], z2],
                    [start[0], start[1], z1],
                ],
                dtype=float,
            )
        )
    return walls

