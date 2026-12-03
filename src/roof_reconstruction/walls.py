"""Construct vertical wall faces along a reconstructed footprint."""

from itertools import pairwise

import numpy as np
from shapely.geometry import LineString

from .models import RoofFace


def create_walls(footprint, faces: list[RoofFace], ground_z: float) -> list[np.ndarray]:
    """Drop each outer roof edge to ground using its exact roof elevations."""
    walls: list[np.ndarray] = []
    boundary = footprint.boundary.buffer(1e-6)
    for face in faces:
        coords = np.vstack((face.coordinates, face.coordinates[0]))
        for start, end in pairwise(coords):
            edge = LineString([start[:2], end[:2]])
            if not boundary.covers(edge) or min(start[2], end[2]) <= ground_z:
                continue
            walls.append(np.array([
                [start[0], start[1], ground_z],
                [end[0], end[1], ground_z],
                end,
                start,
            ]))
    return walls

