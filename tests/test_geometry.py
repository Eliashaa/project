import numpy as np
from shapely.geometry import LineString, Polygon

from roof_reconstruction.config import GeometryConfig
from roof_reconstruction.geometry import assign_cells, split_at_plane_intersections, split_footprint
from roof_reconstruction.models import Plane


def test_split_and_lift_gable_roof():
    footprint = Polygon([(0, 0), (10, 0), (10, 6), (0, 6)])
    cells = split_footprint(footprint, [LineString([(5, 0), (5, 6)])], 0.5)
    assert len(cells) == 2

    left_xy = np.array([(x, y) for x in np.linspace(0.5, 4.5, 5) for y in np.linspace(0.5, 5.5, 5)])
    right_xy = left_xy.copy()
    right_xy[:, 0] += 5
    points = np.vstack(
        (np.column_stack((left_xy, 5 + left_xy[:, 0])), np.column_stack((right_xy, 15 - right_xy[:, 0])))
    )
    planes = [
        Plane(np.array([-1, 0, 1]) / np.sqrt(2), -5 / np.sqrt(2), np.arange(25), 0),
        Plane(np.array([1, 0, 1]) / np.sqrt(2), -15 / np.sqrt(2), np.arange(25, 50), 0),
    ]
    faces = assign_cells(cells, planes, points, GeometryConfig(min_cell_points=3))

    assert len(faces) == 2
    assert {face.plane_index for face in faces} == {0, 1}
    assert all(np.isfinite(face.coordinates).all() for face in faces)
    inferred = split_at_plane_intersections(footprint, planes, points, GeometryConfig())
    assert len(inferred) == 2
    assert {face.plane_index for face in assign_cells(inferred, planes, points, GeometryConfig())} == {0, 1}

