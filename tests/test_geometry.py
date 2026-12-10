import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, Polygon

from roof_reconstruction.config import GeometryConfig
from roof_reconstruction.geometry import (
    assign_cells,
    prepare_split_lines,
    split_at_plane_intersections,
    split_footprint,
    stitch_roof_faces,
)
from roof_reconstruction.models import Plane, RoofFace


def test_fkb_ridges_keep_mapped_junctions_and_bridge_only_short_gaps():
    footprint = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    main = LineString([(0, 5), (10, 5)])
    branch = LineString([(5, 5.1), (5, 10)])
    isolated = LineString([(2, 1), (2, 3)])
    layer = gpd.GeoDataFrame(geometry=[main, branch, isolated])
    lines = prepare_split_lines([layer], footprint, GeometryConfig())

    assert any(line.equals(branch) for line in lines)
    assert any(line.equals(isolated) for line in lines)
    assert any(line.equals(LineString([(5, 5.1), (5, 5)])) for line in lines)
    assert len(lines) == 4
    assert sorted(cell.area for cell in split_footprint(footprint, lines, 0.5)) == [25, 25, 50]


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


def test_stitch_inserts_shared_edge_vertex_and_equalizes_heights():
    left = np.array([[0, 0, 4], [1, 0, 4], [1, 2, 4], [0, 2, 4]])
    right = np.array([[1, 0, 4.2], [2, 0, 4.2], [2, 2, 4.2], [1, 2, 4.2], [1, 1, 4.2]])
    faces = [RoofFace(Polygon(ring[:, :2]), i, ring, 20, 0) for i, ring in enumerate((left, right))]
    stitched = stitch_roof_faces(faces)
    seams = [sorted(map(tuple, face.coordinates[face.coordinates[:, 0] == 1])) for face in stitched]
    np.testing.assert_allclose(seams[0], [(1, 0, 4.1), (1, 1, 4.1), (1, 2, 4.1)])
    assert seams[0] == seams[1]

