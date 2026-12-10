import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from roof_reconstruction.footprints import footprint_from_lines, repair_footprint


def test_repair_closes_lidar_supported_missing_edge():
    lines = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (8, 0), (8, 3), (0, 3)])]
    )
    points = np.array([[0, 0, 5], [8, 0, 5], [8, 3, 5], [0, 3, 5]])
    assert footprint_from_lines(lines, points) is None
    repaired = repair_footprint(lines, points, 1, 0.25)
    assert repaired is not None
    assert repaired.area == 24


def test_repair_rejects_missing_edge_unsupported_by_lidar():
    lines = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (8, 0), (8, 3), (0, 3)])]
    )
    points = np.array([[2, 0, 5], [8, 0, 5], [8, 3, 5], [2, 3, 5]])
    assert repair_footprint(lines, points, 1, 0.25) is None
