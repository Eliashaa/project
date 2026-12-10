import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from roof_reconstruction.config import ReconstructionConfig, SegmentationConfig
from roof_reconstruction.pipeline import RoofReconstructor


def test_pipeline_reconstructs_synthetic_flat_roof():
    rng = np.random.default_rng(42)
    xy = rng.uniform((0.2, 0.2), (9.8, 5.8), (120, 2))
    points = np.column_stack((xy, 7 + 0.05 * xy[:, 0]))
    boundary_lines = [
        LineString([(0, 0), (10, 0)]),
        LineString([(10, 0), (10, 6)]),
        LineString([(10, 6), (0, 6)]),
        LineString([(0, 6), (0, 0)]),
    ]
    empty = gpd.GeoDataFrame(geometry=[], crs="EPSG:25832")
    layers = {
        "boundary": gpd.GeoDataFrame(geometry=boundary_lines, crs="EPSG:25832"),
        "ridge": empty,
        "building_line": empty,
    }
    config = ReconstructionConfig(
        segmentation=SegmentationConfig(min_inliers=40, iterations=100, max_planes=2)
    )

    result = RoofReconstructor(layers, config).reconstruct(points, "synthetic")

    assert len(result.faces) == 1
    assert len(result.walls) == 4
    assert result.metrics["roof_coverage"] == 1.0
    assert result.metrics["roof_rmse"] < 1e-10
    assert result.metrics["footprint_repaired"] == 0

    boundary_lines[-1] = LineString([(0, 6), (0, 0.2)])
    layers["boundary"] = gpd.GeoDataFrame(geometry=boundary_lines, crs="EPSG:25832")
    repaired = RoofReconstructor(layers, config).reconstruct(points, "synthetic-open")
    assert repaired.footprint.equals(result.footprint)
    assert repaired.metrics["footprint_repaired"] == 1

