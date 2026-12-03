"""Input helpers for point clouds and FKB-compatible vector data."""

from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
from pyogrio.errors import DataLayerError


def load_point_cloud(path: str | Path) -> tuple[np.ndarray, object | None]:
    las = laspy.read(path)
    points = np.column_stack((las.x, las.y, las.z)).astype(np.float64)
    points = points[np.all(np.isfinite(points), axis=1)]
    if len(points) < 3:
        raise ValueError(f"{path}: fewer than three finite points")
    return points, las.header.parse_crs()


def point_cloud_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Point-cloud directory does not exist: {folder}")
    return sorted((*folder.glob("*.laz"), *folder.glob("*.las")))


def _read_optional_layer(path: Path, layer: str, crs):
    try:
        data = gpd.read_file(path, layer=layer, engine="pyogrio", force_2d=True)
    except (DataLayerError, ValueError):
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    if crs is not None and data.crs is not None and data.crs != crs:
        data = data.to_crs(crs)
    return data


def load_vector_layers(path: str | Path) -> dict[str, gpd.GeoDataFrame]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Vector dataset does not exist: {path}")
    boundary = gpd.read_file(path, layer="Takkant", engine="pyogrio", force_2d=True)
    if boundary.empty:
        raise ValueError("Takkant layer contains no features")
    if boundary.crs is not None and not boundary.crs.is_projected:
        raise ValueError("Vector data must use a projected CRS")
    return {
        "boundary": boundary,
        "ridge": _read_optional_layer(path, "Mønelinje", boundary.crs),
        "building_line": _read_optional_layer(path, "Bygningslinje", boundary.crs),
    }


def validate_crs(las_crs, vector_crs, allow_missing: bool = False) -> None:
    if las_crs is None or vector_crs is None:
        if allow_missing:
            return
        raise ValueError("CRS metadata is missing; pass --allow-missing-crs only if coordinates match")
    if las_crs != vector_crs:
        raise ValueError(f"CRS mismatch: point cloud uses {las_crs}, vectors use {vector_crs}")

