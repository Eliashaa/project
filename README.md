# Model-driven LoD2 roof reconstruction

This project reconstructs LoD2 building models from one LAZ point cloud per
building and building geometry from FKB (or another vector source with the same
layers). It was developed for TBA4251 Programming in Geomatics.

The implementation uses deterministic RANSAC to identify roof planes, derives a
footprint from nearby boundary lines, splits it with structural roof lines,
assigns each cell to its best-supported plane, builds walls, and exports a valid
CityGML 2.0 model. Compared with the initial prototype, paths are configurable,
failures are reported per building, geometry and CRS inputs are validated, and
quality metrics are written to CSV.

## Method

```text
LAZ points ──► validate/filter ──► planar RANSAC ───────────────┐
                                                                ▼
FKB layers ──► spatial selection ──► footprint + split lines ──► cells
                                                                │
                           CityGML ◄── walls ◄── 3D roof faces ◄─┘
                               │
                               └──► CSV metrics + diagnostic figures
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

From the project directory, run the supplied sample layout with:

```bash
reconstruct-roofs --allow-missing-crs
```

The CLI reads `data/sample_roofdata_50/` and requires an FKB GML or
GeoPackage in `data/fkb_data/` or via `--fkb`. A `.gfs` file describes
the schema only. The FKB workflow uses mapped roof edges and structural
lines. When there are no usable structural lines, the footprint is one cell.
Adjacent roof faces share seam elevations in the export. If matching those
elevations bends a face, CityGML stores planar triangles within that roof surface.
For an approximate preview from the LAZ files alone, use `--lidar-only`.
That mode estimates a hull footprint and infers splits from plane intersections.
The bundled Trondheim LAZ files lack CRS metadata. The example command assumes
they use the same coordinates as the supplied Trondheim FKB dataset.

To supply paths explicitly:

```bash
reconstruct-roofs \
  --point-cloud-dir /path/to/sample_roofdata_50 \
  --fkb /path/to/Basisdata_5001_Trondheim_5972_FKB-Bygning_GML.gml \
  --output results
```

Use `--limit 3` while developing and `--help` for all options. Generated models,
figures, a `summary.csv`, and a machine-readable `run.json` are placed below the
output directory. A nonzero exit status means one or more buildings failed.

## Expected input

- LAZ/LAS files contain projected `x, y, z` coordinates. Each file represents a
  single roof point cloud.
- The vector dataset contains `Takkant`, `Mønelinje`, and `Bygningslinje`
  layers. Ridge/building-line layers are optional; `Takkant` is required.
- Point clouds and vector data must use the same projected CRS. LAS CRS metadata
  is checked when available; use `--allow-missing-crs` only for known data.

## Development

```bash
pytest
ruff check .
```

See [docs/method.md](docs/method.md) for algorithm details, limitations, and the
recommended experiment/report structure.

