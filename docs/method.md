# Method and evaluation notes

## Motivation

LoD2 building models preserve the characteristic shape of a roof while staying
compact enough for city-scale analysis. Combining LiDAR observations with an
authoritative footprint is more stable than reconstructing topology from either
source alone: the point cloud supplies elevations and slopes, while FKB supplies
clean boundary and structural lines.

## Processing steps

1. Read finite XYZ coordinates and reject files with too few points.
2. Centre coordinates for numerical stability and repeatedly extract planes
   with deterministic RANSAC. Refit accepted planes using total least squares.
3. Spatially select FKB lines using the point-cloud hull, polygonize `Takkant`,
   and choose the candidate with the greatest cloud overlap.
4. Clip mapped ridge and building lines to the footprint. Bridge dangling
   endpoints only when a nearby line or footprint edge is within the snap
   tolerance and ahead of the endpoint. Polygonize the resulting network into
   roof cells.
5. Assign each cell to the plane having the strongest buffered point support.
   Lift every 2D vertex analytically onto that plane.
6. Merge adjacent cells assigned to the same plane and generate vertical walls
   down to an estimated or configured ground elevation.
7. Export CityGML and report coverage, plane residuals, unused-point ratio, and
   counts of faces and walls.

## Experiments

For a report, include at least a gable, hip, and complex/multi-part roof. Show a
successful and a failed or weak reconstruction. Record input point count, plane
count, roof coverage, residual RMSE, and runtime. Discuss sparse observations,
vegetation/outliers, incomplete FKB topology, CRS mismatches, and the sensitivity
of RANSAC thresholds. The program's `summary.csv` supplies the numeric results;
diagnostic figures show observations, plane segments, footprint, and faces.

## Limitations

The model assumes planar roof faces and one building per point-cloud file.
Ground elevation inferred from roof-only clouds is heuristic; supply
`--ground-z` when terrain/building-base data are available. Holes and detached
footprint parts are retained where possible, but highly fragmented FKB linework
may need preprocessing.

