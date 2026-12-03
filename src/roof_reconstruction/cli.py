"""Command-line interface for batch roof reconstruction."""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from .citygml import write_citygml
from .config import ReconstructionConfig
from .io import load_point_cloud, load_vector_layers, point_cloud_files, validate_crs
from .pipeline import ReconstructionError, RoofReconstructor
from .visualization import plot_diagnostic


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--point-cloud-dir", type=Path, default=Path("data/sample_roofdata_50"))
    result.add_argument("--fkb", type=Path, help="FKB GML/GeoPackage dataset")
    result.add_argument(
        "--lidar-only", action="store_true", help="Use approximate footprints without FKB"
    )
    result.add_argument("--output", type=Path, default=Path("results"))
    result.add_argument("--limit", type=int, help="Process at most this many files")
    result.add_argument("--ground-z", type=float, help="Fixed base elevation for every building")
    result.add_argument("--distance-threshold", type=float, default=0.12)
    result.add_argument("--min-inliers", type=int, default=40)
    result.add_argument("--seed", type=int, default=4251)
    result.add_argument("--allow-missing-crs", action="store_true")
    result.add_argument("--no-plots", action="store_true")
    return result


def _configuration(args) -> ReconstructionConfig:
    config = ReconstructionConfig()
    segmentation = replace(
        config.segmentation,
        distance_threshold=args.distance_threshold,
        min_inliers=args.min_inliers,
        seed=args.seed,
    )
    walls = replace(config.walls, ground_z=args.ground_z)
    return replace(config, segmentation=segmentation, walls=walls)


def _write_summary(rows: list[dict], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> int:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least one")
    config = _configuration(args)
    vector_path = args.fkb
    if args.lidar_only and vector_path is not None:
        raise ValueError("--lidar-only and --fkb cannot be used together")
    if vector_path is None and not args.lidar_only:
        folder = Path("data/fkb_data")
        candidates = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".gml", ".gpkg"}) if folder.is_dir() else []
        if len(candidates) > 1:
            raise ValueError("Multiple FKB datasets found; select one with --fkb")
        vector_path = next(iter(candidates), None)
        if vector_path is None:
            raise FileNotFoundError(
                "No FKB geometry in data/fkb_data. Add the matching .gml or pass --fkb. "
                "The .gfs file is only a schema. Use --lidar-only for approximate previews."
            )
    if vector_path and vector_path.suffix.lower() == ".gfs":
        raise ValueError("--fkb requires a .gml or .gpkg dataset; .gfs only describes its schema")
    layers = load_vector_layers(vector_path) if vector_path else None
    if layers is None:
        print("Using approximate LiDAR hull footprints (--lidar-only).", file=sys.stderr)
    files = point_cloud_files(args.point_cloud_dir)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise FileNotFoundError(f"No LAS/LAZ files found in {args.point_cloud_dir}")

    reconstructor = RoofReconstructor(layers, config)
    rows: list[dict] = []
    failures = 0
    for path in files:
        started = time.perf_counter()
        try:
            points, las_crs = load_point_cloud(path)
            crs = layers["boundary"].crs if layers else las_crs
            if layers:
                validate_crs(las_crs, crs, args.allow_missing_crs)
            elif crs is not None and not crs.is_projected:
                raise ValueError("Point cloud must use projected coordinates")
            result = reconstructor.reconstruct(points, path.stem)
            srs_name = crs.to_string() if crs else None
            write_citygml(result, args.output / "citygml" / f"{path.stem}.gml", srs_name)
            if not args.no_plots:
                plot_diagnostic(points, result, args.output / "plots" / f"{path.stem}.png")
            row = {"building_id": path.stem, "status": "ok", **result.metrics}
            print(f"{path.name}: {len(result.faces)} roof faces")
        except (OSError, ValueError, ReconstructionError) as error:
            failures += 1
            row = {"building_id": path.stem, "status": "failed", "error": str(error)}
            print(f"{path.name}: failed: {error}", file=sys.stderr)
        row["runtime_seconds"] = round(time.perf_counter() - started, 3)
        rows.append(row)

    _write_summary(rows, args.output)
    manifest = {
        "configuration": asdict(config),
        "processed": len(rows),
        "failed": failures,
        "input_directory": str(args.point_cloud_dir.resolve()),
        "vector_dataset": str(vector_path.resolve()) if vector_path else None,
        "footprint_source": "fkb" if layers else "lidar_hull",
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError) as error:
        parser().error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

