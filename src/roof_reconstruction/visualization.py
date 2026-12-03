"""Lightweight diagnostic plots for report figures and failure analysis."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .models import ReconstructionResult


def plot_diagnostic(points: np.ndarray, result: ReconstructionResult, path: str | Path) -> None:
    fig, axis = plt.subplots(figsize=(8, 8))
    axis.scatter(points[:, 0], points[:, 1], s=1, c="0.8", label="input")
    colours = plt.get_cmap("tab10")
    for index, plane in enumerate(result.planes):
        segment = points[plane.indices]
        axis.scatter(segment[:, 0], segment[:, 1], s=2, color=colours(index % 10))
    x, y = result.footprint.exterior.xy
    axis.plot(x, y, color="black", linewidth=2, label="footprint")
    for index, face in enumerate(result.faces):
        xy = face.coordinates[:, :2]
        closed = np.vstack((xy, xy[0]))
        axis.plot(closed[:, 0], closed[:, 1], linewidth=1.5, label="roof faces" if index == 0 else None)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(result.building_id)
    axis.set_xlabel("Easting [m]")
    axis.set_ylabel("Northing [m]")
    axis.legend(loc="best")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

