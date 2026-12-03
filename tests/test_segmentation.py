import numpy as np

from roof_reconstruction.config import SegmentationConfig
from roof_reconstruction.segmentation import segment_planes


def test_segment_planes_finds_two_deterministic_roof_faces():
    rng = np.random.default_rng(10)
    left_xy = rng.uniform((-5, -4), (0, 4), (150, 2))
    right_xy = rng.uniform((0, -4), (5, 4), (150, 2))
    left = np.column_stack((left_xy, 8 + 0.3 * left_xy[:, 0]))
    right = np.column_stack((right_xy, 8 - 0.3 * right_xy[:, 0]))
    points = np.vstack((left, right))
    points[:, 2] += rng.normal(0, 0.01, len(points))
    config = SegmentationConfig(distance_threshold=0.04, min_inliers=80, iterations=400)

    first, leftover = segment_planes(points, config)
    second, _ = segment_planes(points, config)

    assert len(first) == 2
    assert len(leftover) < 10
    assert [plane.indices.tolist() for plane in first] == [plane.indices.tolist() for plane in second]
    assert max(plane.rmse for plane in first) < 0.02
    distances = np.column_stack(
        [np.abs(points @ plane.normal + plane.offset) for plane in first]
    )
    for index, plane in enumerate(first):
        assert np.all(distances[plane.indices].argmin(axis=1) == index)
        assert np.all(distances[plane.indices, index] <= config.distance_threshold)


def test_segment_planes_rejects_bad_shape():
    with np.testing.assert_raises_regex(ValueError, "shape"):
        segment_planes(np.ones((4, 2)))

