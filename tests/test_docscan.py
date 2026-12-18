import json

import cv2
import numpy as np
import pytest

from docscan.__main__ import main
from docscan.detect import detect_contour, detect_ensemble, detect_hough, detect_segment
from docscan.geometry import boundary_score, edge_map, order_corners, paperness
from docscan.metrics import SUCCESS_PX, corner_errors, page_fidelity, wilson_interval
from docscan.rectify import rectify, to_scan
from docscan.synth import PAGE_H, PAGE_W, SCENE_H, SCENE_W, make_scene

EASY = dict(tilt_deg=10.0, roll_deg=5.0, noise_sigma=0.0, shadow=False, occluder=False, distractor=False)


def test_scene_is_deterministic():
    a, b = make_scene(3), make_scene(3)
    assert np.array_equal(a.image, b.image)
    assert np.allclose(a.corners, b.corners)
    assert a.image.shape == (SCENE_H, SCENE_W, 3)


def test_ground_truth_corners_are_inside_the_frame():
    for seed in range(20):
        c = make_scene(seed).corners
        assert (c[:, 0] > 0).all() and (c[:, 0] < SCENE_W).all()
        assert (c[:, 1] > 0).all() and (c[:, 1] < SCENE_H).all()


def test_corner_error_ignores_start_corner_and_winding():
    truth = np.float32([[100, 100], [400, 110], [390, 500], [90, 480]])
    assert corner_errors(np.roll(truth, 2, axis=0), truth).max() == pytest.approx(0)
    assert corner_errors(truth[::-1], truth).max() == pytest.approx(0)
    assert np.isinf(corner_errors(None, truth)).all()


def test_order_corners_is_clockwise_from_top_left():
    pts = np.float32([[300, 400], [10, 20], [310, 15], [5, 390]])
    assert np.allclose(order_corners(pts), [[10, 20], [310, 15], [300, 400], [5, 390]])


def test_wilson_interval_contains_estimate_and_stays_in_unit_range():
    for k, n in ((0, 10), (10, 10), (37, 50)):
        lo, hi = wilson_interval(k, n)
        assert 0 <= lo <= k / n <= hi <= 1


@pytest.mark.parametrize("detector", [detect_contour, detect_segment, detect_hough, detect_ensemble])
def test_every_detector_handles_most_easy_pages(detector):
    hits = 0
    for seed in range(20, 28):
        scene = make_scene(seed, **EASY)
        hits += corner_errors(detector(scene.image), scene.corners).max() <= SUCCESS_PX
    assert hits >= 6  # at least 6 of 8 clean, mildly tilted photos


def test_ensemble_finds_every_easy_page():
    for seed in range(20, 28):
        scene = make_scene(seed, **EASY)
        assert corner_errors(detect_ensemble(scene.image), scene.corners).max() <= SUCCESS_PX


def test_boundary_score_prefers_true_outline_over_an_inner_rectangle():
    scene = make_scene(20, **EASY)
    paper, edges = paperness(scene.image), edge_map(scene.image)
    center = scene.corners.mean(axis=0)
    inner = center + 0.6 * (scene.corners - center)  # a quad well inside the page
    assert boundary_score(paper, edges, scene.corners) > boundary_score(paper, edges, inner)


def test_rectifying_with_true_corners_recovers_the_page():
    scene = make_scene(5, **EASY)
    assert page_fidelity(scene.image, scene.corners, scene.corners, scene.page) > 0.5
    warped = rectify(scene.image, scene.corners, size=(PAGE_W, PAGE_H))
    scan = to_scan(warped)
    assert scan.shape == (PAGE_H, PAGE_W)
    assert set(np.unique(scan)) <= {0, 255}
    assert 0.5 < (scan == 255).mean() < 0.99  # mostly white paper, some ink


def test_cli_benchmark_smoke(tmp_path):
    assert main(["benchmark", "--n", "6", "--sweep-n", "1", "--jobs", "1", "--out", str(tmp_path)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert set(metrics["methods"]) == {"ensemble", "contour", "segment", "hough"}
    assert (tmp_path / "figures" / "success_rates.png").exists()


def test_cli_scan_on_a_photo(tmp_path):
    photo = tmp_path / "photo.jpg"
    cv2.imwrite(str(photo), make_scene(20, **EASY).image)
    out = tmp_path / "scan.png"
    assert main(["scan", str(photo), "--out", str(out)]) == 0
    assert cv2.imread(str(out), cv2.IMREAD_GRAYSCALE) is not None
