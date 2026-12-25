import cv2
import numpy as np
import pytest
from scipy.stats import kendalltau

from ai_guardian.benchmark import moving_pair, run_benchmark
from ai_guardian.motion import full_search_sad, krcds, motion_features


def texture(rng, size=(160, 120)):
    coarse = rng.uniform(40, 200, (10, 13)).astype(np.float32)
    return cv2.resize(coarse, size, interpolation=cv2.INTER_CUBIC).clip(0, 255)


def test_identical_frames_stop_at_zero(rng):
    image = texture(rng)
    field = krcds(image, image)
    assert not field.vectors.any()
    assert field.evaluations == field.sad.size  # one look per block, no search


def test_recovers_global_translation(rng):
    big = texture(rng, (240, 200))
    reference, current = big[40:160, 40:200], big[44:164, 37:197]
    field = krcds(current, reference)
    inner = field.vectors[1:-1, 1:-1].reshape(-1, 2)
    assert (np.abs(inner - (-3, 4)).max(1) <= 1).mean() > 0.9


def test_reported_tau_matches_scipy(rng):
    """The vectorised tau-b must equal the textbook statistic, ties included."""
    current = np.round(texture(rng) / 16) * 16
    reference = np.roll(current, 3, axis=1)
    field = krcds(current, reference, zero_sad=-1, zero_tau=2)
    a, b = (cv2.GaussianBlur(x.astype(np.float32), (5, 5), 1.2) for x in (current, reference))
    grid = np.round((np.arange(5) + 0.5) * 16 / 5 - 0.5).astype(int)
    for row, col in [(1, 2), (3, 5), (5, 8)]:
        dx, dy = field.vectors[row, col]
        y, x = row * 16, col * 16
        pa = a[np.ix_(y + grid, x + grid)].ravel()
        pb = b[np.ix_(y + dy + grid, x + dx + grid)].ravel()
        assert field.tau[row, col] == pytest.approx(kendalltau(pa, pb).statistic, abs=1e-5)


def test_exposure_change_is_not_motion(rng):
    image = texture(rng)
    brighter = image * 1.2 + 10
    assert (krcds(brighter, image).vectors != 0).any(-1).mean() < 0.05
    # Plain SAD is fooled by the same change.
    assert (full_search_sad(brighter, image, search_range=7).vectors != 0).any(-1).mean() > 0.5


def test_sensor_noise_on_a_plain_wall_is_not_motion(rng):
    wall = np.full((120, 160), 120.0)
    a, b = (wall + rng.normal(0, 5, wall.shape) for _ in range(2))
    assert motion_features(krcds(a, b))["motion_moving"] < 0.05


def test_vectors_stay_inside_image_and_range(rng):
    a, b = rng.uniform(0, 255, (2, 96, 128))
    field = krcds(a, b, search_range=6)
    assert np.abs(field.vectors).max() <= 6
    ys, xs = np.mgrid[0:6, 0:8] * 16
    assert (xs + field.vectors[..., 0] >= 0).all() and (xs + field.vectors[..., 0] <= 112).all()
    assert (ys + field.vectors[..., 1] >= 0).all() and (ys + field.vectors[..., 1] <= 80).all()


def test_bad_input():
    with pytest.raises(ValueError):
        krcds(np.zeros((32, 32)), np.zeros((32, 48)))
    with pytest.raises(ValueError):
        krcds(np.zeros((8, 8)), np.zeros((8, 8)))


def test_full_search_finds_true_patch_motion(rng):
    current, reference, truth = moving_pair(rng, 5)
    field = full_search_sad(current, reference, search_range=5)
    assert np.abs(field.vectors - truth)[4:12, 6:14].max() <= 1


def test_benchmark_shows_the_saving():
    rows = {(r["condition"], r["method"]): r for r in run_benchmark(pairs=4)}
    fast, full = rows["clean", "KRCDS"], rows["clean", "full search SAD"]
    assert fast["candidates_per_block"] < full["candidates_per_block"] / 5
    assert fast["patch_within_1px"] > 0.75
