import numpy as np
import pytest

from ai_guardian.segmentation import dbs_kmeans, segmentation_features


def stripes(colours, noise, rng):
    image = np.zeros((40, 20 * len(colours), 3), float)
    for i, colour in enumerate(colours):
        image[:, i * 20 : (i + 1) * 20] = colour
    return np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_finds_number_of_colours(k, rng):
    colours = [(20, 20, 220), (220, 40, 20), (30, 200, 40), (235, 235, 235)][:k]
    seg = dbs_kmeans(stripes(colours, 4, rng), position_weight=0)
    assert seg.k == k
    assert seg.scores[seg.k] == min(seg.scores.values())
    for i in range(k):  # every stripe is one region
        part = seg.labels[:, i * 20 : (i + 1) * 20]
        assert (part == part[0, 0]).mean() > 0.99


def test_position_separates_equal_colours(rng):
    image = np.full((40, 90, 3), 30, np.uint8)
    image[:, 40:50] = (230, 230, 230)
    by_colour = dbs_kmeans(image, (2, 2), position_weight=0)
    by_place = dbs_kmeans(image, (3, 3), position_weight=60)
    assert by_colour.labels[20, 15] == by_colour.labels[20, 75]
    assert by_place.labels[20, 15] != by_place.labels[20, 75]


def test_flat_image_is_one_region():
    seg = dbs_kmeans(np.full((20, 20, 3), 90, np.uint8))
    assert seg.k == 1 and segmentation_features(seg) == {"seg_k": 1.0, "seg_entropy": 0.0}


def test_rejects_wrong_input():
    with pytest.raises(ValueError):
        dbs_kmeans(np.zeros((10, 10, 3)))
    with pytest.raises(ValueError):
        dbs_kmeans(np.zeros((10, 10, 3), np.uint8), k_range=(1, 3))
