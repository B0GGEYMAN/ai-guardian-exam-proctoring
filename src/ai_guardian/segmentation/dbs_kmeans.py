"""Davies-Bouldin-Score-based K-Means (DBS-KM) image segmentation.

Our formulation: pixels are described by CIELAB colour plus weighted position,
K-Means is fitted on a pixel sample for each k in a range, and the k with the
lowest Davies-Bouldin score (compact, well-separated clusters) is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
from threadpoolctl import ThreadpoolController


@dataclass
class Segmentation:
    labels: np.ndarray  # (H, W) int32
    k: int
    score: float  # Davies-Bouldin score of the chosen k (0.0 when k == 1)
    scores: dict[int, float] = field(default_factory=dict)


@lru_cache(maxsize=1)
def _pools() -> ThreadpoolController:
    return ThreadpoolController()  # finding the loaded libraries is slow; do it once


def dbs_kmeans(
    image: np.ndarray,
    k_range: tuple[int, int] = (2, 7),
    position_weight: float = 15.0,
    max_samples: int = 1200,
    n_init: int = 2,
    seed: int = 0,
) -> Segmentation:
    """Segment a BGR uint8 image, choosing k in the inclusive ``k_range``.

    ``position_weight`` is how many LAB units the full image width or height is
    worth; 0 clusters on colour alone.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected a BGR uint8 image")
    low, high = k_range
    if low < 2 or high < low:
        raise ValueError("k_range must satisfy 2 <= low <= high")
    h, w = image.shape[:2]
    lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    if np.ptp(lab, axis=0).max() < 1.0:  # one flat colour: nothing to separate
        return Segmentation(np.zeros((h, w), np.int32), 1, 0.0)
    ys, xs = np.mgrid[0:h, 0:w]
    position = np.stack([xs.ravel() / w, ys.ravel() / h], axis=1) * position_weight
    pixels = np.hstack([lab, position]).astype(np.float64)

    rng = np.random.default_rng(seed)
    sample = pixels
    if len(pixels) > max_samples:
        sample = pixels[rng.choice(len(pixels), max_samples, replace=False)]

    scores: dict[int, float] = {}
    best: tuple[float, KMeans] | None = None
    distinct = len(np.unique(sample, axis=0))
    # These fits are tiny: on a busy machine, extra threads cost far more than they save.
    with _pools().limit(limits=1):
        for k in range(low, min(high, distinct - 1) + 1):
            model = KMeans(k, n_init=n_init, random_state=seed).fit(sample)
            scores[k] = float(davies_bouldin_score(sample, model.labels_))
            if best is None or scores[k] < best[0]:
                best = (scores[k], model)
    if best is None:
        return Segmentation(np.zeros((h, w), np.int32), 1, 0.0)
    score, model = best
    centres = model.cluster_centers_
    distance = ((pixels[:, None, :] - centres[None]) ** 2).sum(-1)
    labels = distance.argmin(1).reshape(h, w).astype(np.int32)
    return Segmentation(labels, model.n_clusters, score, scores)


def segmentation_features(seg: Segmentation) -> dict[str, float]:
    """Number of regions and the entropy of their areas (0 = one dominates)."""
    share = np.bincount(seg.labels.ravel(), minlength=seg.k) / seg.labels.size
    share = share[share > 0]
    entropy = -(share * np.log(share)).sum()
    return {
        "seg_k": float(seg.k),
        "seg_entropy": float(entropy / np.log(seg.k)) if seg.k > 1 else 0.0,
    }
