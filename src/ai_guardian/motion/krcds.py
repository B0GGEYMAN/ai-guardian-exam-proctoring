"""Kendall Rank Correlated Diamond Search (KRCDS) block motion estimation.

Our formulation of the idea named in the paper:

* every block is searched with the classic large -> small diamond pattern;
* a candidate is scored by Kendall's tau-b between a subsampled grid of
  lightly smoothed pixel intensities in the current and reference block. Tau depends only on the
  *ordering* of intensities, so exposure and gain changes barely affect it;
* on flat blocks the ordering is mostly noise, so the score fades towards the
  sum of absolute differences (SAD) there; SAD also breaks ties elsewhere;
* blocks that already match at zero displacement stop immediately.

All blocks are searched together with NumPy, so there is no per-block loop.
A vector (dx, dy) points from the current block to its match in the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# (dx, dy); the centre comes first so that ties keep the current position.
LDSP = np.array([(0, 0), (0, -2), (-1, -1), (1, -1), (-2, 0), (2, 0), (-1, 1), (1, 1), (0, 2)])
SDSP = np.array([(0, 0), (0, -1), (-1, 0), (1, 0), (0, 1)])


@dataclass
class MotionField:
    """Result of a block search. Block-shaped arrays are (rows, cols[, 2])."""

    vectors: np.ndarray  # (dx, dy) in pixels
    tau: np.ndarray  # Kendall tau-b at the chosen match
    sad: np.ndarray  # mean absolute difference at the chosen match
    evaluations: int  # number of (block, candidate) comparisons
    block: int


def _as_gray(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3:
        frame = frame[..., :3] @ np.array([0.114, 0.587, 0.299])  # BGR
    if frame.ndim != 2:
        raise ValueError("expected a grey or BGR image")
    return frame.astype(np.float32)


def _origins(shape: tuple[int, int], block: int) -> tuple[np.ndarray, int, int]:
    rows, cols = shape[0] // block, shape[1] // block
    if rows == 0 or cols == 0:
        raise ValueError(f"image {shape} is smaller than one {block}px block")
    ys, xs = np.mgrid[0:rows, 0:cols] * block
    return np.stack([xs.ravel(), ys.ravel()], axis=1), rows, cols


def _pair_signs(values: np.ndarray, i: np.ndarray, j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signs of all pairwise differences and the count of untied pairs."""
    signs = np.sign(values[..., i] - values[..., j])
    return signs, np.abs(signs).sum(-1)


def krcds(
    current: np.ndarray,
    reference: np.ndarray,
    block: int = 16,
    search_range: int = 15,
    samples: int = 5,
    zero_sad: float = 2.0,
    zero_tau: float = 0.97,
    flat_contrast: float = 6.0,
    min_gain: float = 0.03,
    max_iterations: int = 24,
) -> MotionField:
    """Estimate block motion between two equally sized frames.

    ``samples`` is the side of the pixel grid used for tau (5 -> 25 pixels, 300
    pairs). A block is declared static when its zero-displacement SAD is at most
    ``zero_sad`` or its tau is at least ``zero_tau`` on a textured block. A moved
    block must beat its zero-displacement cost by ``min_gain``, otherwise sensor
    noise on plain walls would look like motion.
    """
    cur, ref = _as_gray(current), _as_gray(reference)
    if cur.shape != ref.shape:
        raise ValueError("frames must have the same shape")
    if not 2 <= samples <= block:
        raise ValueError("samples must be between 2 and the block size")
    height, width = cur.shape
    origin, rows, cols = _origins(cur.shape, block)
    n = len(origin)

    grid = np.round((np.arange(samples) + 0.5) * block / samples - 0.5).astype(int)
    pick_y, pick_x = np.repeat(grid, samples), np.tile(grid, samples)
    # Light smoothing keeps sensor noise from scrambling the intensity order.
    smooth_cur, smooth_ref = (cv2.GaussianBlur(x, (5, 5), 1.2) for x in (cur, ref))
    i, j = np.triu_indices(len(pick_x), 1)

    # Every possible reference block as a cheap view, indexed by its corner.
    windows = np.lib.stride_tricks.sliding_window_view(ref, (block, block))
    blocks = np.lib.stride_tricks.sliding_window_view(cur, (block, block))[
        origin[:, 1], origin[:, 0]
    ].reshape(n, -1)
    cur_signs, cur_untied = _pair_signs(
        smooth_cur[origin[:, 1:] + pick_y, origin[:, :1] + pick_x], i, j
    )
    # Contrast after smoothing, so that noise does not count as texture.
    contrast = np.lib.stride_tricks.sliding_window_view(smooth_cur, (block, block))[
        origin[:, 1], origin[:, 0]
    ].std(axis=(1, 2))
    tau_weight = contrast**2 / (contrast**2 + flat_contrast**2)

    evaluations = 0

    def score(idx: np.ndarray, vectors: np.ndarray):
        """Cost, tau and SAD for ``vectors`` (len(idx), candidates, 2)."""
        nonlocal evaluations
        corner = origin[idx][:, None, :] + vectors
        valid = (
            (corner >= 0).all(-1)
            & (corner[..., 0] <= width - block)
            & (corner[..., 1] <= height - block)
            & (np.abs(vectors) <= search_range).all(-1)
        )
        evaluations += int(valid.sum())
        x = np.clip(corner[..., 0], 0, width - block)
        y = np.clip(corner[..., 1], 0, height - block)
        patches = windows[y, x].reshape(len(idx), vectors.shape[1], -1)
        sad = np.abs(patches - blocks[idx][:, None, :]).mean(-1)
        signs, untied = _pair_signs(smooth_ref[y[..., None] + pick_y, x[..., None] + pick_x], i, j)
        concordance = (signs @ cur_signs[idx][:, :, None])[..., 0]
        norm = np.sqrt(untied * cur_untied[idx][:, None])
        tau = np.divide(concordance, norm, out=np.zeros_like(concordance), where=norm > 0)
        weight = tau_weight[idx][:, None]
        sad_term = np.minimum(sad / 64.0, 1.0)
        cost = weight * (1 - tau) / 2 + (1 - weight) * sad_term
        # Prefer lower SAD, then shorter vectors, between near-equal candidates.
        cost = cost + 0.02 * sad_term + 1e-5 * np.abs(vectors).sum(-1)
        return np.where(valid, cost, np.inf), tau, sad

    best = np.zeros((n, 2), dtype=int)
    everyone = np.arange(n)
    cost0, tau0, sad0 = score(everyone, best[:, None, :])
    best_tau, best_sad = tau0[:, 0].copy(), sad0[:, 0].copy()
    static = (best_sad <= zero_sad) | ((best_tau >= zero_tau) & (contrast > flat_contrast))
    moving = everyone[~static]

    best_cost = cost0[:, 0].copy()

    def step(idx: np.ndarray, pattern: np.ndarray) -> np.ndarray:
        """Move each block to its best candidate; return who left the centre."""
        candidates = best[idx][:, None, :] + pattern[None]
        cost, tau, sad = score(idx, candidates)
        choice = cost.argmin(axis=1)
        take = np.arange(len(idx))
        best[idx] = candidates[take, choice]
        best_cost[idx] = cost[take, choice]
        best_tau[idx], best_sad[idx] = tau[take, choice], sad[take, choice]
        return choice != 0

    active = moving
    for _ in range(max_iterations):
        if len(active) == 0:
            break
        active = active[step(active, LDSP)]
    if len(moving):
        step(moving, SDSP)
    weak = best_cost > cost0[:, 0] - min_gain
    best[weak], best_tau[weak], best_sad[weak] = 0, tau0[weak, 0], sad0[weak, 0]

    return MotionField(
        best.reshape(rows, cols, 2),
        best_tau.reshape(rows, cols),
        best_sad.reshape(rows, cols),
        evaluations,
        block,
    )


def full_search_sad(
    current: np.ndarray, reference: np.ndarray, block: int = 16, search_range: int = 15
) -> MotionField:
    """Exhaustive SAD search: the reference baseline for the benchmark."""
    cur, ref = _as_gray(current), _as_gray(reference)
    if cur.shape != ref.shape:
        raise ValueError("frames must have the same shape")
    height, width = cur.shape
    origin, rows, cols = _origins(cur.shape, block)
    cur = cur[: rows * block, : cols * block]
    padded = np.pad(ref, search_range, mode="edge")
    offsets = np.arange(-search_range, search_range + 1)
    best_cost = np.full(len(origin), np.inf)
    best = np.zeros((len(origin), 2), dtype=int)
    evaluations = 0
    for dy in offsets:
        for dx in offsets:
            corner = origin + (dx, dy)
            valid = (corner >= 0).all(1) & (corner[:, 0] <= width - block) & (
                corner[:, 1] <= height - block
            )
            evaluations += int(valid.sum())
            y, x = dy + search_range, dx + search_range
            diff = np.abs(cur - padded[y : y + cur.shape[0], x : x + cur.shape[1]])
            sad = diff.reshape(rows, block, cols, block).mean((1, 3)).ravel()
            cost = np.where(valid, sad + 1e-5 * (abs(dx) + abs(dy)), np.inf)
            better = cost < best_cost
            best_cost[better] = cost[better]
            best[better] = (dx, dy)
    return MotionField(
        best.reshape(rows, cols, 2),
        np.full((rows, cols), np.nan),
        best_cost.reshape(rows, cols),
        evaluations,
        block,
    )


def motion_compensate(reference: np.ndarray, field: MotionField) -> np.ndarray:
    """Rebuild the current frame from reference blocks (for PSNR)."""
    ref, b = _as_gray(reference), field.block
    rows, cols = field.vectors.shape[:2]
    out = np.empty((rows * b, cols * b), np.float32)
    for r in range(rows):
        for c in range(cols):
            dx, dy = field.vectors[r, c]
            y, x = r * b + dy, c * b + dx
            out[r * b : (r + 1) * b, c * b : (c + 1) * b] = ref[y : y + b, x : x + b]
    return out


def motion_features(field: MotionField) -> dict[str, float]:
    """Summarise a field: speed, spread, moving share, coherence, match quality."""
    v = field.vectors.reshape(-1, 2).astype(float)
    speed = np.hypot(v[:, 0], v[:, 1])
    total = speed.sum()
    return {
        "motion_mean": float(speed.mean()),
        "motion_p95": float(np.percentile(speed, 95)),
        "motion_moving": float((speed >= 1).mean()),
        # 1 when every moving block goes the same way, near 0 for random motion.
        "motion_coherence": float(np.hypot(*v.sum(0)) / total) if total > 0 else 0.0,
        "motion_tau": float(field.tau.mean()),
    }
