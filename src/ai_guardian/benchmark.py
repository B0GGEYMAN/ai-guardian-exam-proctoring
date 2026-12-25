"""KRCDS against exhaustive SAD search on frames with known motion."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .motion import full_search_sad, krcds
from .motion.krcds import motion_compensate

CONDITIONS = {
    "clean": (1.0, 0.0, 0.0),
    "noise (sd 4)": (1.0, 0.0, 4.0),
    "exposure x1.25 +12": (1.25, 12.0, 0.0),
    "exposure x1.25 +12, noise": (1.25, 12.0, 4.0),
}


def moving_pair(rng: np.random.Generator, max_shift: int, size=(320, 240), gain=1.0, offset=0.0,
                noise=0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(current, reference, true vectors): a textured patch moves over a textured wall."""
    w, h = size

    def texture(cells: int) -> np.ndarray:
        coarse = rng.uniform(40, 170, (cells * h // w + 2, cells)).astype(np.float32)
        return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)

    background, patch = texture(24), texture(20)
    pw, ph = 128, 128
    dx, dy = rng.integers(-max_shift, max_shift + 1, 2)
    x0, y0 = 96, 64  # block aligned in the current frame
    reference, current = background.copy(), background.copy()
    reference[y0 + dy : y0 + dy + ph, x0 + dx : x0 + dx + pw] = patch[:ph, :pw]
    current[y0 : y0 + ph, x0 : x0 + pw] = patch[:ph, :pw]
    current = current * gain + offset
    if noise:
        current = current + rng.normal(0, noise, current.shape)
        reference = reference + rng.normal(0, noise, reference.shape)
    truth = np.zeros((h // 16, w // 16, 2))
    truth[y0 // 16 : (y0 + ph) // 16, x0 // 16 : (x0 + pw) // 16] = (dx, dy)
    return np.clip(current, 0, 255), np.clip(reference, 0, 255), truth


def run_benchmark(pairs: int = 30, seed: int = 0, max_shift: int = 7) -> list[dict]:
    """Vector accuracy, reconstruction PSNR, work and time per condition."""
    rows = []
    for condition, (gain, offset, noise) in CONDITIONS.items():
        rng = np.random.default_rng(seed)
        data = [moving_pair(rng, max_shift, gain=gain, offset=offset, noise=noise) for _ in range(pairs)]
        for name, method in (("KRCDS", krcds), ("full search SAD", full_search_sad)):
            method(*data[0][:2], search_range=max_shift)  # warm up
            exact_moving, exact_still, psnr, work, seconds = [], [], [], [], []
            for current, reference, truth in data:
                begin = time.perf_counter()
                field = method(current, reference, search_range=max_shift)
                seconds.append(time.perf_counter() - begin)
                close = np.abs(field.vectors - truth).max(-1) <= 1
                moved = np.zeros(close.shape, bool)
                moved[4:12, 6:14] = True
                exact_moving.append(close[moved].mean())
                exact_still.append(close[~moved].mean())
                error = np.mean((motion_compensate(reference, field) - current) ** 2)
                psnr.append(10 * np.log10(255**2 / max(error, 1e-6)))
                work.append(field.evaluations / close.size)
            rows.append(
                {
                    "condition": condition, "method": name,
                    "patch_within_1px": float(np.mean(exact_moving)),
                    "still_within_1px": float(np.mean(exact_still)),
                    "psnr_db": float(np.mean(psnr)),
                    "candidates_per_block": float(np.mean(work)),
                    "ms_per_frame": 1000 * float(np.median(seconds)),
                }
            )
    return rows


def benchmark_markdown(rows: list[dict]) -> str:
    lines = [
        "| condition | method | moving blocks within 1 px | still blocks within 1 px | PSNR (dB) "
        "| candidates / block | ms / 320x240 frame |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['method']} | {r['patch_within_1px']:.1%} "
            f"| {r['still_within_1px']:.1%} | {r['psnr_db']:.1f} "
            f"| {r['candidates_per_block']:.1f} | {r['ms_per_frame']:.1f} |"
        )
    return "\n".join(lines) + "\n"
