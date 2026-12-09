"""Calibration of map posterior samples on the tile grid, per tile and after Gaussian smoothing.

A posterior calibrated per tile can be miscalibrated at the scales a map is looked at: if the
samples' errors are correlated differently from the truth's, smoothing changes their spread
and the truth's distance from them differently. Following BayesianSky's footprint benchmark,
coverage is therefore also scored after smoothing samples and truth with the same Gaussian.

Smoothing uses normalized convolution over the valid region (``smooth``), so tiles near the
edge of the map average only the tiles that exist, and it is applied to the whole map before
the evaluation region is cut out.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

TILE_ARCMIN = 0.853


def fwhm_to_sigma_tiles(fwhm_arcmin: float) -> float:
    return fwhm_arcmin / (2 * np.sqrt(2 * np.log(2))) / TILE_ARCMIN


def smooth(
    maps: np.ndarray, sigma_tiles: float, valid: np.ndarray | None = None
) -> np.ndarray:
    """Gaussian-smooth the last two axes, normalized by the smoothed valid mask (no edge bias)."""
    if sigma_tiles == 0:
        return maps
    valid = np.ones(maps.shape[-2:]) if valid is None else valid.astype(float)
    sig = (0,) * (maps.ndim - 2) + (sigma_tiles, sigma_tiles)
    num = gaussian_filter(np.where(valid, maps, 0.0), sig, mode="constant")
    den = gaussian_filter(valid, (sigma_tiles, sigma_tiles), mode="constant")
    return num / np.where(den > 0, den, np.nan)


def interval_hits(samples: np.ndarray, truth: np.ndarray, level: float) -> np.ndarray:
    """Boolean map: truth inside the equal-tailed ``level`` interval of the samples (axis 0)."""
    lo, hi = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return (truth >= lo) & (truth <= hi)


def block_bootstrap_se(
    hits: np.ndarray, block: int, n_boot: int = 2000, seed: int = 0
) -> float:
    """Standard error of the mean of a 2-D boolean map, resampling square blocks of tiles."""
    h, w = hits.shape
    nb_r, nb_c = h // block, w // block
    means = (
        hits[: nb_r * block, : nb_c * block]
        .reshape(nb_r, block, nb_c, block)
        .mean(axis=(1, 3))
        .ravel()
    )
    rng = np.random.default_rng(seed)
    boots = means[rng.integers(len(means), size=(n_boot, len(means)))].mean(1)
    return float(boots.std())


def smoothed_coverage(
    samples: np.ndarray,
    truth: np.ndarray,
    region: tuple[slice, slice],
    fwhm_arcmin: float,
    levels=(0.5, 0.9),
    block: int = 12,
) -> dict:
    """Coverage of equal-tailed intervals after smoothing at ``fwhm_arcmin`` (0 = per tile).

    ``samples`` (S, H, W) and ``truth`` (H, W) cover the whole map; smoothing is done on the
    whole map and coverage is scored on ``region``. Returns {level: (coverage, block-bootstrap
    standard error)}.
    """
    sigma = fwhm_to_sigma_tiles(fwhm_arcmin) if fwhm_arcmin else 0.0
    s = smooth(samples, sigma)[(slice(None), *region)]
    t = smooth(truth, sigma)[region]
    out = {}
    for level in levels:
        hits = interval_hits(s, t, level)
        out[level] = (float(hits.mean()), block_bootstrap_se(hits, block))
    return out


def spread_skill(
    samples: np.ndarray, truth: np.ndarray, region, fwhm_arcmin: float
) -> float:
    """MSE of the smoothed posterior mean over the mean smoothed posterior variance (1 if calibrated)."""
    sigma = fwhm_to_sigma_tiles(fwhm_arcmin) if fwhm_arcmin else 0.0
    s = smooth(samples, sigma)[(slice(None), *region)]
    t = smooth(truth, sigma)[region]
    return float(((s.mean(0) - t) ** 2).mean() / s.var(0, ddof=1).mean())
