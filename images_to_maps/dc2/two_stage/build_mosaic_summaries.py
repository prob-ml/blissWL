"""Map the per-tract NPE summaries onto the mosaic (two-stage plan, step 4).

Each mosaic tile takes the summaries of its owning tract (``mosaic.ownership``), by one of

* ``nearest``: the owner's native tile containing the mosaic tile centre (values unchanged);
* ``area``: the area-weighted mean of the owner's native tiles under the mosaic tile (means
  averaged; SDs as the square root of the area-weighted variance).

Shear is then rotated into the grid frame by psi at the tile centre: means as spin-2 values;
variances of the two components (taken as independent, as in the mean-field NPE) as
var1' = c^2 var1 + s^2 var2, var2' = s^2 var1 + c^2 var2 with c = cos 2 psi, s = sin 2 psi.

Writes ``summaries.output``: ``mean``, ``log_sd`` (H, W, 12; NaN on unowned tiles), ``source``
(H, W) index into ``sources`` (the NPE of each tile), ``method``.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.build_mosaic_summaries summaries.resample=nearest
"""

import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    MosaicGrid,
    Ownership,
    load_tract_wcs,
    resample_area,
    resample_nearest,
)

LOGGER = logging.getLogger("build_mosaic_summaries")


def read_native(dirs, tract):
    for d in dirs:
        p = Path(d) / f"tract_{tract}.npz"
        if p.exists():
            return np.load(p)
    raise FileNotFoundError(f"no summaries for tract {tract} in {dirs}")


def rotate_summaries(mean, var, psi):
    """Rotate shear means and variances (channels 0-3 shear_1, 4-7 shear_2) by psi."""
    c, s = np.cos(2 * psi)[..., None], np.sin(2 * psi)[..., None]
    mean, var = mean.copy(), var.copy()
    g1, g2 = mean[..., 0:4].copy(), mean[..., 4:8].copy()
    mean[..., 0:4], mean[..., 4:8] = g1 * c - g2 * s, g1 * s + g2 * c
    v1, v2 = var[..., 0:4].copy(), var[..., 4:8].copy()
    var[..., 0:4], var[..., 4:8] = c**2 * v1 + s**2 * v2, s**2 * v1 + c**2 * v2
    return mean, var


def mosaic_summaries(geo, tract_wcs, native: dict, method: str):
    """(mean, var) on the mosaic, before shear rotation."""
    grid = MosaicGrid.from_json(geo["grid"])
    own = Ownership(geo["owner"], geo["native_row"], geo["native_col"])
    means = {t: d["mean"].astype(np.float64) for t, d in native.items()}
    variances = {
        t: np.exp(2 * d["log_sd"].astype(np.float64)) for t, d in native.items()
    }
    if method == "nearest":
        return resample_nearest(own, means), resample_nearest(own, variances)
    if method == "area":
        return (
            resample_area(grid, own, tract_wcs, means),
            resample_area(grid, own, tract_wcs, variances),
        )
    raise ValueError(f"unknown resampling method {method}")


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    geo = np.load(cfg.truth.geometry)
    tracts = sorted(set(np.unique(geo["owner"])) - {-1})
    tract_wcs = load_tract_wcs(tracts, cache=Path(cfg.paths.tract_wcs))
    dirs = list(cfg.summaries.native_dirs)
    native = {t: read_native(dirs, t) for t in tracts}
    mean, var = mosaic_summaries(geo, tract_wcs, native, cfg.summaries.resample)
    mean, var = rotate_summaries(mean, var, geo["psi"])
    sources = sorted(
        {str(d["source"]) if "source" in d else "unknown" for d in native.values()}
    )
    source = np.full(geo["owner"].shape, -1, np.int8)
    for t, d in native.items():
        source[geo["owner"] == t] = sources.index(
            str(d["source"]) if "source" in d else "unknown"
        )
    owned = geo["owner"] >= 0
    if not (
        np.isfinite(mean[owned]).all()
        and np.isfinite(var[owned]).all()
        and (var[owned] > 0).all()
    ):
        raise ValueError("non-finite or non-positive summaries on owned tiles")
    out = Path(cfg.summaries.output)
    np.savez(
        out,
        mean=mean.astype(np.float32),
        log_sd=(0.5 * np.log(var)).astype(np.float32),
        source=source,
        sources=np.array(sources),
        method=np.array(cfg.summaries.resample),
        native_dirs=np.array(dirs),
    )
    LOGGER.info("wrote %s (%s; NPE sources %s)", out, cfg.summaries.resample, sources)


if __name__ == "__main__":
    main()
