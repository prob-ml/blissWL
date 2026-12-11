"""Flag mosaic tiles whose NPE summaries are unusable (two-stage plan, step 4, after the summaries).

Both fold NPEs fail on crops whose images are blank (e.g. the east edge of tract 4023: no sources,
NaN PSF parameters) and on a few crops near very bright objects: the posterior SD explodes (up
to the log-SD clamp) and the mean is far off. Such tiles are excluded from stage 2: they are
marked as belonging to no region (no summaries shown, not scored, not used to fit the
standardizer), like tiles outside the mosaic.

Rule, on the native per-tract summaries (``summaries.native_dir``):

1. a native tile is flagged if, in any of the 12 channels, its posterior SD exceeds
   ``bad_tiles.sd_factor`` times that channel's median SD over all native tiles of all tracts;
2. a flag spreads to the whole 4 x 4 interior of the crop the tile came from (the failures are
   per crop: a blank or saturated image);
3. a mosaic tile is excluded if any of its area-resampling points falls in a flagged native tile
   of its owning tract (the same points as ``resample_area``), so no excluded native value leaks
   into a kept mosaic tile through the area weighting.

Writes ``bad_tiles.output``: ``bad`` (H, W) bool on the mosaic, ``native_flag`` (n_tracts, 108,
108) after step 2, ``tracts``, ``sd_median`` (12,), ``sd_factor``.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.build_bad_tiles
"""

import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    NATIVE_TILES,
    REGION_CODES,
    MosaicGrid,
    Ownership,
    load_tract_wcs,
    resample_area,
)
from images_to_maps.dc2.two_stage.build_mosaic_summaries import read_native

LOGGER = logging.getLogger("build_bad_tiles")
CROP_INTERIOR = 4  # interior tiles per crop side (stitched crop interiors)


def native_flags(native: dict, sd_factor: float):
    """(flags {tract: (108, 108) bool}, per-channel median SD) from native summaries."""
    sds = {t: np.exp(d["log_sd"].astype(np.float64)) for t, d in native.items()}
    median = np.median(np.concatenate([s.reshape(-1, 12) for s in sds.values()]), 0)
    flags = {}
    for t, s in sds.items():
        f = (s > sd_factor * median).any(-1)
        k = NATIVE_TILES // CROP_INTERIOR
        crop = f.reshape(k, CROP_INTERIOR, k, CROP_INTERIOR).any(axis=(1, 3))
        flags[t] = np.repeat(np.repeat(crop, CROP_INTERIOR, 0), CROP_INTERIOR, 1)
    return flags, median


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    geo = np.load(cfg.truth.geometry)
    owner, region = geo["owner"], geo["region"]
    tracts = sorted(set(np.unique(owner)) - {-1})
    native = {t: read_native(list(cfg.summaries.native_dirs), t) for t in tracts}
    flags, median = native_flags(native, cfg.bad_tiles.sd_factor)

    grid = MosaicGrid.from_json(geo["grid"])
    own = Ownership(owner, geo["native_row"], geo["native_col"])
    tract_wcs = load_tract_wcs(tracts, cache=Path(cfg.paths.tract_wcs))
    frac = resample_area(
        grid, own, tract_wcs, {t: f[..., None].astype(float) for t, f in flags.items()}
    )[..., 0]
    bad = (owner >= 0) & (np.nan_to_num(frac) > 0)

    out = Path(cfg.bad_tiles.output)
    np.savez(
        out,
        bad=bad,
        native_flag=np.stack([flags[t] for t in tracts]),
        tracts=np.array(tracts),
        sd_median=median,
        sd_factor=cfg.bad_tiles.sd_factor,
    )
    LOGGER.info("per-channel median SD: %s", np.array2string(median, precision=4))
    for t in tracts:
        if flags[t].any() or bad[owner == t].any():
            LOGGER.info(
                "tract %d: %d native tiles flagged (%d crops); %d mosaic tiles excluded",
                t,
                flags[t].sum(),
                flags[t].sum() // CROP_INTERIOR**2,
                bad[owner == t].sum(),
            )
    LOGGER.info(
        "excluded mosaic tiles: %s of %d owned; wrote %s",
        {
            name: int((bad & (region == code)).sum())
            for name, code in REGION_CODES.items()
        },
        int((owner >= 0).sum()),
        out,
    )


if __name__ == "__main__":
    main()
