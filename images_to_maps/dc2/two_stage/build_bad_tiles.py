"""Flag mosaic tiles whose NPE summaries are unusable (two-stage plan, step 4, after the summaries).

Both fold NPEs fail on crops whose images are blank (e.g. the east edge of tract 4023: no sources,
NaN PSF parameters) and on a few crops near very bright objects: the posterior SD explodes (up
to the log-SD clamp) and the mean is far off. Such tiles are excluded from stage 2: they are
marked as belonging to no region (no summaries shown, not scored, not used to fit the
standardizer), like tiles outside the mosaic.

Two rules, each on a tract's 108 x 108 native tiles:

1. SD rule, on the native per-tract summaries (``summaries.native_dir``): a native tile is
   flagged if, in any of the 12 channels, its posterior SD exceeds ``bad_tiles.sd_factor`` times
   that channel's median SD over all native tiles of all tracts. A flag spreads to the whole
   4 x 4 interior of the crop the tile came from (the failures are per crop: a blank or saturated
   image).
2. Noise rule (``bad_tiles.noise_tolerance``; skipped if null), on the crops' pixel noise
   (``scan_crop_noise``): a crop's 4 x 4 interior is flagged if, in any band, the robust noise
   of its whole image differs from that band's median over all crops of all tracts by more than
   the tolerance (as a fraction), or is not finite. This catches shallow or blank imaging at the
   edge of the simulation whether or not the NPE's SD reacts to it.

A mosaic tile is excluded if any of its area-resampling points falls in a flagged native tile of
its owning tract (the same points as ``resample_area``), so no excluded native value leaks into a
kept mosaic tile through the area weighting.

Writes ``bad_tiles.output``: ``bad`` (H, W) bool on the mosaic; ``native_flag`` (n_tracts, 108,
108), the union of the rules, and ``native_flag_sd``, ``native_flag_noise`` (all False if the
noise rule is skipped); ``tracts``, ``sd_median`` (12,), ``sd_factor``, ``noise_median``
(bands,; NaN if skipped), ``noise_tolerance`` (NaN if skipped).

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


def noise_flags(noise: dict, tolerance: float):
    """(flags {tract: (108, 108) bool}, per-band median noise) from per-crop image noise.

    ``noise``: {tract: (27, 27, bands)} robust pixel noise of each crop's whole image.
    """
    median = np.nanmedian(
        np.concatenate([n.reshape(-1, n.shape[-1]) for n in noise.values()]), 0
    )
    flags = {}
    for t, n in noise.items():
        if n.shape[:2] != (NATIVE_TILES // CROP_INTERIOR,) * 2:
            raise ValueError(f"tract {t}: crop noise of shape {n.shape}")
        with np.errstate(invalid="ignore", divide="ignore"):
            deviation = np.abs(n / median - 1)
        crop = ~(deviation <= tolerance).all(-1)  # also flags non-finite noise
        flags[t] = np.repeat(np.repeat(crop, CROP_INTERIOR, 0), CROP_INTERIOR, 1)
    return flags, median


def read_crop_noise(noise_dir, tracts) -> dict:
    out = {}
    for t in tracts:
        path = Path(noise_dir) / f"tract_{t}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"no crop noise for tract {t}: run scan_crop_noise ({path})"
            )
        out[t] = np.load(path)["noise_image"].astype(np.float64)
    return out


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    geo = np.load(cfg.truth.geometry)
    owner, region = geo["owner"], geo["region"]
    tracts = sorted(set(np.unique(owner)) - {-1})
    native = {t: read_native(list(cfg.summaries.native_dirs), t) for t in tracts}
    flags_sd, median = native_flags(native, cfg.bad_tiles.sd_factor)
    tolerance = cfg.bad_tiles.get("noise_tolerance")
    if tolerance is None:
        flags_noise = {t: np.zeros_like(f) for t, f in flags_sd.items()}
        noise_median = np.full(1, np.nan)
    else:
        flags_noise, noise_median = noise_flags(
            read_crop_noise(cfg.crop_noise.dir, tracts), float(tolerance)
        )
    flags = {t: flags_sd[t] | flags_noise[t] for t in tracts}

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
        native_flag_sd=np.stack([flags_sd[t] for t in tracts]),
        native_flag_noise=np.stack([flags_noise[t] for t in tracts]),
        tracts=np.array(tracts),
        sd_median=median,
        sd_factor=cfg.bad_tiles.sd_factor,
        noise_median=noise_median,
        noise_tolerance=np.nan if tolerance is None else float(tolerance),
    )
    LOGGER.info("per-channel median SD: %s", np.array2string(median, precision=4))
    LOGGER.info(
        "noise rule: %s; per-band median noise %s",
        "skipped" if tolerance is None else f"tolerance {float(tolerance):g}",
        np.array2string(noise_median, precision=4),
    )
    for t in tracts:
        if flags[t].any() or bad[owner == t].any():
            LOGGER.info(
                "tract %d: crops flagged %d (SD rule %d, noise rule %d, both %d); "
                "%d mosaic tiles excluded",
                t,
                flags[t].sum() // CROP_INTERIOR**2,
                flags_sd[t].sum() // CROP_INTERIOR**2,
                flags_noise[t].sum() // CROP_INTERIOR**2,
                (flags_sd[t] & flags_noise[t]).sum() // CROP_INTERIOR**2,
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
