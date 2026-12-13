"""Gates for the out-of-fold NPE summaries (two-stage plan, step 4).

1. Calibration by group of tracts. The standardized errors z = (truth - mean) / SD per field and
   redshift bin: variance, variance with |z| > 4 removed, fraction |z| > 4, and 90% coverage
   (|z| < 1.645). Groups (``tract_groups``): with cross-fitted NPEs, fold A, fold B and the test
   tracts; with a single stage-1 NPE, each tract goes to the stage-2 region holding most of its
   mosaic tiles (train, val, test, or none). Stage 2 is trained on some groups and tested on
   another, so these should agree.
2. Resampling. For each tract, the convergence power ratio P(mean) / P(truth) and r(l) of the NPE
   mean against truth, on the central 100 x 100 native tiles and on a 100 x 100 mosaic box at the
   tract centre, for both resampling methods. Reported as mosaic / native, averaged over tracts,
   per l bin (pooled the same way for both).

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.check_npe_summaries
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    REGION_CODES,
    FieldSplits,
    MosaicGrid,
    load_splits,
    load_tract_wcs,
)
from images_to_maps.dc2.spectra import TileSpectra
from images_to_maps.dc2.two_stage.build_mosaic_summaries import (
    mosaic_summaries,
    read_native,
)

LOGGER = logging.getLogger("check_npe_summaries")
BOX = 100
FIELDS = ("shear_1", "shear_2", "convergence")


def calibration(native: dict, tracts):
    z = np.stack(
        [
            (native[t]["truth"] - native[t]["mean"]) / np.exp(native[t]["log_sd"])
            for t in tracts
        ]
    ).reshape(-1, 12)
    out = {}
    for k, f in enumerate(FIELDS):
        zz = z[:, 4 * k : 4 * k + 4]
        clip = np.where(np.abs(zz) <= 4, zz, np.nan)
        out[f] = {
            "var_z": np.var(zz, 0).tolist(),
            "var_z_clip4": np.nanvar(clip, 0).tolist(),
            "frac_abs_z_gt4": (np.abs(zz) > 4).mean(0).tolist(),
            "coverage90": (np.abs(zz) < 1.6449).mean(0).tolist(),
        }
    return out


def spectra_stats(sp, w, mean, truth):
    """Per bin: (P_mean, P_truth, C_cross) for convergence maps (n, n, 4)."""
    out = []
    for b in range(4):
        ft, fm = sp.tapered_fft(truth[..., b], w), sp.tapered_fft(mean[..., b], w)
        out.append(
            [
                sp.binned_cross_spectrum(fm, fm, w),
                sp.binned_cross_spectrum(ft, ft, w),
                sp.binned_cross_spectrum(ft, fm, w),
            ]
        )
    return np.array(out)  # (4, 3, n_ell)


def resampling(geo, tract_wcs, native, mosaic_truth, methods=("nearest", "area")):
    grid = MosaicGrid.from_json(geo["grid"])
    d0 = TileSpectra(BOX, BOX)
    sp = TileSpectra(
        BOX,
        BOX,
        ell_min=d0.ell_fundamental,
        ell_max=2 * d0.ell_nyquist / 3,
        n_bins=11,
        min_modes_per_bin=1,
    )
    w = sp.tukey_window(0.1)
    lo = (108 - BOX) // 2
    stats = {"native": 0.0, **{m: 0.0 for m in methods}}
    used = []
    mosaics = {m: mosaic_summaries(geo, tract_wcs, native, m)[0] for m in methods}
    for t, w_t in tract_wcs.items():
        r0, c0 = (int(round(float(v))) for v in grid.world_to_grid(*w_t.wcs.crval))
        sl = (slice(r0 - BOX // 2, r0 + BOX // 2), slice(c0 - BOX // 2, c0 + BOX // 2))
        mt = mosaic_truth[sl][..., 8:12]
        if mt.shape[:2] != (BOX, BOX) or not np.isfinite(mt).all():
            continue
        nat = native[t]
        nb = (slice(lo, lo + BOX), slice(lo, lo + BOX))
        stats["native"] = stats["native"] + spectra_stats(
            sp, w, nat["mean"][nb][..., 8:12], nat["truth"][nb][..., 8:12]
        )
        ok = True
        for m in methods:
            mm = mosaics[m][sl][..., 8:12]
            ok &= bool(np.isfinite(mm).all())
            stats[m] = stats[m] + spectra_stats(sp, w, mm, mt)
        if not ok:
            raise ValueError(f"tract {t}: non-finite resampled means in the box")
        used.append(int(t))

    def summary(s):
        p_m, p_t, c = s[:, 0], s[:, 1], s[:, 2]
        return {
            "power_ratio": (p_m / p_t).tolist(),
            "r": (c / np.sqrt(p_m * p_t)).tolist(),
        }

    res = {
        "ell": sp.ell_centers.tolist(),
        "tracts": used,
        "native": summary(stats["native"]),
    }
    for m in methods:
        res[m] = summary(stats[m])
        res[m + "_over_native"] = {
            k: (np.array(res[m][k]) / np.array(res["native"][k])).tolist()
            for k in ("power_ratio", "r")
        }
    return res


def tract_groups(splits, geo, tracts) -> dict[str, list[int]]:
    """Groups of tracts for the calibration gate (module docstring)."""
    if isinstance(splits, FieldSplits):
        names = ["none"] + sorted(
            REGION_CODES, key=REGION_CODES.get
        )  # codes -1, 0, 1, 2
        groups = {name: [] for name in names}
        for t in tracts:
            codes = geo["region"][geo["owner"] == t].astype(int) + 1
            groups[names[np.bincount(codes, minlength=4).argmax()]].append(int(t))
        return groups
    return {
        "fold_A": [t for t in tracts if splits.fold_of(t) == "A"],
        "fold_B": [t for t in tracts if splits.fold_of(t) == "B"],
        "test": [t for t in tracts if splits.region_of(t) == "test"],
    }


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits = load_splits(Path(cfg.paths.splits))
    geo = np.load(cfg.truth.geometry)
    tracts = sorted(set(np.unique(geo["owner"])) - {-1})
    tract_wcs = load_tract_wcs(tracts, cache=Path(cfg.paths.tract_wcs))
    native = {t: read_native(list(cfg.summaries.native_dirs), t) for t in tracts}
    groups = {g: ts for g, ts in tract_groups(splits, geo, tracts).items() if ts}
    LOGGER.info("calibration groups: %s", {g: len(ts) for g, ts in groups.items()})
    report = {"calibration": {g: calibration(native, ts) for g, ts in groups.items()}}
    report["groups"] = groups
    truth = np.load(cfg.truth.output)["truth"].astype(np.float64)
    report["resampling"] = resampling(geo, tract_wcs, native, truth)
    path = Path(cfg.paths.output) / "check_npe_summaries.json"
    path.write_text(json.dumps(report, indent=1))
    for g, c in report["calibration"].items():
        k = c["convergence"]
        LOGGER.info(
            "%s convergence: var_z_clip4 %s, coverage90 %s",
            g,
            np.round(k["var_z_clip4"], 3).tolist(),
            np.round(k["coverage90"], 3).tolist(),
        )
    rs = report["resampling"]
    LOGGER.info(
        "resampling, %d tracts; l %s",
        len(rs["tracts"]),
        np.round(rs["ell"]).astype(int).tolist(),
    )
    for m in ("nearest", "area"):
        for k in ("power_ratio", "r"):
            LOGGER.info(
                "  %s / native %s (bin 1..4 rows):\n%s",
                m,
                k,
                np.round(rs[m + "_over_native"][k], 3),
            )
    LOGGER.info("wrote %s", path)


if __name__ == "__main__":
    main()
