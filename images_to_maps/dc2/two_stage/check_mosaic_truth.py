"""Gates for the mosaic truth (two-stage plan, step 2).

1. Agreement with the native per-tract truth (the cached tile maps, ``truth`` in the NPE
   summary files). Per tract and redshift bin, on the tract's cell: mean and SD of convergence;
   the correlation with the area-weighted resampled native truth over all tiles (``r_area``); and
   the correlation on mosaic tiles whose centre lies within 0.15 tile of a native tile centre
   (nearly the same tile; ``r_close``, NaN when a tract has no such tiles).
2. Shear frame. Kaiser-Squires of the mosaic truth convergence gives grid-frame shear. In blocks
   along the strip, the angle that best rotates the unrotated (local west/north) catalog shear
   onto it, phi = arg(sum gamma_KS conj(gamma_local)) / 2, must equal the mean psi of the block.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.check_mosaic_truth \
        +native_dirs=[/nfs/turbo/lsa-regier/scratch/twhit/two_stage_eval/npe_summaries,images_to_maps/results/dc2/two_stage/npe_summaries]
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    MosaicGrid,
    Ownership,
    load_tract_wcs,
    native_index,
    resample_area,
    shear_to_grid,
)
from images_to_maps.dc2.two_stage.field_flow import shear_from_kappa

LOGGER = logging.getLogger("check_mosaic_truth")


def native_truth(dirs, tract):
    for d in dirs:
        p = Path(d) / f"tract_{tract}.npz"
        if p.exists():
            return np.load(p)["truth"].astype(np.float64)
    raise FileNotFoundError(f"no native truth for tract {tract} in {dirs}")


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan")


def gate_native(geo, truth, dirs, tract_wcs):
    owner, nr, nc = geo["owner"], geo["native_row"], geo["native_col"]
    grid, own = MosaicGrid.from_json(geo["grid"]), Ownership(owner, nr, nc)
    rows = []
    for t in sorted(set(np.unique(owner)) - {-1}):
        nat = native_truth(dirs, int(t))
        area = resample_area(
            grid, own, {int(t): tract_wcs[int(t)]}, {int(t): nat[..., 8:12]}
        )
        m = owner == t
        kap_m = truth[m][:, 8:12]
        ir, ic = native_index(nr[m]), native_index(nc[m])
        kap_n_cell = nat[ir, ic][
            :, 8:12
        ]  # native truth on the same cell (nearest tiles)
        close = np.hypot(nr[m] - ir, nc[m] - ic) < 0.15
        r = [corr(kap_m[close, b], kap_n_cell[close, b]) for b in range(4)]
        r_area = [corr(kap_m[:, b], area[m][:, b]) for b in range(4)]
        rows.append(
            {
                "tract": int(t),
                "n_close": int(close.sum()),
                "mean_mosaic": np.nanmean(kap_m, 0).tolist(),
                "mean_native": kap_n_cell.mean(0).tolist(),
                "sd_ratio": (np.nanstd(kap_m, 0) / kap_n_cell.std(0)).tolist(),
                "r_close": r,
                "r_area": r_area,
            }
        )
    return rows


def complex_corr(x, y):
    """Real part of the normalized inner product of two complex fields."""
    return float(
        np.real(np.vdot(x, y)) / np.sqrt(np.vdot(x, x).real * np.vdot(y, y).real)
    )


def gate_shear(geo, truth, n_blocks=8):
    owned = geo["owner"] >= 0
    rows_any = np.flatnonzero(owned.any(1))
    cols_any = np.flatnonzero(owned.any(0))
    r0, r1, c0, c1 = rows_any[0], rows_any[-1] + 1, cols_any[0], cols_any[-1] + 1
    psi = geo["psi"][r0:r1, c0:c1]
    own = owned[r0:r1, c0:c1]
    kap = truth[r0:r1, c0:c1, 8:12].transpose(2, 0, 1)
    g_ks = shear_from_kappa(
        np.where(np.isfinite(kap), kap, 0.0)
    )  # (4, H, W) grid frame
    g1, g2 = truth[r0:r1, c0:c1, 0:4], truth[r0:r1, c0:c1, 4:8]
    l1, l2 = shear_to_grid(g1, g2, -psi[..., None])  # back to the local frame
    g_loc = (l1 + 1j * l2).transpose(2, 0, 1)
    g_grid = (g1 + 1j * g2).transpose(2, 0, 1)
    # interior: at least 20 tiles from any unowned tile (KS edge effects)
    from scipy import ndimage

    interior = ndimage.binary_erosion(own, iterations=20)
    edges = np.linspace(0, own.shape[1], n_blocks + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = interior.copy()
        m[:, :a] = False
        m[:, b:] = False
        if m.sum() < 500:
            continue
        res = {
            "cols": [int(a + c0), int(b + c0)],
            "n": int(m.sum()),
            "psi_deg": float(np.degrees(psi[m].mean())),
        }
        phis, r_grid, r_loc = [], [], []
        for k in range(4):
            ks, loc, grd = g_ks[k][m], g_loc[k][m], g_grid[k][m]
            ok = np.isfinite(loc) & np.isfinite(grd)
            phis.append(
                float(np.degrees(np.angle(np.sum(ks[ok] * np.conj(loc[ok]))) / 2))
            )
            r_grid.append(complex_corr(ks[ok], grd[ok]))
            r_loc.append(complex_corr(ks[ok], loc[ok]))
        res.update(phi_deg=phis, r_grid=r_grid, r_local=r_loc)
        out.append(res)
    return out


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    geo = np.load(cfg.truth.geometry)
    truth = np.load(cfg.truth.output)["truth"].astype(np.float64)
    tract_wcs = load_tract_wcs(
        sorted(set(np.unique(geo["owner"])) - {-1}), cache=Path(cfg.paths.tract_wcs)
    )
    report = {
        "native": gate_native(geo, truth, list(cfg.native_dirs), tract_wcs),
        "shear": gate_shear(geo, truth),
    }
    path = Path(cfg.paths.output) / "check_mosaic_truth.json"
    path.write_text(json.dumps(report, indent=1))
    n = report["native"]
    LOGGER.info(
        "native gate: r_area min %.4f; r_close min %.4f (%d tracts without close tiles); "
        "|mean diff| max %.2e; sd ratio range %.4f-%.4f",
        np.nanmin([x["r_area"] for x in n]),
        np.nanmin([x["r_close"] for x in n]),
        sum(x["n_close"] < 3 for x in n),
        max(
            max(abs(a - b) for a, b in zip(x["mean_mosaic"], x["mean_native"]))
            for x in n
        ),
        min(min(x["sd_ratio"]) for x in n),
        max(max(x["sd_ratio"]) for x in n),
    )
    for s in report["shear"]:
        LOGGER.info(
            "shear gate cols %s: psi %+.2f deg, fitted phi %s, r_grid %s, r_local %s",
            s["cols"],
            s["psi_deg"],
            np.round(s["phi_deg"], 2).tolist(),
            np.round(s["r_grid"], 3).tolist(),
            np.round(s["r_local"], 3).tolist(),
        )
    LOGGER.info("wrote %s", path)


if __name__ == "__main__":
    main()
