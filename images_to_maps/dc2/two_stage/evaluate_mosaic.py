"""Score samples on the test region of the mosaic (two-stage plan, step 6).

Inputs are ``sample_mosaic`` files (one per model; posterior or prior samples over the same box);
``npe_baseline`` adds independent per-tile draws from the NPE summaries of the box (``B1``).

Scored on the largest axis-aligned rectangle of test tiles in the box (Tukey taper 0.1), per
redshift bin, for convergence and for Kaiser-Squires shear (each sample's convergence over the
whole sampled box, zero on invalid tiles, compared with the grid-frame true shear):

* spectra (as the multi-tract study): truth tt, samples ss (mean over samples), cross ts, mean mm,
  truth-mean tm, residual res = P(truth - mean), spread spr = P(sample - mean) (S+1)/(S-1);
* metrics: power ratio ss/tt, spread-skill res/spr, r of samples ts/sqrt(ss tt), r of the mean,
  mean power ratio mm/tt;
* l bins: ``spectra.adaptive_edges`` (the results notebooks' bins): every mode from the
  rectangle's fundamental to the Nyquist multipole, each bin with >= ``min_modes`` modes, at
  least one fundamental wide and with edge ratio >= ``min_ratio``. Metrics are reported on all
  bins; band statistics use the bins centred below 2/3 Nyquist (``keep``): above it the true maps
  have almost no power and the ratios depend on the taper;
* uncertainty: leave-one-block-out jackknife over ``blocks`` x ``blocks`` sub-rectangles (each
  scored on the same l bins; bins below a block's fundamental get no SE);
* tract-sized check: the disjoint 108 x 108 boxes in the rectangle with the multi-tract study's
  bins (fundamental 234 to 2/3 Nyquist, 11 bins), pooled, with a jackknife over boxes;
* bands: D l < 234, C 234-630, B 630-3200, A >= 3200; D(X vs Y) = band mean of
  |ln theta_Y| - |ln theta_X| (positive: X closer to 1), with the block jackknife SE.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.evaluate_mosaic +evaluate.models.B2=<samples.npz> \
        evaluate.output=<report.json>
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

from images_to_maps.dc2.spectra import TileSpectra, adaptive_edges
from images_to_maps.dc2.two_stage.datamodule import TEST
from images_to_maps.dc2.two_stage.field_flow import shear_from_kappa

LOGGER = logging.getLogger("evaluate_mosaic")
TAPER = 0.1
KEYS = ("tt", "ss", "ts", "mm", "tm", "res", "spr")
BANDS = {"D": (0, 234), "C": (234, 630), "B": (630, 3200), "A": (3200, np.inf)}
TRACT_BOX = 108


def largest_rectangle(mask: np.ndarray):
    """(row0, row1, col0, col1), exclusive ends, of the largest all-True axis-aligned rectangle."""
    h = np.zeros(mask.shape[1], int)
    best = (0, None)
    for r in range(mask.shape[0]):
        h = np.where(mask[r], h + 1, 0)
        stack = []
        for c in range(len(h) + 1):
            cur = h[c] if c < len(h) else 0
            start = c
            while stack and stack[-1][1] >= cur:
                s0, hh = stack.pop()
                if hh * (c - s0) > best[0]:
                    best = (hh * (c - s0), (r - hh + 1, r + 1, s0, c))
                start = s0
            stack.append((start, cur))
    return best[1]


def spectra_grid(ny, nx, ell_min, ell_max, n_bins, min_width):
    return TileSpectra(
        ny,
        nx,
        ell_min=ell_min,
        ell_max=ell_max,
        n_bins=n_bins,
        min_width=min_width,
        min_modes_per_bin=1,
    )


def binned_spectra(samples, truth, sp, w):
    """samples (S, n, m) real or complex, truth (n, m): the KEYS spectra on all bins of ``sp``."""

    def allbins(p2d):  # radial_bin without the keep mask
        return np.array(
            [p2d[msk].mean() if msk.any() else np.nan for msk in sp.ell_masks_all]
        )

    norm = sp.tile_slen_rad**2 / (sp.ny * sp.nx * np.mean(w**2))
    c = lambda a, b: allbins(np.real(np.conj(a) * b)) * norm  # noqa: E731
    n_s = samples.shape[0]
    mean = samples.mean(0)
    ft, fm = sp.tapered_fft(truth, w), sp.tapered_fft(mean, w)
    out = {
        "tt": c(ft, ft),
        "mm": c(fm, fm),
        "tm": c(ft, fm),
        "res": c(ft - fm, ft - fm),
    }
    ss = ts = spr = 0.0
    for x in samples:
        fx = sp.tapered_fft(x, w)
        ss, ts, spr = ss + c(fx, fx), ts + c(ft, fx), spr + c(fx - fm, fx - fm)
    out["ss"], out["ts"] = ss / n_s, ts / n_s
    out["spr"] = spr / n_s * (n_s + 1) / (n_s - 1)
    return out


def metrics(s):
    """Metric arrays from (summed) spectra dicts; each (..., n_ell)."""
    return {
        "power_ratio": s["ss"] / s["tt"],
        "spread_skill": s["res"] / s["spr"],
        "r_samples": s["ts"] / np.sqrt(s["ss"] * s["tt"]),
        "r_mean": s["tm"] / np.sqrt(s["mm"] * s["tt"]),
        "mean_power_ratio": s["mm"] / s["tt"],
    }


def jackknife(blocks: list[dict], f):
    """Leave-one-out SE of f(sum of block spectra); blocks: list of KEYS dicts."""
    n = len(blocks)
    total = {k: sum(b[k] for b in blocks) for k in KEYS}
    loo = np.array([f({k: total[k] - b[k] for k in KEYS}) for b in blocks])
    return np.sqrt((n - 1) / n * np.sum((loo - loo.mean(0)) ** 2, 0))


def field_bin(samples, truth, b, field, rect, chunk=20):
    """(samples (S, ny, nx), truth (ny, nx)) of one field and bin on the rectangle.

    Kaiser-Squires shear is computed over the whole sampled box (zero on invalid tiles), in
    chunks of samples, then cropped.
    """
    sl = (slice(rect[0], rect[1]), slice(rect[2], rect[3]))
    if field == "convergence":
        return samples[:, b][(slice(None), *sl)], truth[..., 8 + b][sl]
    g = np.concatenate(
        [
            shear_from_kappa(samples[i : i + chunk, b])[(slice(None), *sl)]
            for i in range(0, samples.shape[0], chunk)
        ]
    )
    return g, (truth[..., b] + 1j * truth[..., 4 + b])[sl]


def score_model(samples, truth, rect, blocks, boxes, sp_full, sp_block, sp_box):
    """Spectra per (field, bin) on the rectangle, its blocks and the tract-sized boxes."""
    r0, c0 = rect[0], rect[2]
    w_full, w_block, w_box = (
        sp.tukey_window(TAPER) for sp in (sp_full, sp_block, sp_box)
    )
    out = {}
    for field in ("convergence", "shear_ks"):
        res = {"full": [], "blocks": [], "boxes": []}
        for b in range(4):
            s, t = field_bin(samples, truth, b, field, rect)

            def cut(r):  # r in box coordinates -> rectangle coordinates
                sl = (slice(r[0] - r0, r[1] - r0), slice(r[2] - c0, r[3] - c0))
                return s[(slice(None), *sl)], t[sl]

            res["full"].append(binned_spectra(s, t, sp_full, w_full))
            res["blocks"].append(
                [binned_spectra(*cut(r), sp_block, w_block) for r in blocks]
            )
            res["boxes"].append([binned_spectra(*cut(r), sp_box, w_box) for r in boxes])
        out[field] = res
    return out


def npe_draws(mean, log_sd, n, seed):
    """Independent per-tile Gaussian draws of convergence (S, 4, h, w) from the NPE summaries."""
    rng = np.random.default_rng(seed)
    m, sd = (
        mean[..., 8:12].astype(np.float64),
        np.exp(log_sd[..., 8:12].astype(np.float64)),
    )
    d = m + sd * rng.standard_normal((n, *m.shape))
    return np.nan_to_num(d).transpose(0, 3, 1, 2)


def band_jackknife(blocks_x, blocks_y, metric, ell, keep, band):
    """Leave-one-block-out SE of the band statistic (blocks: KEYS dicts of one bin)."""
    n = len(blocks_x)
    tot_x = {k: sum(b[k] for b in blocks_x) for k in KEYS}
    tot_y = {k: sum(b[k] for b in blocks_y) for k in KEYS}
    vals = np.array(
        [
            band_stat(
                metrics({k: tot_x[k] - bx[k] for k in KEYS})[metric],
                metrics({k: tot_y[k] - by[k] for k in KEYS})[metric],
                ell,
                keep,
                band,
            )[0]
            for bx, by in zip(blocks_x, blocks_y)
        ]
    )
    return float(np.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2)))


def band_stat(theta_x, theta_y, ell, keep, band):
    lo, hi = BANDS[band]
    sel = keep & (ell >= lo) & (ell < hi)
    if not sel.any():
        return np.full(theta_x.shape[:-1], np.nan), 0
    return np.mean(
        np.abs(np.log(theta_y[..., sel])) - np.abs(np.log(theta_x[..., sel])), -1
    ), int(sel.sum())


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    e = cfg.evaluate
    files = {name: np.load(path) for name, path in e.models.items()}
    first = next(iter(files.values()))
    for name, f in files.items():
        if not np.array_equal(f["box"], first["box"]):
            raise ValueError(f"{name}: different sampled box")
    region, truth = first["region"], first["truth"].astype(np.float64)
    samples = {name: f["samples"].astype(np.float32) for name, f in files.items()}
    if e.npe_baseline:
        valid = np.isin(region, [1, 2])[None, None]
        samples[e.npe_baseline] = (
            npe_draws(first["mean"], first["log_sd"], int(e.n_npe), int(e.npe_seed))
            * valid
        )
    r0, r1, c0, c1 = largest_rectangle(region == TEST)
    ny, nx = r1 - r0, c1 - c0
    rect = (r0, r1, c0, c1)
    # the bins of the results notebooks: every mode from the fundamental to the Nyquist multipole,
    # each bin with >= min_modes modes, >= one fundamental wide, edge ratio >= min_ratio
    edges = adaptive_edges(ny, nx, int(e.min_modes), float(e.min_ratio))
    sp_full = TileSpectra(ny, nx, ell_edges=edges, min_modes_per_bin=1)
    nb = int(e.blocks)
    rb, cb = (
        np.linspace(r0, r1, nb + 1).astype(int),
        np.linspace(c0, c1, nb + 1).astype(int),
    )
    blocks = [
        (rb[i], rb[i + 1], cb[j], cb[j + 1]) for i in range(nb) for j in range(nb)
    ]
    bh, bw = rb[1] - rb[0], cb[1] - cb[0]
    if any(
        (b[1] - b[0], b[3] - b[2]) != (bh, bw) for b in blocks
    ):  # equal blocks for one grid
        rb = r0 + bh * np.arange(nb + 1)
        cb = c0 + bw * np.arange(nb + 1)
        blocks = [
            (rb[i], rb[i + 1], cb[j], cb[j + 1]) for i in range(nb) for j in range(nb)
        ]
    # the same edges on the jackknife blocks; bins below a block's fundamental hold no block modes
    sp_block = TileSpectra(bh, bw, ell_edges=edges, min_modes_per_bin=1)
    block_modes = sp_block.mode_counts > 0
    boxes = [
        (
            r0 + i * TRACT_BOX,
            r0 + (i + 1) * TRACT_BOX,
            c0 + j * TRACT_BOX,
            c0 + (j + 1) * TRACT_BOX,
        )
        for i in range(ny // TRACT_BOX)
        for j in range(nx // TRACT_BOX)
    ]
    b0 = TileSpectra(TRACT_BOX, TRACT_BOX)
    sp_box = spectra_grid(
        TRACT_BOX,
        TRACT_BOX,
        b0.ell_fundamental,
        2 * b0.ell_nyquist / 3,
        11,
        b0.ell_fundamental,
    )
    ell = sp_full.ell_centers_all
    keep = (sp_full.mode_counts >= int(e.min_modes)) & (
        ell < 2 * sp_full.ell_nyquist / 3
    )
    keep_se = keep & block_modes  # bins whose block spectra exist (jackknife SEs)
    keep_box = sp_box.mode_counts * len(boxes) >= int(e.min_modes)
    LOGGER.info(
        "test rectangle rows %d-%d cols %d-%d (%d x %d tiles); %d blocks of %d x %d; %d tract-sized boxes",
        r0,
        r1,
        c0,
        c1,
        ny,
        nx,
        len(blocks),
        bh,
        bw,
        len(boxes),
    )

    report = {
        "rectangle": [int(v) for v in rect],
        "box": first["box"].tolist(),
        "ell": ell.tolist(),
        "mode_counts": sp_full.mode_counts.tolist(),
        "keep": keep.tolist(),
        "keep_se": keep_se.tolist(),
        "ell_box": sp_box.ell_centers_all.tolist(),
        "keep_box": keep_box.tolist(),
        "metrics": {},
        "bands": {},
        "boxes": {},
    }
    thetas = {}
    for name, smp in samples.items():
        sc = score_model(smp, truth, rect, blocks, boxes, sp_full, sp_block, sp_box)
        report["metrics"][name], report["boxes"][name] = {}, {}
        for field, res in sc.items():
            per_bin = [metrics(f) for f in res["full"]]
            se = [
                {k: jackknife(blk, lambda s, k=k: metrics(s)[k]) for k in per_bin[0]}
                for blk in res["blocks"]
            ]
            report["metrics"][name][field] = {
                k: {
                    "value": np.array([p[k] for p in per_bin]).tolist(),
                    "se": np.array([s[k] for s in se]).tolist(),
                }
                for k in per_bin[0]
            }
            pooled = [
                {k: sum(bx[k] for bx in boxes_b) for k in KEYS}
                for boxes_b in res["boxes"]
            ]
            report["boxes"][name][field] = {
                k: {
                    "value": np.array([metrics(p)[k] for p in pooled]).tolist(),
                    "se": np.array(
                        [
                            jackknife(bx, lambda s, k=k: metrics(s)[k])
                            for bx in res["boxes"]
                        ]
                    ).tolist(),
                }
                for k in metrics(pooled[0])
            }
            thetas[(name, field)] = (per_bin, res["blocks"])
    for x, y in e.compare:
        for field in ("convergence", "shear_ks"):
            for metric in ("power_ratio", "spread_skill"):
                for band in BANDS:
                    px, bx = thetas[(x, field)]
                    py, by = thetas[(y, field)]
                    tx = np.array([p[metric] for p in px])
                    ty = np.array([p[metric] for p in py])
                    d, n_bins = band_stat(tx, ty, ell, keep, band)

                    se = [
                        band_jackknife(bx[b], by[b], metric, ell, keep_se, band)
                        for b in range(4)
                    ]
                    report["bands"][f"{x} vs {y}|{field}|{metric}|{band}"] = {
                        "D": np.atleast_1d(d).tolist(),
                        "se_block": se,
                        "n_ell_bins": n_bins,
                    }
    out = Path(e.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()
