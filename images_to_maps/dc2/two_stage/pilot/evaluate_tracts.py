"""Score map posteriors on many whole tracts, pooling spectra across tracts before taking ratios.

Stage 1 of the multi-tract evaluation (``report_tracts.py`` is stage 2). For each model and tract
it reads a samples ``.pt`` (the ``stitch_flowmatching_samples`` format: ``samples[field]`` of
shape (S, H, W, 4), ``target[field]`` of shape (H, W, 4)), or draws the NPE baseline from the
tract's summaries ``.npz``, and stores per-tract quantities that pool by summation:

* binned flat-sky spectra on the evaluation region (Tukey taper, alpha 0.1) of truth ``t``,
  samples ``s``, their mean ``m``, residual ``t - m`` and spread ``s - m``: ``tt``, ``ss``
  (sample average), ``ts``, ``mm``, ``tm``, ``res`` and ``spr`` (sample average, scaled by
  (S + 1)/(S - 1) so that ``res / spr`` is 1 in expectation for a calibrated posterior: the
  sample mean's Monte Carlo error adds P/S to ``res`` and removes P/S from ``spr``);
* coverage hits of 50% and 90% equal-tailed intervals per tile and after Gaussian smoothing at
  2, 5 and 10 arcmin FWHM, and the smoothed squared error and posterior variance (spread-skill
  numerator and denominator), as tile sums;

for convergence and for shear (complex), per redshift bin. Shear is the model's own unless the
model is listed in ``--derive-shear``, which also scores Kaiser-Squires shear from its
convergence samples (as ``shear_ks``).

Every tract's map has the same shape, so pooling a binned spectrum over tracts is its mean over
tracts, and pooled ratios are ratios of those means. Bins are kept if they hold at least
``--min-modes`` Fourier modes summed over the tracts.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.pilot.evaluate_tracts \
        --tracts 3632 3633 ... --summaries <npe_summaries dir> --npe-baseline B1 \
        --model B3 '<dir>/tract_{tract}_post.pt' --model B0 '<dir>/tract_{tract}.pt' \
        --derive-shear B0 --margin 0 --output <file>.npz
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from images_to_maps.dc2.calibration import fwhm_to_sigma_tiles, interval_hits, smooth
from images_to_maps.dc2.spectra import TileSpectra
from images_to_maps.dc2.two_stage.pilot.sample_field_flow import derive_shear

LOGGER = logging.getLogger("evaluate_tracts")
FWHMS = (0.0, 2.0, 5.0, 10.0)
LEVELS = (0.5, 0.9)
SPECTRA_KEYS = ("tt", "ss", "ts", "mm", "tm", "res", "spr")
TAPER = 0.1
N_ELL_BINS = 11


def spectra_setup(n: int) -> TileSpectra:
    """Log bins from the map's fundamental multipole to 2/3 of Nyquist; mode cut applied later."""
    d0 = TileSpectra(n, n)
    return TileSpectra(
        n,
        n,
        ell_min=d0.ell_fundamental,
        ell_max=2 * d0.ell_nyquist / 3,
        n_bins=N_ELL_BINS,
        min_modes_per_bin=1,
    )


def binned_spectra(
    samples: np.ndarray, truth: np.ndarray, sp: TileSpectra, w: np.ndarray
) -> dict:
    """samples (S, n, n) real or complex, truth (n, n): the SPECTRA_KEYS binned spectra."""
    n_s = samples.shape[0]
    mean = samples.mean(0)
    ft, fm = sp.tapered_fft(truth, w), sp.tapered_fft(mean, w)
    c = lambda a, b: sp.binned_cross_spectrum(a, b, w)  # noqa: E731
    out = {"tt": c(ft, ft), "mm": c(fm, fm), "tm": c(ft, fm)}
    out["res"] = c(ft - fm, ft - fm)
    ss, ts, spr = 0.0, 0.0, 0.0
    for x in samples:
        fx = sp.tapered_fft(x, w)
        ss = ss + c(fx, fx)
        ts = ts + c(ft, fx)
        spr = spr + c(fx - fm, fx - fm)
    out["ss"], out["ts"] = ss / n_s, ts / n_s
    out["spr"] = spr / n_s * (n_s + 1) / (n_s - 1)
    return out


def tile_stats(samples: np.ndarray, truth: np.ndarray, region) -> dict:
    """Coverage hit counts and spread-skill sums per smoothing scale (samples real, (S, H, W))."""
    out = {}
    for f in FWHMS:
        sigma = fwhm_to_sigma_tiles(f) if f else 0.0
        s = smooth(samples, sigma)[(slice(None), *region)]
        t = smooth(truth, sigma)[region]
        for level in LEVELS:
            out[f"hits_{level}_{f}"] = float(interval_hits(s, t, level).sum())
        out[f"sqerr_{f}"] = float(((s.mean(0) - t) ** 2).sum())
        out[f"var_{f}"] = float(s.var(0, ddof=1).sum())
    out["n_tiles"] = float(t.size)
    return out


def npe_draws(npz: Path, n: int, seed: int) -> dict:
    d = np.load(npz)
    rng = np.random.default_rng(seed)
    mean, sd = d["mean"].astype(np.float64), np.exp(d["log_sd"].astype(np.float64))
    draws = mean + sd * rng.standard_normal((n, *mean.shape))
    sl = {"shear_1": slice(0, 4), "shear_2": slice(4, 8), "convergence": slice(8, 12)}
    return {
        "samples": {f: draws[..., s] for f, s in sl.items()},
        "truth": {f: d["truth"][..., s].astype(np.float64) for f, s in sl.items()},
    }


def load_samples(path: Path, max_samples: int) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    fields = ("shear_1", "shear_2", "convergence")
    return {
        "samples": {f: d["samples"][f][:max_samples].double().numpy() for f in fields},
        "truth": {f: d["target"][f].double().numpy() for f in fields},
    }


def npe_z_stats(npz: Path, region) -> dict:
    """Per-tile z = (truth - mean) / sd of the NPE convergence summaries, as sums per bin."""
    d = np.load(npz)
    z = (d["truth"][..., 8:12] - d["mean"][..., 8:12]) / np.exp(d["log_sd"][..., 8:12])
    z = z[region].reshape(-1, 4).astype(np.float64)
    return {
        "n": float(z.shape[0]),
        "z2": (z**2).sum(0),
        "z2_clip4": (np.clip(z, -4, 4) ** 2).sum(0),
        "out4": (np.abs(z) > 4).sum(0).astype(np.float64),
        "in90": (np.abs(z) < 1.6448536269514722).sum(0).astype(np.float64),
    }


def score_tract(model: dict, region, sp: TileSpectra, w, derive: bool) -> dict:
    """Per-bin spectra and tile stats for convergence, shear and (optionally) KS shear."""
    s, t = model["samples"], model["truth"]
    fields = {
        "convergence": (s["convergence"], t["convergence"]),
        "shear": (s["shear_1"] + 1j * s["shear_2"], t["shear_1"] + 1j * t["shear_2"]),
    }
    if derive:
        fields["shear_ks"] = (derive_shear(s["convergence"]), fields["shear"][1])
    out = {}
    for name, (sf, tf) in fields.items():
        if not (np.isfinite(sf).all() and np.isfinite(tf).all()):
            raise ValueError(f"non-finite values in {name}")
        spec = {k: [] for k in SPECTRA_KEYS}
        tiles = []
        for b in range(4):
            sb, tb = sf[..., b], tf[..., b]
            for k, v in binned_spectra(
                sb[(slice(None), *region)], tb[region], sp, w
            ).items():
                spec[k].append(v)
            if name == "convergence":
                tiles.append(tile_stats(sb, tb, region))
            else:  # coverage of each shear component, summed
                st = [
                    tile_stats(comp(sb), comp(tb), region)
                    for comp in (np.real, np.imag)
                ]
                tiles.append({k: st[0][k] + st[1][k] for k in st[0]})
        out[name] = {
            "spectra": {k: np.stack(v) for k, v in spec.items()},  # (4, n_ell)
            "tiles": {k: np.array([d[k] for d in tiles]) for k in tiles[0]},  # (4,)
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tracts", type=int, nargs="+", required=True)
    p.add_argument(
        "--model",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "PATTERN"),
        help="samples path with {tract} in place of the tract number",
    )
    p.add_argument("--derive-shear", action="append", default=[], metavar="NAME")
    p.add_argument("--summaries", type=Path, required=True)
    p.add_argument(
        "--npe-baseline", default=None, metavar="NAME", help="add NPE draws as NAME"
    )
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument(
        "--margin", type=int, default=0, help="tiles trimmed from each tract edge"
    )
    p.add_argument("--min-modes", type=int, default=10)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    first = np.load(args.summaries / f"tract_{args.tracts[0]}.npz")
    h, w_ = first["truth"].shape[:2]
    if h != w_:
        raise ValueError("expected square tract maps")
    m = args.margin
    region = (slice(m, h - m), slice(m, w_ - m))
    n = h - 2 * m
    sp = spectra_setup(n)
    window = sp.tukey_window(TAPER)
    # binned spectra cover the bins with at least one mode (sp.keep_mask); of those, keep the
    # bins with at least --min-modes modes summed over the tracts
    modes = sp.mode_counts[sp.keep_mask]
    keep = modes * len(args.tracts) >= args.min_modes

    models = {name: pattern for name, pattern in args.model}
    if args.npe_baseline:
        models = {args.npe_baseline: None, **models}
    arrays: dict[str, np.ndarray] = {}
    z_stats = []
    meta = {}
    for name, pattern in models.items():
        per_tract = []
        for i, tract in enumerate(args.tracts):
            npz = args.summaries / f"tract_{tract}.npz"
            if pattern is None:
                model = npe_draws(npz, args.max_samples, seed=i)
                source = str(npz)
            else:
                source = pattern.format(tract=tract)
                model = load_samples(Path(source), args.max_samples)
            if model["truth"]["convergence"].shape[:2] != (h, w_):
                raise ValueError(f"{source}: map shape differs from the summaries")
            ref = np.load(npz)["truth"][..., 8:12]
            if not np.allclose(model["truth"]["convergence"], ref, atol=1e-6):
                raise ValueError(f"{source}: target differs from the summaries' truth")
            n_s = model["samples"]["convergence"].shape[0]
            if n_s < args.max_samples:
                raise ValueError(f"{source}: only {n_s} samples")
            per_tract.append(
                score_tract(model, region, sp, window, name in args.derive_shear)
            )
            LOGGER.info("%s tract %d (%d samples) scored", name, tract, n_s)
        meta[name] = pattern
        for field in per_tract[0]:
            for group in ("spectra", "tiles"):
                for k in per_tract[0][field][group]:
                    arrays[f"{name}|{field}|{group}|{k}"] = np.stack(
                        [pt[field][group][k] for pt in per_tract]
                    )  # (n_tracts, 4[, n_ell])
    for tract in args.tracts:
        z_stats.append(npe_z_stats(args.summaries / f"tract_{tract}.npz", region))
    for k in z_stats[0]:
        arrays[f"npe_z|{k}"] = np.stack([np.atleast_1d(z[k]) for z in z_stats])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        tracts=np.array(args.tracts),
        ell=sp.ell_centers,
        ell_edges=sp.ell_edges,
        mode_counts=modes,
        keep=keep,
        margin=m,
        meta=json.dumps(
            {"models": meta, "derive_shear": args.derive_shear, "taper": TAPER}
        ),
        **arrays,
    )
    LOGGER.info(
        "wrote %s (ell bins kept: %s)", args.output, np.round(sp.ell_centers[keep])
    )


if __name__ == "__main__":
    main()
