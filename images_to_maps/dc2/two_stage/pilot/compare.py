"""Compare map posteriors on the DC2 test region with identical estimators.

Each model is a samples ``.pt`` in the ``stitch_flowmatching_samples`` format (whole tract
3828, ``samples[field]`` of shape (S, 108, 108, 4)). ``--npe-summaries`` adds the NPE
baseline: independent Gaussian draws per tile from the NPE means and SDs (shear drawn
directly). ``--derive-shear NAME`` also scores model NAME with shear derived from its
convergence samples by Kaiser-Squires (as stage 2 does).

Scores, per redshift bin, on the 72 x 72 test region: RMSE and Pearson r of the posterior
mean; coverage of 50% and 90% equal-tailed intervals per tile and after Gaussian smoothing at
2, 5 and 10 arcmin FWHM (with block-bootstrap standard errors) and the smoothed spread-skill
ratio; and the median sample/true power and r(l) over the 11 multipole bins used in
``flowmatching.ipynb``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from images_to_maps.dc2.calibration import smoothed_coverage, spread_skill
from images_to_maps.dc2.spectra import TileSpectra
from images_to_maps.dc2.two_stage.pilot.sample_field_flow import derive_shear

REGION = (slice(0, 72), slice(36, 108))
FWHMS = (0.0, 2.0, 5.0, 10.0)


def load_model(path: Path, derive: bool, max_samples: int | None) -> dict:
    d = torch.load(path, map_location="cpu", weights_only=False)
    s = {
        f: d["samples"][f][:max_samples].double().numpy()
        for f in ("shear_1", "shear_2", "convergence")
    }
    if derive:
        g = derive_shear(s["convergence"])
        s["shear_1"], s["shear_2"] = g.real, g.imag
    t = {
        f: d["target"][f].double().numpy()
        for f in ("shear_1", "shear_2", "convergence")
    }
    return {"samples": s, "truth": t}


def npe_baseline(npz: Path, n: int, seed: int = 0) -> dict:
    d = np.load(npz)
    rng = np.random.default_rng(seed)
    mean, sd = d["mean"].astype(np.float64), np.exp(d["log_sd"].astype(np.float64))
    draws = mean + sd * rng.standard_normal((n, *mean.shape))
    sl = {"shear_1": slice(0, 4), "shear_2": slice(4, 8), "convergence": slice(8, 12)}
    return {
        "samples": {f: draws[..., s] for f, s in sl.items()},
        "truth": {f: d["truth"][..., s].astype(np.float64) for f, s in sl.items()},
    }


def spectra_metrics(samples: np.ndarray, truth: np.ndarray, sp: TileSpectra, w) -> dict:
    """samples (S, 72, 72) real or complex, truth (72, 72): median r(l) and power ratio."""
    ft = sp.tapered_fft(truth, w)
    ctt = sp.binned_cross_spectrum(ft, ft, w)
    rs, ps = [], []
    for x in samples:
        fx = sp.tapered_fft(x, w)
        rs.append(sp.cross_correlation(ft, fx, w))
        ps.append(sp.binned_cross_spectrum(fx, fx, w) / ctt)
    return {"r": np.median(rs, 0).tolist(), "power_ratio": np.median(ps, 0).tolist()}


def score(model: dict) -> dict:
    d0 = TileSpectra(72, 72)
    sp = TileSpectra(
        72,
        72,
        ell_min=2 * d0.ell_fundamental,
        ell_max=2 * d0.ell_nyquist / 3,
        n_bins=11,
    )
    w = sp.tukey_window(0.1)
    out = {"ell": sp.ell_centers.tolist()}
    s, t = model["samples"], model["truth"]
    for field in ("convergence", "shear_1", "shear_2"):
        per_bin = []
        for b in range(4):
            sb, tb = s[field][..., b], t[field][..., b]
            m = sb.mean(0)[REGION]
            tr = tb[REGION]
            entry = {
                "rmse": float(np.sqrt(((m - tr) ** 2).mean())),
                "pearson": float(np.corrcoef(m.ravel(), tr.ravel())[0, 1]),
                "coverage": {
                    str(f): {
                        str(k): v
                        for k, v in smoothed_coverage(sb, tb, REGION, f).items()
                    }
                    for f in FWHMS
                },
                "spread_skill": {
                    str(f): spread_skill(sb, tb, REGION, f) for f in FWHMS
                },
            }
            per_bin.append(entry)
        out[field] = per_bin
    for b in range(4):
        out.setdefault("spectra_kappa", []).append(
            spectra_metrics(
                s["convergence"][:, *REGION, b], t["convergence"][REGION + (b,)], sp, w
            )
        )
        g = s["shear_1"][:, *REGION, b] + 1j * s["shear_2"][:, *REGION, b]
        gt = t["shear_1"][REGION + (b,)] + 1j * t["shear_2"][REGION + (b,)]
        out.setdefault("spectra_shear", []).append(spectra_metrics(g, gt, sp, w))
    return out


def print_table(results: dict) -> None:
    names = list(results)
    f2 = lambda a: " ".join(f"{v:.2f}" for v in a)  # noqa: E731
    print("\n=== convergence, bins 1-4")
    for n in names:
        k = results[n]["convergence"]
        print(
            f"{n:28s} RMSE {' '.join(f'{e["rmse"]:.2e}' for e in k)} | r {f2(e['pearson'] for e in k)}"
        )
    for field in ("convergence", "shear_1", "shear_2"):
        print(
            f"\n=== {field}: 90% coverage per tile / 2' / 5' / 10' (bins 1-4); spread-skill at 10'"
        )
        for n in names:
            k = results[n][field]
            cells = []
            for f in FWHMS:
                cells.append(
                    " ".join(f"{e['coverage'][str(f)]['0.9'][0]:.2f}" for e in k)
                )
            se10 = max(e["coverage"]["10.0"]["0.9"][1] for e in k)
            ssk = " ".join(f"{e['spread_skill']['10.0']:.2f}" for e in k)
            print(
                f"{n:28s} " + " | ".join(cells) + f"  (10' SE<={se10:.2f}) | ss10 {ssk}"
            )
    for key, label in (("spectra_kappa", "kappa"), ("spectra_shear", "shear")):
        print(
            f"\n=== {label}: median sample/true power, first 6 of 11 ell bins (l = 861 ... 2871), bins 1-4"
        )
        for n in names:
            print(
                f"{n:28s} "
                + " | ".join(
                    f2(results[n][key][b]["power_ratio"][:6]) for b in range(4)
                )
            )
        print(f"=== {label}: median r(l), first 6 ell bins, bins 1-4")
        for n in names:
            print(
                f"{n:28s} "
                + " | ".join(f2(results[n][key][b]["r"][:6]) for b in range(4))
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--model", nargs=2, action="append", metavar=("NAME", "PT"), default=[]
    )
    p.add_argument("--derive-shear", action="append", default=[], metavar="NAME")
    p.add_argument(
        "--npe-summaries",
        type=Path,
        default=None,
        help="tract_3828.npz for the NPE baseline",
    )
    p.add_argument("--max-samples", type=int, default=200)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    results = {}
    if args.npe_summaries is not None:
        results["B1 NPE (indep. Gaussian)"] = score(
            npe_baseline(args.npe_summaries, args.max_samples)
        )
    for name, path in args.model:
        results[name] = score(load_model(Path(path), False, args.max_samples))
        if name in args.derive_shear:
            results[f"{name} (shear from kappa)"] = score(
                load_model(Path(path), True, args.max_samples)
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1))
    print_table(results)


if __name__ == "__main__":
    main()
