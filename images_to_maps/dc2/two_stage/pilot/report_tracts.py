"""Pool ``evaluate_tracts`` outputs over tracts, jackknife them, and check the pre-registered predictions.

Reads one or more ``evaluate_tracts`` ``.npz`` files (models with the same tracts may be split
across files; they are merged) and writes a JSON of pooled metrics with leave-one-tract-out and
spatial-block jackknife standard errors, the band statistics of ``PREREGISTRATION.md``, and
figures of each metric against l.

Pooled metrics (per field, redshift bin and l bin), from tract sums of the binned spectra:
power ratio ss/tt, spread-skill res/spr, r of samples ts/sqrt(ss tt), r of the mean
tm/sqrt(mm tt), mean power ratio mm/tt, and the consistency prediction of the samples' r from
the mean's, r_mean sqrt(mm/ss). Tile metrics: coverage hits/n and smoothed spread-skill
sqerr/var.

Band statistic: D_band(X vs Y) = mean over the band's kept l bins of |ln theta_Y| - |ln theta_X|
(positive: X closer to 1).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BANDS = {"A": (3200.0, np.inf), "B": (630.0, 3200.0), "C": (0.0, 630.0)}
SPEC_METRICS = {
    "power_ratio": lambda s: s["ss"] / s["tt"],
    "spread_skill": lambda s: s["res"] / s["spr"],
    "r_samples": lambda s: s["ts"] / np.sqrt(s["ss"] * s["tt"]),
    "r_mean": lambda s: s["tm"] / np.sqrt(s["mm"] * s["tt"]),
    "mean_power_ratio": lambda s: s["mm"] / s["tt"],
    "r_samples_predicted": lambda s: s["tm"]
    / np.sqrt(s["mm"] * s["tt"])
    * np.sqrt(s["mm"] / s["ss"]),
}
RATIO_METRICS = ("power_ratio", "spread_skill")


def load(paths: list[Path]) -> dict:
    """Merge evaluate_tracts files: {model: {field: {'spectra': {k: (T,4,L)}, 'tiles': {...}}}}."""
    out, ref = {}, None
    for path in paths:
        d = np.load(path, allow_pickle=False)
        info = {k: d[k] for k in ("tracts", "ell", "keep", "mode_counts", "margin")}
        if ref is None:
            ref = info
        elif not all(np.array_equal(ref[k], info[k]) for k in info):
            raise ValueError(f"{path}: tracts, l bins or margin differ")
        for key in d.files:
            parts = key.split("|")
            if len(parts) == 4:
                name, field, group, k = parts
                out.setdefault(name, {}).setdefault(field, {}).setdefault(group, {})[
                    k
                ] = d[key]
            elif parts[0] == "npe_z":
                out.setdefault("_npe_z", {})[parts[1]] = d[key]
    return out, ref


def jackknife(stat, n: int, groups: np.ndarray | None = None):
    """Value and jackknife SE of ``stat(weights)`` (weights over tracts), deleting groups."""
    full = stat(np.ones(n))
    groups = np.arange(n) if groups is None else groups
    labels = np.unique(groups)
    reps = np.stack([stat((groups != g).astype(float)) for g in labels])
    g = len(labels)
    se = np.sqrt((g - 1) / g * ((reps - reps.mean(0)) ** 2).sum(0))
    return full, se


def pooled(spectra: dict, weights: np.ndarray) -> dict:
    return {k: np.tensordot(weights, v, axes=(0, 0)) for k, v in spectra.items()}


def spec_metric(spectra: dict, name: str):
    return lambda w: SPEC_METRICS[name](pooled(spectra, w))


def band_mask(ell: np.ndarray, keep: np.ndarray, band: str) -> np.ndarray:
    lo, hi = BANDS[band]
    return keep & (ell >= lo) & (ell < hi)


def band_d(spec_x: dict, spec_y: dict, metric: str, mask: np.ndarray):
    """w -> (4,) D_band(X vs Y) for a ratio metric."""

    def stat(w):
        tx = SPEC_METRICS[metric](pooled(spec_x, w))[:, mask]
        ty = SPEC_METRICS[metric](pooled(spec_y, w))[:, mask]
        return (np.abs(np.log(ty)) - np.abs(np.log(tx))).mean(1)

    return stat


def spatial_blocks(tracts: np.ndarray, summaries: Path, n_blocks: int) -> np.ndarray:
    """Groups of neighbouring tracts: rings by declination, each split into runs in RA."""
    centres = []
    for t in tracts:
        d = np.load(summaries / f"tract_{t}.npz")
        centres.append((float(np.mean(d["ra"])), float(np.mean(d["dec"]))))
    centres = np.array(centres)
    order = np.argsort(centres[:, 1])
    # rings: gaps in declination larger than half a tract (~0.8 deg)
    ring = np.zeros(len(tracts), int)
    decs = centres[order, 1]
    ring_sorted = np.concatenate([[0], np.cumsum(np.diff(decs) > 0.8)])
    ring[order] = ring_sorted
    groups = np.zeros(len(tracts), int)
    per_ring = max(1, round(n_blocks / (ring.max() + 1)))
    label = 0
    for r in range(ring.max() + 1):
        idx = np.where(ring == r)[0]
        idx = idx[np.argsort(centres[idx, 0])]
        for chunk in np.array_split(idx, min(per_ring, len(idx))):
            groups[chunk] = label
            label += 1
    return groups


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--summaries", type=Path, required=True)
    p.add_argument(
        "--compare",
        nargs=2,
        action="append",
        default=[],
        metavar=("X", "Y"),
        help="band statistics D(X vs Y)",
    )
    p.add_argument("--fields", nargs="+", default=["convergence"])
    p.add_argument("--n-blocks", type=int, default=6)
    p.add_argument(
        "--only-tracts",
        type=int,
        nargs="+",
        default=None,
        help="pool only these tracts (e.g. the low-offset subset)",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--figures", type=Path, default=None)
    args = p.parse_args()

    data, ref = load(args.inputs)
    if args.only_tracts is not None:
        sel = np.isin(ref["tracts"], args.only_tracts)
        missing = set(args.only_tracts) - set(ref["tracts"].tolist())
        if missing:
            raise ValueError(f"--only-tracts not in the inputs: {sorted(missing)}")
        ref["tracts"] = ref["tracts"][sel]
        for groups in data.values():
            for field in groups.values():
                for g in field.values() if isinstance(field, dict) else []:
                    for k in g:
                        g[k] = g[k][sel]
        if "_npe_z" in data:
            data["_npe_z"] = {k: v[sel] for k, v in data["_npe_z"].items()}
        # recompute the pooled-mode cut for the subset
        ref["keep"] = ref["mode_counts"] * len(ref["tracts"]) >= 10
    tracts, ell, keep = ref["tracts"], ref["ell"], ref["keep"].astype(bool)
    n = len(tracts)
    blocks = spatial_blocks(tracts, args.summaries, args.n_blocks)
    models = [m for m in data if not m.startswith("_")]
    out = {
        "tracts": tracts.tolist(),
        "margin": int(ref["margin"]),
        "ell": ell.tolist(),
        "keep": keep.tolist(),
        "spatial_blocks": blocks.tolist(),
        "metrics": {},
        "bands": {},
    }

    for m in models:
        for field, groups in data[m].items():
            entry = {}
            for name in SPEC_METRICS:
                v, se = jackknife(spec_metric(groups["spectra"], name), n)
                _, se_b = jackknife(spec_metric(groups["spectra"], name), n, blocks)
                entry[name] = {
                    "value": v.tolist(),
                    "se": se.tolist(),
                    "se_block": se_b.tolist(),
                }
            tiles = groups["tiles"]
            for k in tiles:
                if k.startswith("hits_"):
                    cov = lambda w, k=k: np.tensordot(  # noqa: E731
                        w, tiles[k], (0, 0)
                    ) / np.tensordot(w, tiles["n_tiles"], (0, 0))
                    v, se = jackknife(cov, n)
                    entry[k.replace("hits", "coverage")] = {
                        "value": v.tolist(),
                        "se": se.tolist(),
                    }
                if k.startswith("sqerr_"):
                    f = k.split("_", 1)[1]
                    ssk = lambda w, f=f: np.tensordot(  # noqa: E731
                        w, tiles[f"sqerr_{f}"], (0, 0)
                    ) / np.tensordot(w, tiles[f"var_{f}"], (0, 0))
                    v, se = jackknife(ssk, n)
                    entry[f"tile_spread_skill_{f}"] = {
                        "value": v.tolist(),
                        "se": se.tolist(),
                    }
            out["metrics"].setdefault(m, {})[field] = entry

    for x, y in args.compare:
        for field in args.fields:
            if field not in data[x] or field not in data[y]:
                continue
            for metric in RATIO_METRICS:
                for band in BANDS:
                    mask = band_mask(ell, keep, band)
                    if not mask.any():
                        continue
                    stat = band_d(
                        data[x][field]["spectra"],
                        data[y][field]["spectra"],
                        metric,
                        mask,
                    )
                    v, se = jackknife(stat, n)
                    _, se_b = jackknife(stat, n, blocks)
                    out["bands"][f"{x} vs {y}|{field}|{metric}|{band}"] = {
                        "D": v.tolist(),
                        "se": se.tolist(),
                        "se_block": se_b.tolist(),
                        "n_ell_bins": int(mask.sum()),
                    }
                # P2: band B minus band A
                ma, mb = band_mask(ell, keep, "A"), band_mask(ell, keep, "B")
                if ma.any() and mb.any() and metric == "spread_skill":
                    sa = band_d(
                        data[x][field]["spectra"], data[y][field]["spectra"], metric, ma
                    )
                    sb = band_d(
                        data[x][field]["spectra"], data[y][field]["spectra"], metric, mb
                    )
                    v, se = jackknife(lambda w: sb(w) - sa(w), n)
                    out["bands"][f"{x} vs {y}|{field}|{metric}|B-A"] = {
                        "D": v.tolist(),
                        "se": se.tolist(),
                    }

    if "_npe_z" in data:
        z = data["_npe_z"]
        tot = lambda k: z[k].sum(0)  # noqa: E731
        out["npe_z"] = {
            "var_z": (tot("z2") / tot("n")).tolist(),
            "var_z_clip4": (tot("z2_clip4") / tot("n")).tolist(),
            "frac_abs_z_gt4": (tot("out4") / tot("n")).tolist(),
            "coverage90": (tot("in90") / tot("n")).tolist(),
            "per_tract_var_z": (z["z2"] / z["n"]).tolist(),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    if args.figures is not None:
        plot(out, args.figures)


def plot(out: dict, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    ell = np.array(out["ell"])
    keep = np.array(out["keep"])
    # Okabe-Ito, fixed order by model name
    colors = [
        "#000000",
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#D55E00",
        "#CC79A7",
        "#0072B2",
    ]
    models = list(out["metrics"])
    # colour follows the model name, so B2/B3 keep their colours when B0/B1 are absent (prior runs)
    fixed = {"B1": 0, "B0": 1, "B2": 2, "B3": 3}
    color_of = {
        m: colors[fixed.get(m, 4 + i) % len(colors)] for i, m in enumerate(models)
    }
    for field in ("convergence", "shear_ks", "shear"):
        for metric, ylabel, ref in (
            ("power_ratio", "sample / true power", 1.0),
            ("spread_skill", r"$P(\kappa-\bar\kappa)\,/\,P(\kappa_s-\bar\kappa)$", 1.0),
            ("r_samples", r"$r(\ell)$ of samples", None),
        ):
            have = [m for m in models if field in out["metrics"][m]]
            if not have:
                continue
            fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
            for b, ax in enumerate(axes):
                for i, m in enumerate(have):
                    e = out["metrics"][m][field][metric]
                    v, se = np.array(e["value"])[b], np.array(e["se"])[b]
                    ax.errorbar(
                        ell[keep] * (1 + 0.02 * (i - len(have) / 2)),
                        v[keep],
                        yerr=se[keep],
                        color=color_of[m],
                        lw=1.2,
                        ms=3,
                        marker="o",
                        capsize=1.5,
                        label=m,
                    )
                if ref is not None:
                    ax.axhline(ref, color="0.5", lw=0.8, ls="--")
                for edge in (630, 3200):
                    ax.axvline(edge, color="0.7", lw=0.8, ls=":")
                ax.set_xscale("log")
                if metric in ("spread_skill", "power_ratio"):
                    ax.set_yscale(
                        "log"
                    )  # ratios: over and under by the same factor look alike
                ax.set_xlabel(r"$\ell$", fontsize=10)
                ax.set_title(f"bin {b + 1}", fontsize=10)
                ax.tick_params(labelsize=8)
            if metric in ("spread_skill", "power_ratio"):
                # y-range from the values, not the error bars: a bar reaching zero would stretch the
                # log axis down to ~1e-5 and squash the curves (bars past the range are clipped)
                vals = np.concatenate(
                    [
                        np.array(out["metrics"][m][field][metric]["value"])[
                            :, keep
                        ].ravel()
                        for m in have
                    ]
                )
                vals = vals[vals > 0]
                lo, hi = vals.min() / 2, vals.max() * 2
                axes[0].set_ylim(lo, hi)
                if hi / lo < 100:  # under two decades: label powers of 2, not just 10^0
                    from matplotlib.ticker import FormatStrFormatter, NullFormatter

                    k = np.arange(np.ceil(np.log2(lo)), np.floor(np.log2(hi)) + 1)
                    axes[0].set_yticks(2.0**k)
                    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%g"))
                    axes[0].yaxis.set_minor_formatter(NullFormatter())
            axes[0].set_ylabel(ylabel, fontsize=10)
            axes[-1].legend(fontsize=7, frameon=False)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{field}_{metric}.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    main()
