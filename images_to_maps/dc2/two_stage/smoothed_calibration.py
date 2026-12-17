"""Credible intervals and coverage of Gaussian-smoothed convergence on the test square.

For each sample file (``sample_mosaic``), the truth and every sample are smoothed the same way, at
each Gaussian ``sigma`` (arcmin; plus the unsmoothed tiles): a normalized convolution over the tiles
the sampler was shown, ``(K * (m x)) / (K * m)``, so tiles outside that area (zero in the samples)
never enter. Values are scored on test-square tiles whose kernel weight lies at least 99% inside the
shown area.

Intervals and coverage use ranks: a level-L interval covers if at least a = round((1 - L) / 2 * S) of
the S samples lie below the truth and at least a above; for a calibrated posterior its coverage is
exactly (S + 1 - 2a) / (S + 1), the nominal coverage on the x axis. Smoothed values at neighbouring
tiles are strongly correlated, so the number of scored tiles overstates the number of independent
values.

Writes ``<prefix>_<tag>_credibleintervals_smoothed_kappa.png`` and
``<prefix>_<tag>_coverageprobs_smoothed_kappa.png`` per sample file (the credible-interval panels
show a random 500 of the scored tiles, in random order) and prints the 90% coverage.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.smoothed_calibration \
        --samples 102tracts=<samples.npz> [57tracts=<samples.npz> ...] \
        [--sigma 4 8] [--prefix twostage102_test] [--out images_to_maps/dc2/results/figures]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

from images_to_maps.dc2.mosaic import REGION_CODES  # noqa: E402
from images_to_maps.dc2.two_stage.evaluate_mosaic import largest_rectangle  # noqa: E402

TILE_ARCMIN = 51.2 / 60
LEVELS = np.linspace(0.05, 0.95, 19)
Z_EDGES = [0.0, 0.762988, 1.120420, 1.592735, 3.123174]
BIN_LABELS = [
    f"({'0' if lo == 0 else f'{lo:.2f}'}, {hi:.2f})"
    for lo, hi in zip(Z_EDGES[:-1], Z_EDGES[1:])
]
COLOR = np.array(
    ["#c26d27", "#1c692b"]
)  # does not cover, covers (as the results notebooks)
AXIS, TICK = 10, 8  # font sizes, as posteriormeanmaps.ipynb
KAPPA = slice(8, 12)  # convergence channels of the truth array
MIN_WEIGHT = 0.99


def smooth(x: np.ndarray, valid: np.ndarray, sigma: float):
    """Normalized Gaussian smoothing of x (..., h, w) over ``valid`` (h, w); sigma in tiles."""

    def k(a):
        return ndimage.gaussian_filter(
            a, sigma, mode="constant", cval=0.0, truncate=4.0
        )

    w = k(valid.astype(np.float64))
    flat = x.reshape(-1, *x.shape[-2:])
    out = np.stack([k(np.where(valid, f, 0.0)) for f in flat]).reshape(x.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        return out / w, w


def ranks(x: np.ndarray) -> np.ndarray:
    """x (N, m) -> rank of each row among the others, per column."""
    return x.argsort(0, kind="stable").argsort(0, kind="stable")


def pooled(x: np.ndarray):
    """x (S + 1, m), truth first: 90% interval ends, coverage curve; and the nominal coverage."""
    S = x.shape[0] - 1
    a = np.round((1 - LEVELS) / 2 * S).astype(int)
    rk = ranks(x)[0]  # rank of the truth among the samples: 0..S
    cov = np.array([((rk >= k) & (rk <= S - k)).mean() for k in a])
    srt = np.sort(x[1:], 0)
    k90 = int(np.round(0.05 * S))
    # covered iff >= k90 samples below and >= k90 above: truth in [srt[k90 - 1], srt[S - k90]]
    d = dict(t=x[0], lo=srt[k90 - 1], hi=srt[S - k90], cov=cov, m=x.shape[1])
    return d, (S + 1 - 2 * a) / (S + 1)


def stats(path, sigmas):
    """Per scale (None = tiles, else sigma in arcmin) and bin: ``pooled`` results."""
    d = np.load(path)
    region = d["region"]
    # tiles shown to the sampler: the regions the file records, else val and test (files before
    # 2026-12-17 sampled the val and test regions together)
    names = [str(k) for k in d["regions"]] if "regions" in d.files else ["val", "test"]
    shown = np.isin(region, [REGION_CODES[k] for k in names])
    r0, r1, c0, c1 = largest_rectangle(region == REGION_CODES["test"])
    if (r1 - r0, c1 - c0) != (400, 400):
        raise ValueError(f"test rectangle {(r1 - r0, c1 - c0)} != (400, 400)")
    t = np.where(
        shown, np.moveaxis(d["truth"][..., KAPPA].astype(np.float64), -1, 0), 0.0
    )
    s = d["samples"].astype(np.float64)  # (S, 4, h, w), zero off the shown tiles
    if not ((s[:, :, ~shown] == 0).all() and np.isfinite(t).all()):
        raise ValueError(f"{path}: samples off the shown tiles, or non-finite truth")
    test = np.zeros(region.shape, bool)
    test[r0:r1, c0:c1] = True
    out, n_scored = {}, {}
    for sg in sigmas:
        if sg is None:
            ts, ss, keep = t, s, test
        else:
            (ts, w), (ss, _) = (
                smooth(t, shown, sg / TILE_ARCMIN),
                smooth(s, shown, sg / TILE_ARCMIN),
            )
            keep = test & (w >= MIN_WEIGHT)
        n_scored[sg] = int(keep.sum())
        for b in range(4):
            x = np.concatenate([ts[b][keep][None], ss[:, b][:, keep]])
            out[sg, b], nominal = pooled(x)
    return nominal, out, n_scored


def scale_title(sg) -> str:
    return "Unsmoothed" if sg is None else f"Gaussian-smoothed\n$\\sigma$ = {sg:g}$'$"


# redshift labels, in axes fractions of the first column (left of the y-axis label)
LABEL_X = -1.0


def row_labels(ax):
    """Redshift-bin labels to the left of the first column, as in the map figures."""
    for b, lab in enumerate(BIN_LABELS):
        ax[b, 0].text(
            LABEL_X,
            0.5,
            lab,
            transform=ax[b, 0].transAxes,
            ha="center",
            va="center",
            fontsize=AXIS,
            clip_on=False,
        )
    ax[0, 0].annotate(
        "Redshift",
        xy=(LABEL_X, 1),
        xycoords="axes fraction",
        xytext=(0, 10),
        textcoords="offset points",
        fontsize=AXIS,
        ha="center",
        va="baseline",
    )


def plot_intervals(st, sigmas, path, dpi):
    fig, ax = plt.subplots(4, len(sigmas), figsize=(2.13 * len(sigmas), 7))
    rng = np.random.default_rng(0)
    for j, sg in enumerate(sigmas):
        m = st[sg, 0]["m"]
        idx = rng.permutation(m)[
            : min(500, m)
        ]  # random draw order, so neither colour sits on top
        v = np.concatenate(
            [
                np.r_[st[sg, b]["t"][idx], st[sg, b]["lo"][idx], st[sg, b]["hi"][idx]]
                for b in range(4)
            ]
        )
        pad = 0.05 * (v.max() - v.min())
        lims = (
            v.min() - pad,
            v.max() + pad,
        )  # one range per column, equal on both axes
        ticks = [
            v
            for v in plt.MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(*lims)
            if lims[0] <= v <= lims[1]
        ]
        for b in range(4):
            a, d = ax[b, j], st[sg, b]
            t, lo, hi = d["t"][idx], d["lo"][idx], d["hi"][idx]
            c = ((lo <= t) & (t <= hi)).astype(int)
            a.axline((0, 0), slope=1, linestyle="dotted", color="black", linewidth=1)
            a.vlines(
                t, lo, hi, linewidths=1 if m > 200 else 1.6, alpha=0.5, colors=COLOR[c]
            )
            a.set_xlim(*lims), a.set_ylim(*lims), a.set_aspect("equal")
            a.set_xticks(ticks), a.set_yticks(ticks)  # the same ticks on both axes
            a.tick_params(labelsize=TICK), a.spines[["top", "right"]].set_visible(False)
        ax[0, j].set_title(scale_title(sg), fontsize=AXIS)
    for k, lab in ((1, "covers"), (0, "does not cover")):
        ax[0, 0].vlines([], [], [], color=COLOR[k], linewidth=4, label=lab)
    ax[3, len(sigmas) // 2].set_xlabel(r"Actual $\kappa$", fontsize=AXIS)
    ax[1, 0].set_ylabel("90% credible interval", fontsize=AXIS)
    ax[1, 0].yaxis.set_label_coords(-0.42, -0.1)
    row_labels(ax)
    fig.subplots_adjust(wspace=0.45, hspace=0.35)
    # below the x-axis label, clear of every panel's diagonal
    h, lab = ax[0, 0].get_legend_handles_labels()
    xl = ax[3, len(sigmas) // 2]
    fig.legend(
        h,
        lab,
        loc="upper center",
        bbox_to_anchor=(0.5, xl.get_position().y0 - 0.055),
        ncol=2,
        frameon=False,
        prop={"size": AXIS},
        handlelength=1.5,
    )
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_coverage(nominal, st, sigmas, path, dpi):
    fig, ax = plt.subplots(4, len(sigmas), figsize=(2.13 * len(sigmas), 7))
    for j, sg in enumerate(sigmas):
        for b in range(4):
            a, d = ax[b, j], st[sg, b]
            a.axline(
                (0, 0),
                slope=1,
                linestyle="dashed",
                color="black",
                linewidth=1,
                zorder=0,
            )
            a.scatter(nominal, d["cov"], color=COLOR[1], s=10, zorder=2)
            a.set_xlim(0, 1), a.set_ylim(0, 1)
            a.set_xticks([0.05, 0.5, 0.95], [0.05, 0.5, 0.95])
            a.set_yticks([0.05, 0.5, 0.95], [0.05, 0.5, 0.95])
            a.tick_params(labelsize=TICK), a.spines[["top", "right"]].set_visible(False)
        ax[0, j].set_title(scale_title(sg), fontsize=AXIS)
    ax[3, len(sigmas) // 2].set_xlabel("Nominal coverage", fontsize=AXIS)
    ax[1, 0].set_ylabel("Empirical coverage", fontsize=AXIS)
    ax[1, 0].yaxis.set_label_coords(-0.35, -0.1)
    row_labels(ax)
    fig.subplots_adjust(wspace=0.4, hspace=0.45)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--samples", nargs="+", required=True, help="tag=path to a sample_mosaic file"
    )
    p.add_argument("--sigma", nargs="+", type=float, default=[4.0, 8.0], help="arcmin")
    p.add_argument("--prefix", default="twostage102_test")
    p.add_argument("--out", default="images_to_maps/dc2/results/figures")
    p.add_argument("--dpi", type=int, default=200)
    a = p.parse_args(argv)
    plt.rcParams["font.family"] = "serif"
    sigmas = [None, *a.sigma]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    i90 = int(np.argmin(np.abs(LEVELS - 0.9)))
    for item in a.samples:
        tag, path = item.split("=", 1)
        nominal, st, n_scored = stats(path, sigmas)
        print(
            f"{tag}: 90% coverage (nominal {nominal[i90]:.4f}), bins 1-4; tiles scored {n_scored}"
        )
        for sg in sigmas:
            print(
                f"  {scale_title(sg).replace(chr(10), ' '):38s}: "
                + " ".join(f"{st[sg, b]['cov'][i90]:.3f}" for b in range(4))
            )
        stem = f"{a.prefix}_{tag}"
        plot_intervals(
            st, sigmas, out / f"{stem}_credibleintervals_smoothed_kappa.png", a.dpi
        )
        plot_coverage(
            nominal, st, sigmas, out / f"{stem}_coverageprobs_smoothed_kappa.png", a.dpi
        )


if __name__ == "__main__":
    main()
