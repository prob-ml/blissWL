"""Draw the splits of ``splits/dc2_34.yaml`` on the mosaic grid (``plan_splits.png``).

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.plan_splits_fig
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from images_to_maps.dc2.mosaic import (  # noqa: E402
    MosaicGrid,
    load_splits,
    load_tract_wcs,
    ownership,
)

HERE = Path(__file__).parent
COLORS = [
    "#9ecae1",
    "#3182bd",
    "#E69F00",
    "#D55E00",
]  # train/fold A, train/fold B, val, test


def main() -> None:
    splits = load_splits(HERE / "splits/dc2_34.yaml")
    wcs = load_tract_wcs(splits.tracts, cache=HERE / "splits/tract_wcs_dc2_34.json")
    grid = MosaicGrid.covering(wcs)
    owner = ownership(grid, wcs).owner
    code = {}
    for t in splits.tracts:
        region, fold = splits.region_of(t), splits.fold_of(t)
        code[t] = {"test": 3, "val": 2}.get(region, 0 if fold == "A" else 1)
    img = np.full(owner.shape, np.nan)
    for t, c in code.items():
        img[owner == t] = c
    rows, cols = np.mgrid[0 : grid.height, 0 : grid.width]

    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.imshow(
        img,
        origin="lower",
        cmap=ListedColormap(COLORS),
        vmin=-0.5,
        vmax=3.5,
        interpolation="nearest",
    )
    for t in splits.tracts:
        m = owner == t
        ax.contour(
            cols, rows, m.astype(float), levels=[0.5], colors="white", linewidths=0.6
        )
        light = code[t] in (0, 2)
        ax.text(
            cols[m].mean(),
            rows[m].mean(),
            str(t),
            ha="center",
            va="center",
            fontsize=7,
            color="black" if light else "white",
        )
    fold_a = np.isin(
        owner, splits.npe_folds["A"]["train"] + splits.npe_folds["A"]["val"]
    )
    ax.contour(
        cols, rows, fold_a.astype(float), levels=[0.5], colors="k", linewidths=1.8
    )
    test = np.isin(owner, splits.regions["test"])
    ax.contour(
        cols,
        rows,
        test.astype(float),
        levels=[0.5],
        colors="k",
        linewidths=1.8,
        linestyles="--",
    )
    for ra in range(52, 74, 4):
        r, c = grid.world_to_grid(np.full(50, ra), np.linspace(-39.2, -33.6, 50))
        ax.plot(c, r, color="0.4", lw=0.4)
        r0, c0 = grid.world_to_grid(ra, -38.9)
        ax.text(c0, -6, f"{ra}°", ha="center", va="top", fontsize=8)
    for dec in (-38, -37, -36, -35):
        r, c = grid.world_to_grid(np.linspace(49, 75, 80), np.full(80, dec))
        ax.plot(c, r, color="0.4", lw=0.4)
        r0, _ = grid.world_to_grid(51.0, dec)
        ax.text(grid.width + 4, r0, f"{dec}°", ha="left", va="center", fontsize=8)
    ax.set_xlim(-0.5, grid.width - 0.5)
    ax.set_ylim(-0.5, grid.height - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("RA (east to the left)", fontsize=10, labelpad=16)
    ax.yaxis.set_label_position("right")
    ax.set_ylabel("Dec", fontsize=10, labelpad=30)
    n = {k: sum(v == k for v in code.values()) for k in range(4)}
    handles = [
        Patch(color=COLORS[0], label=f"stage-2 train · NPE fold A ({n[0]})"),
        Patch(color=COLORS[1], label=f"stage-2 train · NPE fold B ({n[1]})"),
        Patch(color=COLORS[2], label=f"stage-2 val · NPE fold B ({n[2]})"),
        Patch(color=COLORS[3], label=f"test, summaries from NPE A ({n[3]})"),
        plt.Line2D([], [], color="k", lw=1.8, label="fold A | fold B boundary"),
        plt.Line2D([], [], color="k", lw=1.8, ls="--", label="test boundary"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    ax.set_title(
        "Splits on the mosaic grid (each tile owned by the nearest tract centre)",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.02, right=0.92, top=0.92, bottom=0.2)
    fig.savefig(HERE / "plan_splits.png", dpi=150)


if __name__ == "__main__":
    main()
