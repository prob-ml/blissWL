"""Generate the cross-fitted NPE fold configs and crop exclusion lists (two-stage plan, step 3).

For each NPE fold k of the splits file, writes

* ``images_to_maps/dc2/npe_fold/<k>.yaml``: a Hydra config group (package _global_) for
  ``config_train_npe_crossfit.yaml``, setting the fold's tracts (train_k + val_k), its val
  region (the whole val_k tracts), no test region, and the exclusion list;
* ``two_stage/splits/npe_exclude_<k>.txt``: crops dropped by the overlap rule, and val crops
  off the validation lattice.

NPE k reads only its fit tracts (``fit``, a subset of ``train``) and its val tracts. On the val
tracts it keeps every ``npe_folds.val_crop_stride``-th crop row and column from
``val_crop_offset`` (config_two_stage.yaml), so both folds' data fit in the page cache.

Overlap rule: neighbouring tracts overlap, so one galaxy's truth can sit in two tracts. NPE k
may train or validate only on crops whose 4 x 4 interior tiles lie entirely on mosaic tiles owned
by fold-k tracts (train + val, fit or not; or on no tract's cell): NPE k summarises only sky
owned outside its fold. Each interior tile is tested at a 9 x 9 lattice of
points spanning the tile, edges and corners included; the gate (``check_npe_folds``) re-tests
every kept tile at 33 x 33.

Usage (from the repo root, after ``build_mosaic_truth`` has written the geometry)::

    python -m images_to_maps.dc2.two_stage.make_npe_folds
"""

import logging
from pathlib import Path

import hydra
import numpy as np
import yaml
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    MosaicGrid,
    load_splits,
    load_tract_wcs,
    native_index,
    native_to_pixel,
)

LOGGER = logging.getLogger("make_npe_folds")
CROPS = 27  # crops per side of a tract
INTERIOR = 4  # interior tiles per side of a crop


def tile_owners(grid, owner, w, rows, cols, n):
    """Owners of an n x n lattice of points across each native tile (rows, cols): (len, n*n).

    The lattice spans the whole tile, edges and corners included (a tile covers fractional
    coordinates [-0.5, 0.5) about its centre).
    """
    offs = np.linspace(-0.5, 0.5 - 1e-9, n)
    dr, dc = np.meshgrid(offs, offs, indexing="ij")
    r = np.asarray(rows, float)[:, None] + dr.ravel()[None]
    c = np.asarray(cols, float)[:, None] + dc.ravel()[None]
    ra, dec = w.pixel_to_world_values(*native_to_pixel(r, c))
    gr, gc = grid.world_to_grid(ra, dec)
    ir, ic = native_index(gr), native_index(gc)
    inside = (ir >= 0) & (ir < grid.height) & (ic >= 0) & (ic < grid.width)
    out = np.full(ir.shape, -1, np.int64)
    out[inside] = owner[ir[inside], ic[inside]]
    return out


def crop_interior_tiles(cr, cc):
    rr, ccc = np.meshgrid(
        np.arange(INTERIOR) + INTERIOR * cr,
        np.arange(INTERIOR) + INTERIOR * cc,
        indexing="ij",
    )
    return rr.ravel(), ccc.ravel()


def fold_crops(grid, owner, tract_wcs, tracts, fold_tracts, n_points):
    """{tract: (kept crop list, excluded crop list)} for ``tracts`` under the overlap rule."""
    allowed = set(fold_tracts) | {-1}
    out = {}
    for t in tracts:
        kept, dropped = [], []
        for cr in range(CROPS):
            for cc in range(CROPS):
                rows, cols = crop_interior_tiles(cr, cc)
                owners = tile_owners(grid, owner, tract_wcs[t], rows, cols, n_points)
                (kept if set(np.unique(owners)) <= allowed else dropped).append(
                    (cr, cc)
                )
        out[t] = (kept, dropped)
    return out


def crop_name(t, cr, cc):
    return f"tract_{t}_crop_{cr:02d}_{cc:02d}_size_1.pt"


def on_val_lattice(cr, cc, stride, offset):
    return (cr - offset) % stride == 0 and (cc - offset) % stride == 0


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    stride, offset = (
        int(cfg.npe_folds.val_crop_stride),
        int(cfg.npe_folds.val_crop_offset),
    )
    splits = load_splits(Path(cfg.paths.splits))
    tract_wcs = load_tract_wcs(splits.tracts, cache=Path(cfg.paths.tract_wcs))
    geo = np.load(cfg.truth.geometry)
    grid, owner = MosaicGrid.from_json(geo["grid"]), geo["owner"]
    group_dir = Path(cfg.paths.two_stage).parent / "npe_fold"
    group_dir.mkdir(exist_ok=True)
    for k, fold in splits.npe_folds.items():
        tracts = fold["fit"] + fold["val"]
        crops = fold_crops(
            grid, owner, tract_wcs, tracts, fold["train"] + fold["val"], n_points=9
        )
        excl = Path(cfg.paths.two_stage) / "splits" / f"npe_exclude_{k}.txt"
        lines = [f"# NPE fold {k} (make_npe_folds.py)", "# dropped by the overlap rule"]
        for t in tracts:
            lines += [crop_name(t, cr, cc) for cr, cc in crops[t][1]]
        lines.append(f"# val crops off the lattice (stride {stride}, offset {offset})")
        n_val = 0
        for t in fold["val"]:
            for cr, cc in crops[t][0]:
                if on_val_lattice(cr, cc, stride, offset):
                    n_val += 1
                else:
                    lines.append(crop_name(t, cr, cc))
        excl.write_text("\n".join(lines) + "\n")
        n_drop = sum(len(v[1]) for v in crops.values())
        n_fit = sum(len(crops[t][0]) for t in fold["fit"])
        LOGGER.info(
            "fold %s: fit tracts %s, %d train crops; val tracts %s, %d val crops; "
            "%d dropped by the overlap rule -> %s",
            k,
            fold["fit"],
            n_fit,
            fold["val"],
            n_val,
            n_drop,
            excl,
        )
        group = {
            "npe_fold_name": k,
            "surveys": {
                "dc2": {
                    "tracts": sorted(tracts),
                    "split_regions": {
                        "test": None,
                        "val": [
                            {
                                "tract": int(t),
                                "rows": [0, CROPS - 1],
                                "cols": [0, CROPS - 1],
                            }
                            for t in fold["val"]
                        ],
                    },
                    "exclude_file_list_path": str(excl),
                }
            },
        }
        header = (
            f"# @package _global_\n# NPE fold {k}: generated by two_stage/make_npe_folds.py from "
            f"{cfg.paths.splits}; do not edit by hand.\n"
        )
        (group_dir / f"{k}.yaml").write_text(
            header + yaml.safe_dump(group, sort_keys=False)
        )
        LOGGER.info("wrote %s", group_dir / f"{k}.yaml")


if __name__ == "__main__":
    main()
