"""Gate for the NPE folds (two-stage plan, step 3): no NPE trains or validates on sky it summarizes.

For each fold k, every interior tile of every crop that fold k keeps is re-tested at a 33 x 33
lattice of points; all points must lie on mosaic tiles owned by fold-k tracts or by no tract.
Also checks that every excluded file name exists in the crop cache, that the generated fold
configs match the splits file (fit + val tracts), and the kept crop counts: NPE k reads no fold
tract outside fit + val, and keeps exactly the val-lattice crops of its val tracts.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.check_npe_folds
"""

import logging
import os
from pathlib import Path

import hydra
import numpy as np
import yaml
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import MosaicGrid, load_splits, load_tract_wcs
from images_to_maps.dc2.two_stage.make_npe_folds import (
    CROPS,
    crop_interior_tiles,
    on_val_lattice,
    tile_owners,
)

LOGGER = logging.getLogger("check_npe_folds")


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits = load_splits(Path(cfg.paths.splits))
    tract_wcs = load_tract_wcs(splits.tracts, cache=Path(cfg.paths.tract_wcs))
    geo = np.load(cfg.truth.geometry)
    grid, owner = MosaicGrid.from_json(geo["grid"]), geo["owner"]
    cached = set(os.listdir(cfg.paths.dc2_cache))
    stride, offset = (
        int(cfg.npe_folds.val_crop_stride),
        int(cfg.npe_folds.val_crop_offset),
    )
    ok = True
    for k, fold in splits.npe_folds.items():
        tracts = fold["fit"] + fold["val"]
        group = yaml.safe_load(
            (Path(cfg.paths.two_stage).parent / "npe_fold" / f"{k}.yaml").read_text()
        )
        if sorted(group["surveys"]["dc2"]["tracts"]) != sorted(tracts):
            LOGGER.error("fold %s config tracts differ from the splits file", k)
            ok = False
        if [
            r["tract"] for r in group["surveys"]["dc2"]["split_regions"]["val"]
        ] != fold["val"]:
            LOGGER.error("fold %s config val tracts differ from the splits file", k)
            ok = False
        excl_path = Path(group["surveys"]["dc2"]["exclude_file_list_path"])
        excluded = {
            ln.strip()
            for ln in excl_path.read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        }
        missing = excluded - cached
        if missing:
            LOGGER.error(
                "fold %s: %d excluded names not in the cache, e.g. %s",
                k,
                len(missing),
                sorted(missing)[:3],
            )
            ok = False
        allowed = set(fold["train"] + fold["val"]) | {-1}
        bad_tiles = n_tiles = n_fit = n_val = 0
        for t in tracts:
            for cr in range(CROPS):
                for cc in range(CROPS):
                    name = f"tract_{t}_crop_{cr:02d}_{cc:02d}_size_1.pt"
                    if name in excluded:
                        continue
                    if t in fold["val"]:
                        n_val += 1
                        if not on_val_lattice(cr, cc, stride, offset):
                            LOGGER.error("kept val crop %s is off the lattice", name)
                            ok = False
                    else:
                        n_fit += 1
                    if name not in cached:
                        LOGGER.error("kept crop %s is not in the cache", name)
                        ok = False
                    rows, cols = crop_interior_tiles(cr, cc)
                    own = tile_owners(grid, owner, tract_wcs[t], rows, cols, 33)
                    bad = ~np.isin(own, list(allowed)).all(1)  # per interior tile
                    bad_tiles += int(bad.sum())
                    n_tiles += len(rows)
        lattice = len(range(offset, CROPS, stride)) ** 2 * len(fold["val"])
        if n_val != lattice:
            LOGGER.error(
                "fold %s: %d val crops kept, lattice has %d", k, n_val, lattice
            )
            ok = False
        LOGGER.info(
            "fold %s: %d fit crops, %d val crops; kept interior tiles %d, touching sky owned "
            "outside the fold: %d; excluded crops %d",
            k,
            n_fit,
            n_val,
            n_tiles,
            bad_tiles,
            len(excluded),
        )
        ok &= bad_tiles == 0
    LOGGER.info("NPE fold gate %s", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
