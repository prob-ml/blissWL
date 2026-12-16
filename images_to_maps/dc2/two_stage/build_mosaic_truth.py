"""Build the mosaic geometry and the true lensing maps on the mosaic (two-stage plan, step 2).

Geometry (``truth.geometry``): the grid, each tile's owning tract and fractional native
(row, col), tile-centre RA/Dec, the shear-rotation angle psi, and region codes (train 0, val 1,
test 2, none -1). The grid covers every tract of the splits file; tiles are owned by its
``owner_tracts`` (all tracts, or, with a single stage-1 NPE, all but its tracts and the unused
ones). ``stage1_footprint`` marks the sky kept out of stage 2 for the stage-1 NPE (all False for
cross-fitted splits).

Truth (``truth.output``): per-tile plain means of cosmoDC2 ``shear_1``, ``shear_2`` and
``convergence`` over galaxies binned by true redshift, with the cache's selection
(``generate_dc2_cache``: truth_type 1 with a cosmoDC2 match, merged per tract and deduplicated
on ``cosmodc2_id``), galaxies placed by their RA/Dec on the mosaic (no interpolation). Shear is
rotated into the grid frame with psi at the tile centre. Channels (H, W, 12): shear_1 bins 1-4,
shear_2 bins 1-4, convergence bins 1-4; ``count`` (H, W, 4); unowned tiles and empty tiles NaN.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.build_mosaic_truth
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import pyarrow.parquet as pq
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import (
    FieldSplits,
    MosaicGrid,
    load_splits,
    load_tract_wcs,
    native_index,
    ownership,
    shear_to_grid,
)

LOGGER = logging.getLogger("build_mosaic_truth")
COLUMNS = [
    "ra",
    "dec",
    "redshift",
    "convergence",
    "shear_1",
    "shear_2",
    "cosmodc2_id",
    "truth_type",
]
CHANNELS = [
    f"{f}_bin{b + 1}" for f in ("shear_1", "shear_2", "convergence") for b in range(4)
]


def build_geometry(cfg: DictConfig):
    splits = load_splits(Path(cfg.paths.splits))
    tract_wcs = load_tract_wcs(
        splits.tracts, dc2_root=Path(cfg.paths.dc2), cache=Path(cfg.paths.tract_wcs)
    )
    grid = MosaicGrid.covering(
        tract_wcs, margin=cfg.mosaic.margin, ra0=cfg.mosaic.ra0, dec0=cfg.mosaic.dec0
    )
    if isinstance(splits, FieldSplits):
        own = splits.ownership(grid, tract_wcs)
    else:
        own = ownership(grid, {t: tract_wcs[t] for t in splits.owner_tracts})
    ra, dec = grid.tile_centers()
    psi = grid.psi(ra, dec)
    region = splits.region_map(own.owner, grid, tract_wcs)
    if isinstance(splits, FieldSplits):
        foot = splits.stage1_footprint(grid, tract_wcs)
    else:
        foot = np.zeros(grid.shape, bool)
    LOGGER.info(
        "grid %s; %d owner tracts; owned tiles %d; regions %s; owned tiles in no region %d "
        "(%d in the stage-1 footprint)",
        grid.shape,
        len(splits.owner_tracts),
        (own.owner >= 0).sum(),
        {
            k: int((region == v).sum())
            for k, v in {"train": 0, "val": 1, "test": 2}.items()
        },
        ((own.owner >= 0) & (region < 0)).sum(),
        ((own.owner >= 0) & foot).sum(),
    )
    return splits, tract_wcs, grid, own, ra, dec, psi, region, foot


def galaxy_tiles(grid: MosaicGrid, owned: np.ndarray, path: Path):
    """One catalog parquet's galaxies that land in owned mosaic tiles."""
    t = pq.read_table(path, columns=COLUMNS).to_pandas()
    t = t[(t.truth_type == 1) & (t.cosmodc2_id >= 0)]
    r, c = grid.world_to_grid(t.ra.values, t.dec.values)
    ir, ic = native_index(r), native_index(c)
    ok = (ir >= 0) & (ir < grid.height) & (ic >= 0) & (ic < grid.width)
    ok[ok] &= owned[ir[ok], ic[ok]]
    t = t[ok]
    return {
        "id": t.cosmodc2_id.values.astype(np.int64),
        "tile": (ir[ok] * grid.width + ic[ok]).astype(np.int64),
        "z": t.redshift.values.astype(np.float64),
        "vals": np.stack(
            [t.shear_1.values, t.shear_2.values, t.convergence.values], 1
        ).astype(np.float64),
    }


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits, tract_wcs, grid, own, ra, dec, psi, region, foot = build_geometry(cfg)
    out = Path(cfg.truth.geometry)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        grid=np.array(json.dumps(grid.to_dict())),
        owner=own.owner,
        native_row=own.native_row,
        native_col=own.native_col,
        ra=ra,
        dec=dec,
        psi=psi,
        region=region,
        stage1_footprint=foot,
        splits=np.array(Path(cfg.paths.splits).read_text()),
    )
    LOGGER.info("wrote %s", out)

    owned = own.owner >= 0
    parts = []
    for path in sorted(Path(cfg.paths.dc2_catalog).glob("tract_*.parquet")):
        g = galaxy_tiles(grid, owned, path)
        if g["id"].size:
            parts.append(g)
            LOGGER.info("%s: %d galaxies in owned tiles", path.name, g["id"].size)
    gal = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, first = np.unique(gal["id"], return_index=True)
    LOGGER.info(
        "galaxies %d, unique cosmodc2_id %d (duplicates across tract catalogs dropped)",
        gal["id"].size,
        first.size,
    )
    gal = {k: v[np.sort(first)] for k, v in gal.items()}

    edges = np.asarray(cfg.mosaic.redshift_edges)
    zbin = np.zeros(gal["z"].size, np.int64)
    for i, q in enumerate(edges):  # as LensingDC2DataModule.bin_catalog_by_redshift
        zbin[gal["z"] > q] = i
    n_tiles = grid.height * grid.width
    idx = gal["tile"] * 4 + zbin
    count = np.bincount(idx, minlength=n_tiles * 4).reshape(grid.height, grid.width, 4)
    sums = np.stack(
        [
            np.bincount(idx, weights=gal["vals"][:, k], minlength=n_tiles * 4)
            for k in range(3)
        ],
        -1,
    ).reshape(grid.height, grid.width, 4, 3)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / count[..., None]
    g1, g2 = shear_to_grid(mean[..., 0], mean[..., 1], psi[..., None])
    truth = np.concatenate([g1, g2, mean[..., 2]], -1)  # (H, W, 12) in CHANNELS order
    truth[~owned] = np.nan
    empty = (count == 0) & owned[..., None]
    LOGGER.info(
        "owned (tile, bin) cells with no galaxies: %d of %d",
        empty.sum(),
        owned.sum() * 4,
    )
    np.savez(
        Path(cfg.truth.output),
        truth=truth.astype(np.float32),
        count=count.astype(np.int32),
        channels=np.array(CHANNELS),
        owned=owned,
        redshift_edges=edges,
        shear_frame=np.array("grid (rotated by psi from local west/north)"),
    )
    LOGGER.info("wrote %s", cfg.truth.output)


if __name__ == "__main__":
    main()
