"""Checks for the DC2 mosaic grid, ownership, resampling, shear rotation and splits.

Run from the repo root: ``python -m pytest images_to_maps/dc2/test_mosaic.py``. Tests that need
the 34 tracts' WCS read the committed header cache (``two_stage/splits/tract_wcs_dc2_34.json``).
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage

from images_to_maps.dc2.mosaic import (
    NATIVE_TILES,
    TILE_DEG,
    MosaicGrid,
    angular_separation_deg,
    load_splits,
    load_tract_wcs,
    native_index,
    native_to_pixel,
    ownership,
    resample_area,
    resample_nearest,
    shear_to_grid,
    world_to_native,
)

SPLITS = Path(__file__).parent / "two_stage/splits/dc2_34.yaml"
WCS_CACHE = Path(__file__).parent / "two_stage/splits/tract_wcs_dc2_34.json"


@pytest.fixture(scope="module")
def tract_wcs():
    tracts = yaml.safe_load(SPLITS.read_text())["tracts"]
    return load_tract_wcs(tracts, cache=WCS_CACHE)


@pytest.fixture(scope="module")
def grid(tract_wcs):
    return MosaicGrid.covering(tract_wcs)


@pytest.fixture(scope="module")
def own(grid, tract_wcs):
    return ownership(grid, tract_wcs)


def test_round_trip(grid):
    rng = np.random.default_rng(0)
    r = rng.uniform(0, grid.height - 1, 1000)
    c = rng.uniform(0, grid.width - 1, 1000)
    ra, dec = grid.grid_to_world(r, c)
    r2, c2 = grid.world_to_grid(ra, dec)
    np.testing.assert_allclose(r2, r, atol=1e-8)
    np.testing.assert_allclose(c2, c, atol=1e-8)


def test_centre_and_orientation():
    g = MosaicGrid(x_min=-10, y_min=-10, height=21, width=21)
    ra, dec = g.grid_to_world(10, 10)  # array centre = ZEA pixel (0, 0)
    assert abs(ra - g.ra0) < 1e-9 and abs(dec - g.dec0) < 1e-9
    ra_n, dec_n = g.grid_to_world(11, 10)  # +row is north
    assert dec_n > dec and abs(ra_n - ra) < 1e-9
    ra_w, _ = g.grid_to_world(10, 11)  # +col is toward decreasing RA
    assert ra_w < ra


def jacobian(grid, r, c, h=1e-3):
    """d(east, north) in degrees per grid unit, local tangent plane."""
    ra, dec = grid.grid_to_world(r, c)
    out = []
    for dr, dc in ((h, 0), (0, h)):
        ra1, dec1 = grid.grid_to_world(r + dr, c + dc)
        dra = (ra1 - ra + 180) % 360 - 180
        out.append([dra * np.cos(np.deg2rad(dec)) / h, (dec1 - dec) / h])
    return np.array(out)  # rows: d/drow, d/dcol ; columns: east, north


def test_equal_area_and_shape(grid):
    rng = np.random.default_rng(1)
    for r, c in zip(rng.uniform(0, grid.height, 50), rng.uniform(0, grid.width, 50)):
        j = jacobian(grid, r, c)
        area = abs(np.linalg.det(j))
        assert abs(area / TILE_DEG**2 - 1) < 1e-5  # equal area
        lr, lc = np.linalg.norm(j[0]), np.linalg.norm(j[1])
        assert abs(lr / lc - 1) < 0.006  # shapes within 0.6% over the grid
        cosang = j[0] @ j[1] / lr / lc
        assert abs(cosang) < 0.006  # axes orthogonal on the sky


def test_psi(grid):
    # zero on the central meridian, antisymmetric about it
    ra_c = np.full(7, grid.ra0)
    dec = np.linspace(-38.5, -34.5, 7)
    np.testing.assert_allclose(grid.psi(ra_c, dec), 0, atol=1e-9)
    p_e = grid.psi(np.full(7, grid.ra0 + 8), dec)
    p_w = grid.psi(np.full(7, grid.ra0 - 8), dec)
    np.testing.assert_allclose(p_e, -p_w, atol=1e-9)
    assert (p_e > 0).all()
    # independent estimate from the east direction: west = (cos psi, sin psi) in (col, row)
    for ra, d in [(71.6, -34.2), (52.2, -38.7), (66.0, -36.0)]:
        r0, c0 = grid.world_to_grid(ra, d)
        r1, c1 = grid.world_to_grid(ra - 1e-4 / np.cos(np.deg2rad(d)), d)  # step west
        psi_w = np.arctan2(r1 - r0, c1 - c0)
        assert abs(psi_w - grid.psi(ra, d)) < np.deg2rad(0.3)
    # spherical-geometry estimate: for an azimuthal projection about (a0, d0), local north
    # turns by the angle between the meridian and the great circle to the projection centre
    # minus that great circle's bearing in the plane. Check magnitude: about dRA * sin(dec).
    ra, d = 71.6, -36.0
    approx = np.deg2rad((ra - grid.ra0) * np.sin(np.deg2rad(-d)))
    assert abs(grid.psi(ra, d) - approx) < np.deg2rad(0.3)


def test_psi_matches_tract_grids(grid, tract_wcs):
    """At each tract centre the tract's +y is north, so its grid is rotated by psi in the mosaic."""
    for t, w in tract_wcs.items():
        ra, dec = w.wcs.crval
        x0, y0 = w.wcs.crpix - 1  # 0-based centre pixel
        ra1, dec1 = w.pixel_to_world_values(x0, y0 + 1000)  # tract +y
        r0, c0 = grid.world_to_grid(ra, dec)
        r1, c1 = grid.world_to_grid(ra1, dec1)
        angle = np.arctan2(-(c1 - c0), r1 - r0)
        assert abs(angle - grid.psi(ra, dec)) < np.deg2rad(0.01), t


def test_shear_rotation_algebra():
    rng = np.random.default_rng(2)
    g1, g2, psi = rng.normal(size=(3, 100))
    a1, a2 = shear_to_grid(*shear_to_grid(g1, g2, psi), -psi)
    np.testing.assert_allclose(a1, g1, atol=1e-12)
    np.testing.assert_allclose(a2, g2, atol=1e-12)
    np.testing.assert_allclose(
        np.hypot(*shear_to_grid(g1, g2, psi)), np.hypot(g1, g2), atol=1e-12
    )
    b1, b2 = shear_to_grid(g1, g2, np.pi / 2)  # spin 2: a quarter turn flips the sign
    np.testing.assert_allclose(b1, -g1, atol=1e-12)
    np.testing.assert_allclose(b2, -g2, atol=1e-12)


def test_native_convention(tract_wcs):
    w = tract_wcs[3834]
    x, y = native_to_pixel(np.array([0, 54, 107]), np.array([0, 54, 107]))
    ra, dec = w.pixel_to_world_values(x, y)
    r, c = world_to_native(w, ra, dec)
    np.testing.assert_allclose(r, [0, 54, 107], atol=1e-6)
    np.testing.assert_allclose(c, [0, 54, 107], atol=1e-6)
    # tile edges: pixel 256c - 0.5 starts tile c (the cache's floor((p + 0.5) / 256))
    assert native_index((255.5 - 127.5) / 256) == 1
    assert native_index((255.49 - 127.5) / 256) == 0


def test_ownership(grid, own, tract_wcs):
    owned = own.owner >= 0
    assert owned.sum() > 0
    assert (
        ndimage.binary_fill_holes(owned) == owned
    ).all()  # no gaps inside the mosaic
    assert set(np.unique(own.owner[owned])) == set(tract_wcs)
    # brute-force check on random owned tiles: owner covers the tile and is the nearest such centre
    rng = np.random.default_rng(3)
    rr, cc = np.nonzero(owned)
    for i in rng.choice(rr.size, 300, replace=False):
        ra, dec = grid.grid_to_world(rr[i], cc[i])
        cand = []
        for t, w in tract_wcs.items():
            r, c = world_to_native(w, ra, dec)
            if (
                0 <= native_index(r) < NATIVE_TILES
                and 0 <= native_index(c) < NATIVE_TILES
            ):
                cand.append((float(angular_separation_deg(ra, dec, *w.wcs.crval)), t))
        assert min(cand)[1] == own.owner[rr[i], cc[i]]
    # unowned tiles are outside every tract grid
    for i in rng.choice(np.flatnonzero(~owned), 200, replace=False):
        r0, c0 = np.unravel_index(i, owned.shape)
        ra, dec = grid.grid_to_world(r0, c0)
        for w in tract_wcs.values():
            r, c = world_to_native(w, ra, dec)
            assert not (
                0 <= native_index(r) < NATIVE_TILES
                and 0 <= native_index(c) < NATIVE_TILES
            )


def test_resampling(grid, own, tract_wcs):
    sub = {
        t: tract_wcs[t] for t in (3833, 3834, 4031, 4032)
    }  # a 2 x 2 block, cross-ring
    owned = np.isin(own.owner, list(sub))
    const = {t: np.full((NATIVE_TILES, NATIVE_TILES, 2), 3.0) for t in sub}
    for out in (resample_nearest(own, const), resample_area(grid, own, sub, const)):
        np.testing.assert_allclose(out[owned], 3.0)
        assert np.isnan(out[~np.isin(own.owner, list(sub)) & (own.owner >= 0)]).all()
    # index maps: nearest returns the nearest native index; area-weighted returns about the
    # fractional native coordinate (mean of a step function over the tile)
    ridx = np.broadcast_to(
        np.arange(NATIVE_TILES, dtype=float)[:, None], (NATIVE_TILES, NATIVE_TILES)
    )
    rows = {t: ridx.copy() for t in sub}
    near = resample_nearest(own, rows)
    area = resample_area(grid, own, sub, rows)
    np.testing.assert_array_equal(near[owned], native_index(own.native_row[owned]))
    interior = owned & (own.native_row > 0.5) & (own.native_row < NATIVE_TILES - 1.5)
    assert np.abs(area[interior] - own.native_row[interior]).max() < 0.1
    assert np.abs(near[interior] - own.native_row[interior]).max() <= 0.5 + 1e-9


def test_splits(tmp_path):
    s = load_splits(SPLITS)
    assert len(s.tracts) == 34
    assert {s.summary_source[t] for t in s.regions["test"]} == {"A"}
    for k, f in s.npe_folds.items():
        for t in f["train"] + f["val"]:
            assert s.summary_source[t] != k
    d = yaml.safe_load(SPLITS.read_text())
    bad = dict(
        d, npe_folds=dict(d["npe_folds"], A=dict(d["npe_folds"]["A"], val=[3640]))
    )
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="test tract"):
        load_splits(p)
    bad = dict(d, regions=dict(d["regions"], val=[3639, 3833]))
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError, match="partition"):
        load_splits(p)
    for fit in ([3634, 3637], [3828], []):  # outside train / the val tract / empty
        bad = dict(
            d, npe_folds=dict(d["npe_folds"], A=dict(d["npe_folds"]["A"], fit=fit))
        )
        p.write_text(yaml.safe_dump(bad))
        with pytest.raises(ValueError, match="subset of train"):
            load_splits(p)


def test_npe_fit_subsets():
    s = load_splits(SPLITS)
    for k, f in s.npe_folds.items():
        assert len(f["fit"]) == 3 and set(f["fit"]) <= set(f["train"])
        assert not set(f["fit"]) & set(f["val"])
    # fold membership, not fit, decides the summary source
    assert s.summary_source[3632] == "B" and s.summary_source[3637] == "A"


def test_regions_are_contiguous_cells(own):
    s = load_splits(SPLITS)
    reg = s.region_map(own.owner)
    for code in (0, 1, 2):
        _, n = ndimage.label(reg == code)
        assert n == 1, (code, n)
