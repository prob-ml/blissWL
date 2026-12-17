"""Checks for the DC2 mosaic grid, ownership, resampling, shear rotation and splits.

Run from the repo root: ``python -m pytest images_to_maps/dc2/test_mosaic.py``. Tests that need
the tracts' WCS read the committed header caches (``two_stage/splits/tract_wcs_dc2_34.json`` and
``tract_wcs_dc2_57.json``, ``tract_wcs_dc2_102.json``).
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage

from images_to_maps.dc2.mosaic import (
    NATIVE_TILES,
    REGION_CODES,
    TILE_DEG,
    FieldSplits,
    MosaicGrid,
    Splits,
    angular_separation_deg,
    load_splits,
    load_tract_wcs,
    native_index,
    native_to_pixel,
    ownership,
    resample_area,
    resample_nearest,
    shear_to_grid,
    tract_footprint,
    world_to_native,
)

SPLITS = Path(__file__).parent / "two_stage/splits/dc2_34.yaml"
WCS_CACHE = Path(__file__).parent / "two_stage/splits/tract_wcs_dc2_34.json"
SPLITS_57 = Path(__file__).parent / "two_stage/splits/dc2_57.yaml"
WCS_CACHE_57 = Path(__file__).parent / "two_stage/splits/tract_wcs_dc2_57.json"
NPE_FOLD_E = Path(__file__).parent / "npe_fold/E.yaml"
# crop images of a tract span these native tile coordinates (4 x 4 interiors + 2-tile border)
IMAGE_LO, IMAGE_HI = -2.5, NATIVE_TILES + 1.5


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


# ---------------------------------------------------------------------------------------------
# the 57-tract layout: one stage-1 NPE on its own tracts, stage-2 regions as tile rectangles


@pytest.fixture(scope="module")
def splits_57():
    return load_splits(SPLITS_57)


@pytest.fixture(scope="module")
def tract_wcs_57(splits_57):
    return load_tract_wcs(splits_57.tracts, cache=WCS_CACHE_57)


@pytest.fixture(scope="module")
def grid_57(tract_wcs_57):
    return MosaicGrid.covering(tract_wcs_57)


@pytest.fixture(scope="module")
def own_57(splits_57, grid_57, tract_wcs_57):
    return ownership(grid_57, {t: tract_wcs_57[t] for t in splits_57.owner_tracts})


@pytest.fixture(scope="module")
def region_57(splits_57, grid_57, own_57, tract_wcs_57):
    return splits_57.region_map(own_57.owner, grid_57, tract_wcs_57)


def test_wcs_cache_57_extends_34(tract_wcs, tract_wcs_57):
    assert len(tract_wcs_57) == 57 and set(tract_wcs) <= set(tract_wcs_57)
    for t, w in tract_wcs.items():
        assert w.to_header_string() == tract_wcs_57[t].to_header_string()


def test_field_splits(splits_57):
    s = splits_57
    assert isinstance(s, FieldSplits) and isinstance(load_splits(SPLITS), Splits)
    assert len(s.tracts) == 57 and len(s.owner_tracts) == 52
    assert s.stage1 == {"name": "E", "fit": [3642, 3836, 4034], "val": [4235]}
    assert s.unused == [3453] and s.buffer_tiles == 2
    assert not set(s.owner_tracts) & {3642, 3836, 4034, 4235, 3453}
    assert set(s.summary_source) == set(s.owner_tracts)
    assert set(s.summary_source.values()) == {"E"}
    assert s.fold_of(3642) == "E" and s.fold_of(4235) == "E" and s.fold_of(3828) is None
    assert s.npe_folds == {
        "E": {"train": s.stage1["fit"], "fit": s.stage1["fit"], "val": s.stage1["val"]}
    }


def test_field_splits_match_npe_config(splits_57):
    """The config the stage-1 NPE was trained with names the splits file's stage-1 tracts."""
    dc2 = yaml.safe_load(NPE_FOLD_E.read_text())["surveys"]["dc2"]
    s1 = splits_57.stage1
    assert yaml.safe_load(NPE_FOLD_E.read_text())["npe_fold_name"] == s1["name"]
    assert sorted(dc2["tracts"]) == sorted(s1["fit"] + s1["val"])
    assert [v["tract"] for v in dc2["split_regions"]["val"]] == s1["val"]
    assert all(
        v["rows"] == [0, 26] and v["cols"] == [0, 26]
        for v in dc2["split_regions"]["val"]
    )
    assert dc2["split_regions"]["test"] is None


def test_field_splits_errors(tmp_path):
    d = yaml.safe_load(SPLITS_57.read_text())
    p = tmp_path / "bad.yaml"

    def fails(match, **change):
        p.write_text(yaml.safe_dump(dict(d, **change)))
        with pytest.raises(ValueError, match=match):
            load_splits(p)

    r = d["regions"]
    fails("overlap", regions=dict(r, train={"x": [-38, None], "y": [None, None]}))
    fails("overlap", regions=dict(r, val={"x": [-437, -37], "y": [89, None]}))
    fails("empty range", regions=dict(r, test={"x": [-37, -437], "y": [-310, 90]}))
    fails("integers", regions=dict(r, test={"x": [-437.5, -37], "y": [-310, 90]}))
    fails("regions must be", regions={k: r[k] for k in ("train", "test")})
    fails("overlap", stage1=dict(d["stage1"], val=[3642]))
    fails("overlap", unused=[4235])
    fails("not in tracts", stage1=dict(d["stage1"], val=[9999]))
    fails("fit and val", stage1=dict(d["stage1"], val=[]))
    fails("buffer_tiles", stage1=dict(d["stage1"], buffer_tiles=-1))
    fails("unknown keys", npe_folds={})


def test_field_regions(splits_57, grid_57, own_57, region_57, tract_wcs_57):
    s, reg, owner = splits_57, region_57, own_57.owner
    assert set(np.unique(owner)) - {-1} == set(s.owner_tracts)
    # tile counts of the layout (fixed 2026-12-12)
    n = {k: int((reg == v).sum()) for k, v in REGION_CODES.items()}
    assert n == {"train": 332130, "val": 48402, "test": 160000}
    # the test region is a full 400 x 400 square; every region is one connected piece
    rows, cols = np.nonzero(reg == REGION_CODES["test"])
    assert rows.max() - rows.min() + 1 == 400 and cols.max() - cols.min() + 1 == 400
    for code in REGION_CODES.values():
        assert ndimage.label(reg == code)[1] == 1, code
    # regions are owned tiles outside the stage-1 footprint
    foot = s.stage1_footprint(grid_57, tract_wcs_57)
    assert (owner[reg >= 0] >= 0).all() and not foot[reg >= 0].any()
    # layout: val is north of the test square in the same columns; train is west of both
    vr, vc = np.nonzero(reg == REGION_CODES["val"])
    tc = np.nonzero(reg == REGION_CODES["train"])[1]
    assert (
        vr.min() == rows.max() + 1 and vc.min() >= cols.min() and vc.max() <= cols.max()
    )
    assert tc.min() == cols.max() + 1


def test_field_regions_do_not_depend_on_grid_extent(
    splits_57, tract_wcs_57, grid_57, region_57
):
    big = MosaicGrid.covering(tract_wcs_57, margin=9)
    own = ownership(big, {t: tract_wcs_57[t] for t in splits_57.owner_tracts})
    reg = splits_57.region_map(own.owner, big, tract_wcs_57)
    assert (reg[7:-7, 7:-7] == region_57).all()
    inner = np.zeros(big.shape, bool)
    inner[7:-7, 7:-7] = True
    assert (reg[~inner] == -1).all()


def test_field_region_errors(splits_57, grid_57, own_57, tract_wcs_57):
    # a test square moved onto the stage-1 sky, or off the grid, is refused
    for dx, match in ((-10, "stage-1 footprint"), (-5000, "beyond the mosaic grid")):
        box = {"x": (-437 + dx, -37 + dx), "y": (-310, 90)}
        regions = dict(
            splits_57.regions, test=box, val={"x": (None, None), "y": (9000, None)}
        )
        regions["train"] = {"x": (9000, None), "y": (None, 9000)}
        s = FieldSplits(
            splits_57.tracts, splits_57.stage1, splits_57.unused, regions, 2
        )
        with pytest.raises(ValueError, match=match):
            s.region_map(own_57.owner, grid_57, tract_wcs_57)
    # an ownership map that includes a stage-1 tract is refused
    own_all = ownership(grid_57, tract_wcs_57)
    with pytest.raises(ValueError, match="outside owner_tracts"):
        splits_57.region_map(own_all.owner, grid_57, tract_wcs_57)


def test_tract_footprint(grid_57, tract_wcs_57):
    w = tract_wcs_57[4235]
    ra, dec = grid_57.tile_centers()
    r, c = world_to_native(w, ra, dec)
    inside_images = (r > IMAGE_LO) & (r < IMAGE_HI) & (c > IMAGE_LO) & (c < IMAGE_HI)
    foot = tract_footprint(grid_57, w, 2)
    assert foot[
        inside_images
    ].all()  # contains every tile centred on a crop-image pixel
    assert (tract_footprint(grid_57, w, 0) <= foot).all() and foot.sum() < 114**2


def test_stage2_tiles_share_no_pixels_with_stage1_images(
    splits_57, grid_57, region_57, tract_wcs_57
):
    """No part of a stage-2 region tile lies in a crop image of a stage-1 tract."""
    rows, cols = np.nonzero(region_57 >= 0)
    edge = np.linspace(-0.5, 0.5, 5)
    dr, dc = (
        a.ravel() for a in np.meshgrid(edge, edge, indexing="ij")
    )  # corners, edges, inside
    checked = 0
    for t in splits_57.stage1["fit"] + splits_57.stage1["val"]:
        w = tract_wcs_57[t]
        # only tiles near the tract can overlap it
        r0, c0 = world_to_native(w, *grid_57.grid_to_world(rows, cols))
        near = (np.abs(r0 - 54) < 70) & (np.abs(c0 - 54) < 70)
        ra, dec = grid_57.grid_to_world(rows[near, None] + dr, cols[near, None] + dc)
        r, c = world_to_native(w, ra, dec)
        hit = (r > IMAGE_LO) & (r < IMAGE_HI) & (c > IMAGE_LO) & (c < IMAGE_HI)
        checked += int(near.sum())
        assert not hit.any(), t
    assert checked > 1000  # the test square is next to tract 3642


# ---------------------------------------------------------------------------------------------
# the 102-tract layout: the 57-tract layout plus training tracts north and south of it

SPLITS_102 = SPLITS_57.parent / "dc2_102.yaml"


@pytest.fixture(scope="module")
def layout_102():
    s = load_splits(SPLITS_102)
    w = load_tract_wcs(s.tracts, cache=SPLITS_57.parent / "tract_wcs_dc2_102.json")
    g = MosaicGrid.covering(w)
    own = s.ownership(g, w)
    return s, w, g, own, s.region_map(own.owner, g, w)


def test_extension_keeps_the_57_tract_layout(
    layout_102, splits_57, tract_wcs_57, grid_57, own_57, region_57
):
    s, w, g, own, reg = layout_102
    assert (s.stage1, s.unused, s.regions, s.buffer_tiles) == (
        splits_57.stage1,
        splits_57.unused,
        splits_57.regions,
        splits_57.buffer_tiles,
    )
    assert set(s.tracts) - set(s.extension_tracts) == set(splits_57.tracts)
    assert len(s.extension_tracts) == 45 and len(s.owner_tracts) == 97
    for t in splits_57.tracts:
        assert w[t].to_header_string() == tract_wcs_57[t].to_header_string()
    r, c = grid_57.y_min - g.y_min, grid_57.x_min - g.x_min
    sl = (slice(r, r + grid_57.height), slice(c, c + grid_57.width))
    old = own_57.owner >= 0
    assert (own.owner[sl][old] == own_57.owner[old]).all()
    assert (own.native_row[sl][old] == own_57.native_row[old]).all()
    assert (own.native_col[sl][old] == own_57.native_col[old]).all()
    assert (reg[sl][old] == region_57[old]).all()
    # val and test have no other tiles; without an extension the method is the plain rule
    for k in ("val", "test"):
        assert (reg == REGION_CODES[k]).sum() == (region_57 == REGION_CODES[k]).sum()
    plain = splits_57.ownership(grid_57, tract_wcs_57)
    assert (plain.owner == own_57.owner).all()


def test_extension_gap_and_stage1_sky(layout_102):
    s, w, g, own, reg = layout_102
    new = np.isin(own.owner, s.extension_tracts)
    train = new & (reg == REGION_CODES["train"])
    assert train.sum() > 400_000 and (reg[new & ~train] == -1).all()
    assert not (train & s.stage1_footprint(g, w)).any()
    held = np.argwhere(np.isin(reg, (REGION_CODES["val"], REGION_CODES["test"])))
    # Chebyshev distance to the held-out tiles, by brute force on a random subset and its nearest
    rng = np.random.default_rng(0)
    pts = np.argwhere(train)
    d = np.array(
        [np.abs(held - p).max(1).min() for p in pts[rng.choice(len(pts), 400)]]
    )
    assert d.min() > 64
    near = np.argwhere(new & ~train & ~s.stage1_footprint(g, w, extra_tiles=1))
    d = np.array(
        [np.abs(held - p).max(1).min() for p in near[rng.choice(len(near), 400)]]
    )
    assert d.max() <= 64


def test_extension_shares_no_pixels_with_stage1_images(layout_102):
    s, w, g, own, reg = layout_102
    rows, cols = np.nonzero(
        np.isin(own.owner, s.extension_tracts) & (reg == REGION_CODES["train"])
    )
    for t in s.stage1["fit"] + s.stage1["val"]:
        for dr in (-0.5, 0.0, 0.5):
            for dc in (-0.5, 0.0, 0.5):
                r, c = world_to_native(w[t], *g.grid_to_world(rows + dr, cols + dc))
                hit = (r > IMAGE_LO) & (r < IMAGE_HI) & (c > IMAGE_LO) & (c < IMAGE_HI)
                assert not hit.any(), t


def test_extension_errors(tmp_path):
    def load(**kw):
        d = yaml.safe_load(SPLITS_102.read_text())
        d["extension"].update(kw)
        p = tmp_path / "s.yaml"
        p.write_text(yaml.safe_dump(d))
        return load_splits(p)

    for bad in ({"gap_tiles": -1}, {"tracts": [3642]}, {"tracts": [1]}, {"tracts": []}):
        with pytest.raises(ValueError):
            load(**bad)


SPLITS_102G = SPLITS_57.parent / "dc2_102g.yaml"


@pytest.fixture(scope="module")
def layout_102g():
    s = load_splits(SPLITS_102G)
    w = load_tract_wcs(s.tracts, cache=SPLITS_57.parent / "tract_wcs_dc2_102g.json")
    g = MosaicGrid.covering(w)
    own = s.ownership(g, w)
    return s, w, g, own, s.region_map(own.owner, g, w)


def test_layout_102g_keeps_owners_and_test(layout_102, layout_102g):
    s0, w0, g0, own0, reg0 = layout_102
    s, w, g, own, reg = layout_102g
    assert (s.tracts, s.stage1, s.unused, s.regions, s.buffer_tiles) == (
        s0.tracts,
        s0.stage1,
        s0.unused,
        s0.regions,
        s0.buffer_tiles,
    )
    assert s.extension_tracts == s0.extension_tracts and s.gap_tiles == 64
    for t in s.tracts:
        assert w[t].to_header_string() == w0[t].to_header_string()
    assert (g.x_min, g.y_min, g.shape) == (g0.x_min, g0.y_min, g0.shape)
    assert (own.owner == own0.owner).all()
    T, V, TR = REGION_CODES["test"], REGION_CODES["val"], REGION_CODES["train"]
    assert ((reg == T) == (reg0 == T)).all()  # the same test tiles
    assert (reg[reg0 == V] == V).all()  # every dc2_102 val tile stays val
    # the new val tiles: extension tiles of 4435-4439 in the val strip's x range, off the stage-1 sky
    x = np.arange(g.width)[None, :] + g.x_min
    expect = (
        np.isin(own.owner, [4435, 4436, 4437, 4438, 4439])
        & (x >= -437)
        & (x < -37)
        & ~s.stage1_footprint(g, w, extra_tiles=1)
    )
    assert ((reg == V) & (reg0 != V) == expect).all() and expect.sum() > 40_000
    # train only shrinks (so the dc2_102 checks on train sky still hold), and only these moves occur
    assert not ((reg == TR) & (reg0 != TR)).any()
    ch = reg0 != reg
    moves = {
        tuple(int(v) for v in p) for p in np.unique(np.c_[reg0[ch], reg[ch]], axis=0)
    }
    assert moves == {(-1, V), (TR, -1), (TR, V)}


def test_layout_102g_gap(layout_102, layout_102g):
    reg0 = layout_102[4]
    s, w, g, own, reg = layout_102g
    held = np.isin(reg, (REGION_CODES["val"], REGION_CODES["test"]))
    d = ndimage.distance_transform_cdt(~held, metric="chessboard")
    train = reg == REGION_CODES["train"]
    assert d[train].min() == 65
    # the gap removes exactly the dc2_102 train tiles within 64 tiles of val or test
    lost = (reg0 == REGION_CODES["train"]) & ~train
    assert (d[lost] <= 64).all()
    assert (train == ((reg0 == REGION_CODES["train"]) & (d > 64))).all()
    # base (dc2_57) train sky lost to the gap lies east of val and test, within 64 columns
    base_lost = lost & ~np.isin(own.owner, s.extension_tracts)
    xs = np.nonzero(base_lost)[1] + g.x_min
    assert base_lost.any() and xs.min() == -37 and xs.max() == -37 + 63


def test_layout_102g_errors(tmp_path, layout_102g):
    def load(top=None, **ext):
        d = yaml.safe_load(SPLITS_102G.read_text())
        d["extension"].update(ext)
        d.update(top or {})
        p = tmp_path / "s.yaml"
        p.write_text(yaml.safe_dump(d))
        return load_splits(p)

    bad = [
        {"val": {"tracts": [3642], "x": [-437, -37]}},  # not an extension tract
        {"val": {"tracts": [4435]}},  # no x range
        {"val": {"tracts": [], "x": [-437, -37]}},
        {"val": {"tracts": [4435, 4435], "x": [-437, -37]}},
        {"val": {"tracts": [4435], "x": [-37, -437]}},  # empty range
        {"other": 1},
    ]
    for b in bad:
        with pytest.raises(ValueError):
            load(**b)
    for top in ({"gap_tiles": -1}, {"gap_tiles": True}, {"gap_tiles": 1.5}):
        with pytest.raises(ValueError):
            load(top=top)
    # a val range that selects no tiles is an error when the regions are built
    s, w, g, own, _ = layout_102g
    s2 = load(val={"tracts": [4435], "x": [5000, 5001]})
    with pytest.raises(ValueError, match="selects no tiles"):
        s2.region_map(own.owner, g, w)
    # gap_tiles 0 or absent leaves the regions as without it
    assert (
        load(top={"gap_tiles": 0}).region_map(own.owner, g, w)
        == load(top={"gap_tiles": None}).region_map(own.owner, g, w)
    ).all()
