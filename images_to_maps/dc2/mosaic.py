"""A common sky grid ("mosaic") for DC2 tile maps, and the splits defined on it.

DC2 coadds use LSST's rings sky map (DC2 overview paper, arXiv:2010.05926, Sec. VII.1; data release
note, arXiv:2101.04855, Sec. 4.1). Every tract has its own WCS: a gnomonic (TAN) projection about
the tract centre, 0.2" pixels, +y north and +x toward decreasing RA at the centre (from the coadd
headers; the papers do not state it). Our maps tile each tract with 108 x 108 tiles of 256 pixels,
tile (r, c) centred on tract pixel (256 c + 127.5, 256 r + 127.5), row 0 south. Neighbouring
tracts overlap and their tile grids are rotated against each other (meridian convergence), so
maps from different tracts cannot be laid side by side.

The mosaic is one tile grid for all tracts:

* projection: Lambert azimuthal equal-area (ZEA) about the DC2 WFD centre (RA 61.863, Dec -35.790,
  arXiv:2101.04855 Sec. 2.1); tiles have equal area everywhere and shapes are within 0.2% of
  square over the cached tracts;
* pitch: 51.2" (256 x 0.2"), the native tile size;
* orientation: the tracts' convention, +y north and +x toward decreasing RA at the centre;
* array index [row, col] = tile centred on ZEA pixel (x_min + col, y_min + row).

Shear is spin-2, so it is rotated from the local (west, north) frame of the catalog and the NPE
into the grid frame: ``shear_to_grid``. Each mosaic tile is owned by the nearest tract centre among
the tracts whose tile grid covers it (``ownership``); splits are unions of tract cells.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import yaml
from astropy.wcs import WCS

from images_to_maps.dc2.utils import wcs_from_wcs_header_str

PIXEL_ARCSEC = 0.2
NATIVE_TILE_PX = 256
NATIVE_TILES = 108  # tiles per side of a tract's tile grid
TILE_DEG = NATIVE_TILE_PX * PIXEL_ARCSEC / 3600.0
DC2_WFD_CENTER = (61.863, -35.790)  # arXiv:2101.04855, Sec. 2.1
TRACT_PX = 28000  # 7 patches x 4000-pixel stride


# ---------------------------------------------------------------------------------------------
# tracts


def load_tract_wcs(
    tracts, dc2_root: Path | None = None, cache: Path | None = None
) -> dict[int, WCS]:
    """Each tract's WCS, checked against all its patches (``generate_dc2_cache.tract_grid``).

    With ``cache``, header strings are read from / written to that JSON file.
    """
    tracts = [int(t) for t in tracts]
    headers: dict[int, str] = {}
    if cache is not None and Path(cache).exists():
        headers = {int(k): v for k, v in json.loads(Path(cache).read_text()).items()}
    missing = [t for t in tracts if t not in headers]
    if missing:
        from images_to_maps.dc2.generate_dc2_cache import (
            DEFAULT_DC2_NERSC_ROOT,
            load_patch_footprints,
            tract_grid,
        )

        root = Path(dc2_root) if dc2_root is not None else DEFAULT_DC2_NERSC_ROOT
        footprints = load_patch_footprints(root, missing)
        for t in missing:
            grid = tract_grid(footprints, t)
            if (grid.width, grid.height) != (TRACT_PX, TRACT_PX):
                raise ValueError(
                    f"tract {t}: {grid.width} x {grid.height} px, expected {TRACT_PX}"
                )
            headers[t] = grid.wcs_header_str
        if cache is not None:
            Path(cache).write_text(
                json.dumps({str(k): v for k, v in sorted(headers.items())})
            )
    out = {}
    for t in tracts:
        w = wcs_from_wcs_header_str(headers[t])
        check_tract_wcs(w, t)
        out[t] = w
    return out


def check_tract_wcs(w: WCS, tract: int) -> None:
    """The tract WCS facts the mosaic relies on: TAN about the centre, north-up, 0.2" pixels."""
    if list(w.wcs.ctype) != ["RA---TAN", "DEC--TAN"]:
        raise ValueError(f"tract {tract}: projection {w.wcs.ctype}, expected TAN")
    m = w.pixel_scale_matrix * 3600.0
    if not np.allclose(m, [[-PIXEL_ARCSEC, 0.0], [0.0, PIXEL_ARCSEC]], atol=1e-9):
        raise ValueError(
            f"tract {tract}: pixel scale matrix {m} arcsec, expected diag(-0.2, 0.2)"
        )
    if not np.allclose(w.wcs.crpix, [TRACT_PX / 2, TRACT_PX / 2]):
        raise ValueError(
            f"tract {tract}: CRPIX {w.wcs.crpix}, expected the tract centre"
        )


def native_to_pixel(row, col):
    """Tract pixel (x, y), 0-based, of the centre of native tile (row, col) (float allowed)."""
    return NATIVE_TILE_PX * np.asarray(col) + 127.5, NATIVE_TILE_PX * np.asarray(
        row
    ) + 127.5


def world_to_native(w: WCS, ra, dec):
    """Fractional native tile coordinates (row, col); tile centres are at integers.

    The cache assigns a galaxy at 0-based tract pixel p to tile floor((p + 0.5) / 256), so tile
    index = round-half-up of these coordinates.
    """
    x, y = w.world_to_pixel_values(ra, dec)
    return (np.asarray(y) - 127.5) / NATIVE_TILE_PX, (
        np.asarray(x) - 127.5
    ) / NATIVE_TILE_PX


def native_index(frac):
    """Native tile index of a fractional coordinate (the cache's floor((p + 0.5) / 256))."""
    return np.floor(np.asarray(frac) + 0.5).astype(np.int64)


def angular_separation_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = (
        np.deg2rad(np.asarray(v, dtype=float)) for v in (ra1, dec1, ra2, dec2)
    )
    s = (
        np.sin((dec2 - dec1) / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    )
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


# ---------------------------------------------------------------------------------------------
# the grid


@dataclass(frozen=True)
class MosaicGrid:
    """A ZEA tile grid; array [row, col] is the tile centred on ZEA pixel (x_min + col, y_min + row)."""

    x_min: int
    y_min: int
    height: int
    width: int
    ra0: float = DC2_WFD_CENTER[0]
    dec0: float = DC2_WFD_CENTER[1]
    pitch_deg: float = TILE_DEG

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @cached_property
    def wcs(self) -> WCS:
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---ZEA", "DEC--ZEA"]
        w.wcs.crval = [self.ra0, self.dec0]
        # FITS CRPIX is 1-based: array column 0 is ZEA pixel x_min, so the centre (ZEA pixel 0)
        # is at 0-based array column -x_min, i.e. CRPIX1 = 1 - x_min.
        w.wcs.crpix = [1 - self.x_min, 1 - self.y_min]
        w.wcs.cdelt = [-self.pitch_deg, self.pitch_deg]
        w.wcs.set()
        return w

    def window_wcs(self, row0: int = 0, col0: int = 0) -> WCS:
        """The WCS of the sub-array starting at mosaic (row0, col0): for sky-coordinate axes."""
        w = self.wcs.deepcopy()
        w.wcs.crpix = self.wcs.wcs.crpix - np.array([col0, row0])
        w.wcs.set()
        return w

    def world_to_grid(self, ra, dec):
        """Fractional (row, col) in the mosaic array; tile centres at integers."""
        x, y = self.wcs.world_to_pixel_values(ra, dec)
        return np.asarray(y), np.asarray(x)

    def grid_to_world(self, row, col):
        ra, dec = self.wcs.pixel_to_world_values(
            np.asarray(col, float), np.asarray(row, float)
        )
        return np.asarray(ra), np.asarray(dec)

    def tile_centers(self):
        """(ra, dec) of every tile centre, each (height, width)."""
        rows, cols = np.mgrid[0 : self.height, 0 : self.width]
        return self.grid_to_world(rows, cols)

    def psi(self, ra, dec, step_deg: float = 1e-4):
        """Angle (radians) of local north from the grid's +y axis, counter-clockwise in (col, row).

        Local north at (ra, dec) is the grid direction (-sin psi, cos psi). psi = 0 on the central
        meridian; it is positive east of it (north tilts toward -col).
        """
        r0, c0 = self.world_to_grid(ra, dec)
        r1, c1 = self.world_to_grid(ra, np.asarray(dec) + step_deg)
        return np.arctan2(-(c1 - c0), r1 - r0)

    @classmethod
    def covering(
        cls, tract_wcs: dict[int, WCS], margin: int = 2, **kwargs
    ) -> "MosaicGrid":
        """The smallest grid containing every tract's tile grid (corners), plus ``margin`` tiles."""
        probe = cls(x_min=0, y_min=0, height=1, width=1, **kwargs)
        edge = np.linspace(-0.5, NATIVE_TILES - 0.5, 64)
        rows = np.concatenate(
            [edge, edge, np.full(64, -0.5), np.full(64, NATIVE_TILES - 0.5)]
        )
        cols = np.concatenate(
            [np.full(64, -0.5), np.full(64, NATIVE_TILES - 0.5), edge, edge]
        )
        xs, ys = [], []
        for w in tract_wcs.values():
            ra, dec = w.pixel_to_world_values(*native_to_pixel(rows, cols))
            r, c = probe.world_to_grid(ra, dec)
            xs.append(c)
            ys.append(r)
        xs, ys = np.concatenate(xs), np.concatenate(ys)
        x_min = int(math.floor(xs.min())) - margin
        y_min = int(math.floor(ys.min())) - margin
        x_max = int(math.ceil(xs.max())) + margin
        y_max = int(math.ceil(ys.max())) + margin
        return cls(
            x_min=x_min,
            y_min=y_min,
            height=y_max - y_min + 1,
            width=x_max - x_min + 1,
            **kwargs,
        )

    @classmethod
    def from_json(cls, text: str) -> "MosaicGrid":
        """From ``json.dumps(grid.to_dict())`` (or the dict's Python repr, as first written)."""
        import ast

        text = str(text)
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = ast.literal_eval(text)
        return cls(**d)

    def to_dict(self) -> dict:
        return {
            "x_min": self.x_min,
            "y_min": self.y_min,
            "height": self.height,
            "width": self.width,
            "ra0": self.ra0,
            "dec0": self.dec0,
            "pitch_deg": self.pitch_deg,
        }


def shear_to_grid(g1, g2, psi):
    """Rotate shear from the local (west, north) frame to the grid frame.

    The local frame's axes are the grid axes rotated counter-clockwise by psi (west -> (cos psi,
    sin psi), north -> (-sin psi, cos psi); the projection is locally conformal and
    orientation-preserving). Spin-2 components in a frame rotated by psi are
    gamma_local = gamma_grid e^{-2 i psi}, so gamma_grid = gamma_local e^{+2 i psi}.
    """
    c, s = np.cos(2 * psi), np.sin(2 * psi)
    return g1 * c - g2 * s, g1 * s + g2 * c


# ---------------------------------------------------------------------------------------------
# ownership and resampling


@dataclass
class Ownership:
    """For each mosaic tile: owning tract (-1 if none) and its fractional native (row, col)."""

    owner: np.ndarray  # (H, W) int32
    native_row: np.ndarray  # (H, W) float64, NaN where unowned
    native_col: np.ndarray


def ownership(grid: MosaicGrid, tract_wcs: dict[int, WCS]) -> Ownership:
    """Owner of each tile: the nearest tract centre among tracts whose tile grid covers the tile centre."""
    ra, dec = grid.tile_centers()
    owner = np.full(grid.shape, -1, np.int32)
    best = np.full(grid.shape, np.inf)
    nat_r = np.full(grid.shape, np.nan)
    nat_c = np.full(grid.shape, np.nan)
    for t, w in sorted(tract_wcs.items()):
        r, c = world_to_native(w, ra, dec)
        ir, ic = native_index(r), native_index(c)
        inside = (ir >= 0) & (ir < NATIVE_TILES) & (ic >= 0) & (ic < NATIVE_TILES)
        d = angular_separation_deg(ra, dec, *w.wcs.crval)
        take = inside & (d < best)
        owner[take], best[take] = t, d[take]
        nat_r[take], nat_c[take] = r[take], c[take]
    return Ownership(owner, nat_r, nat_c)


def resample_nearest(
    own: Ownership, native: dict[int, np.ndarray], fill=np.nan
) -> np.ndarray:
    """Mosaic map from per-tract native maps (108, 108, ...): the owner's nearest native tile."""
    sample = next(iter(native.values()))
    out = np.full(
        own.owner.shape + sample.shape[2:], fill, dtype=np.result_type(sample, float)
    )
    for t, arr in native.items():
        m = own.owner == t
        if not m.any():
            continue
        ir = np.clip(native_index(own.native_row[m]), 0, NATIVE_TILES - 1)
        ic = np.clip(native_index(own.native_col[m]), 0, NATIVE_TILES - 1)
        out[m] = arr[ir, ic]
    return out


def resample_area(
    grid: MosaicGrid,
    own: Ownership,
    tract_wcs: dict[int, WCS],
    native: dict[int, np.ndarray],
    sub: int = 8,
) -> np.ndarray:
    """Mosaic map from per-tract native maps: area-weighted mean of the owner's native tiles.

    Each mosaic tile is split into sub x sub points; each point takes the owner's native tile it
    falls in; the tile value is the mean over points (NaN native values and points outside the
    owner's grid are skipped).
    """
    sample = next(iter(native.values()))
    out = np.full(own.owner.shape + sample.shape[2:], np.nan)
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    dr, dc = np.meshgrid(offs, offs, indexing="ij")
    for t, arr in native.items():
        rr, cc = np.nonzero(own.owner == t)
        if rr.size == 0:
            continue
        pr = rr[:, None] + dr.ravel()[None]
        pc = cc[:, None] + dc.ravel()[None]
        ra, dec = grid.grid_to_world(pr, pc)
        r, c = world_to_native(tract_wcs[t], ra, dec)
        ir, ic = native_index(r), native_index(c)
        ok = (ir >= 0) & (ir < NATIVE_TILES) & (ic >= 0) & (ic < NATIVE_TILES)
        vals = arr[
            np.clip(ir, 0, NATIVE_TILES - 1), np.clip(ic, 0, NATIVE_TILES - 1)
        ].astype(float)
        okb = ok.reshape(ok.shape + (1,) * (vals.ndim - 2))
        good = okb & np.isfinite(vals)
        n = good.sum(1)
        mean = np.where(good, vals, 0.0).sum(1) / np.maximum(n, 1)
        out[rr, cc] = np.where(n > 0, mean, np.nan)
    return out


# ---------------------------------------------------------------------------------------------
# splits


REGION_CODES = {"train": 0, "val": 1, "test": 2}


@dataclass
class Splits:
    tracts: list[int]
    regions: dict[str, list[int]]
    npe_folds: dict[str, dict[str, list[int]]]
    summary_source: dict[int, str]

    def region_of(self, tract: int) -> str:
        return next(name for name, ts in self.regions.items() if tract in ts)

    def fold_of(self, tract: int) -> str | None:
        for k, f in self.npe_folds.items():
            if tract in f["train"] or tract in f["val"]:
                return k
        return None

    def region_map(self, owner: np.ndarray) -> np.ndarray:
        """Mosaic region codes (REGION_CODES; -1 unowned) from an ownership map."""
        out = np.full(owner.shape, -1, np.int8)
        for name, ts in self.regions.items():
            out[np.isin(owner, ts)] = REGION_CODES[name]
        return out


def load_splits(path: Path) -> Splits:
    """Read a splits YAML and check its rules (see ``two_stage/splits/dc2_34.yaml``)."""
    d = yaml.safe_load(Path(path).read_text())
    tracts = [int(t) for t in d["tracts"]]
    if len(set(tracts)) != len(tracts):
        raise ValueError("duplicate tracts")
    regions = {k: [int(t) for t in v] for k, v in d["regions"].items()}
    if set(regions) != set(REGION_CODES):
        raise ValueError(f"regions must be {sorted(REGION_CODES)}")
    flat = [t for v in regions.values() for t in v]
    if sorted(flat) != sorted(tracts):
        raise ValueError("regions must partition the tracts")
    # a fold is train + val (summarised by the other NPE); NPE k trains on `fit` (default: all
    # of train), so fold tracts outside fit are never read by NPE k
    folds = {
        k: {
            "train": [int(t) for t in f["train"]],
            "val": [int(t) for t in f["val"]],
            "fit": [int(t) for t in f.get("fit", f["train"])],
        }
        for k, f in d["npe_folds"].items()
    }
    for k, f in folds.items():
        if not f["fit"] or not set(f["fit"]) <= set(f["train"]):
            raise ValueError(f"NPE fold {k}: fit must be a non-empty subset of train")
        if len(set(f["fit"])) != len(f["fit"]):
            raise ValueError(f"NPE fold {k}: duplicate fit tracts")
    members = [t for f in folds.values() for t in f["train"] + f["val"]]
    if len(set(members)) != len(members):
        raise ValueError("NPE folds overlap")
    if set(members) & set(regions["test"]):
        raise ValueError("an NPE fold contains a test tract")
    if not set(members) <= set(tracts):
        raise ValueError("NPE folds contain unknown tracts")
    default = d["default_summary_source"]
    if default not in folds:
        raise ValueError(f"default_summary_source {default} is not a fold")
    source = {}
    for t in tracts:
        fold = next((k for k, f in folds.items() if t in f["train"] + f["val"]), None)
        if fold is None:
            source[t] = default
        else:
            others = [k for k in folds if k != fold]
            if len(others) != 1:
                raise ValueError("the summary-source rule is defined for two folds")
            source[t] = others[0]
        f = folds[source[t]]
        if t in f["train"] or t in f["val"]:
            raise ValueError(f"tract {t} would get summaries from an NPE that saw it")
    return Splits(tracts, regions, folds, source)
