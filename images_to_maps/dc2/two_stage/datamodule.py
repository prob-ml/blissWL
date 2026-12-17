"""Windows of NPE summaries and true convergence for training the stage-2 field flow.

The data are a list of maps (``FieldMap``): per-tile NPE summaries (24 channels), true
convergence (4 bins) and a region code per tile (train 0, val 1, test 2, none -1). The DC2
mosaic is one map (``load_mosaic_maps``); the pilot's per-tract summary files are one map per
tract with one region code each (``load_tract_maps``), which reproduces the pilot's training.

Which tiles a window may see depends on the phase:

* training: only train-region tiles are valid (summaries shown, truth scored); every other tile
  holds zeros and is marked invalid, as tiles outside a map are;
* validation: the ``val_visible`` regions' tiles are valid (their summaries are data; default
  val only, since 2026-12-17; before, val and test); only val tiles are scored; train tiles are
  invalid, so nothing learned from training truth can be read back through the conditioning;
* test-time sampling (``sample_mosaic``): the sampled regions' tiles only (default test).

Truth is zeroed on every tile that is not scored, so it cannot enter the flow state either.

Training windows are centred on uniformly drawn train tiles (the pilot drew a tract, then a
centre uniformly within it; with equal-size tracts the two are the same), get a random D4
transform and, with probability ``prior_dropout``, have their summaries withheld (summaries and
summaries-present channel zeroed). An epoch is ``steps_per_epoch`` batches (set by the trainer's
``limit_train_batches``). Validation is a fixed set of half-overlapping windows with fixed flow
times and base noise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from images_to_maps.dc2.mosaic import REGION_CODES
from images_to_maps.dc2.two_stage.field_flow import (
    N_BINS,
    N_COND,
    N_SUMMARY,
    Standardizer,
    d4_apply,
    d4_apply_cond,
)

LOGGER = logging.getLogger("field_flow_data")
TRAIN, VAL, TEST = REGION_CODES["train"], REGION_CODES["val"], REGION_CODES["test"]


@dataclass
class FieldMap:
    """One map: summaries (H, W, 24), convergence (H, W, 4) and region codes (H, W)."""

    name: str
    summaries: np.ndarray
    kappa: np.ndarray
    region: np.ndarray

    def __post_init__(self):
        h, w = self.region.shape
        if self.summaries.shape != (h, w, N_SUMMARY) or self.kappa.shape != (
            h,
            w,
            N_BINS,
        ):
            raise ValueError(f"{self.name}: inconsistent map shapes")
        # a tile without summaries or truth belongs to no region
        bad = ~(np.isfinite(self.summaries).all(-1) & np.isfinite(self.kappa).all(-1))
        self.region = np.where(bad, -1, self.region).astype(np.int8)


def load_tract_maps(summaries_dir: str, regions: dict) -> list[FieldMap]:
    """Per-tract summary files (``mean``, ``log_sd``, ``truth``), one region code per tract.

    ``regions`` maps a region name (train/val/test) to a list of tracts.
    """
    maps = []
    for name, tracts in regions.items():
        for t in tracts:
            d = np.load(Path(summaries_dir) / f"tract_{t}.npz")
            s = np.concatenate([d["mean"], d["log_sd"]], -1)
            region = np.full(s.shape[:2], REGION_CODES[name], np.int8)
            maps.append(
                FieldMap(
                    f"tract_{t}",
                    s.astype(np.float32),
                    d["truth"][..., 8:12].astype(np.float32),
                    region,
                )
            )
    return maps


def load_mosaic_maps(
    summaries: str, truth: str, geometry: str, bad_tiles: str | None = None
) -> list[FieldMap]:
    """The DC2 mosaic as one map (``mosaic_summaries.npz``, ``mosaic_truth.npz``, geometry).

    Tiles flagged in ``bad_tiles`` (``build_bad_tiles``: unusable NPE summaries) belong to no
    region: their summaries are not shown, they are not scored and they do not enter the
    standardizer.
    """
    s = np.load(summaries)
    summ = np.concatenate([s["mean"], s["log_sd"]], -1).astype(np.float32)
    kappa = np.load(truth)["truth"][..., 8:12].astype(np.float32)
    region = np.load(geometry)["region"].copy()
    if bad_tiles is not None:
        bad = np.load(bad_tiles)["bad"]
        if bad.shape != region.shape:
            raise ValueError(f"bad-tile map {bad.shape} != mosaic {region.shape}")
        LOGGER.info(
            "excluding %d bad tiles: %s",
            int((bad & (region >= 0)).sum()),
            {k: int((bad & (region == v)).sum()) for k, v in REGION_CODES.items()},
        )
        region[bad] = -1
    return [FieldMap("mosaic", summ, kappa, region)]


def phase_arrays(
    m: FieldMap,
    std: Standardizer,
    visible: tuple[int, ...],
    scored: tuple[int, ...],
    pad: int,
):
    """(cond (N_COND, H+2p, W+2p), z1 (N_BINS, ...), score (...)) for one phase, zero-padded."""
    h, w = m.region.shape
    vis = np.isin(m.region, visible)
    sco = np.isin(m.region, scored)
    cond = np.zeros((N_COND, h + 2 * pad, w + 2 * pad), np.float32)
    inner = (slice(pad, pad + h), slice(pad, pad + w))
    x = np.where(vis[..., None], std.inputs(np.nan_to_num(m.summaries)), 0.0)
    cond[(slice(0, N_SUMMARY), *inner)] = x.transpose(2, 0, 1)
    cond[(N_SUMMARY, *inner)] = vis  # valid
    cond[(N_SUMMARY + 1, *inner)] = vis  # summaries present
    z1 = np.zeros((N_BINS, h + 2 * pad, w + 2 * pad), np.float32)
    z1[(slice(None), *inner)] = np.where(
        sco[..., None], np.nan_to_num(m.kappa) / std.kappa_rms, 0.0
    ).transpose(2, 0, 1)
    score = np.zeros((h + 2 * pad, w + 2 * pad), bool)
    score[inner] = sco
    return cond, z1, score


def cut(arrays, r: int, c: int, size: int, pad: int):
    """Window with top-left at unpadded (r, c) (may be negative) from (cond, z1, score)."""
    cond, z1, score = arrays
    sl = (slice(r + pad, r + pad + size), slice(c + pad, c + pad + size))
    return cond[(slice(None), *sl)], z1[(slice(None), *sl)], score[sl]


class TrainWindows(IterableDataset):
    """Endless random training windows (cond, z1, score) as float tensors."""

    def __init__(self, arrays, centres, window, pad, prior_dropout, augment, seed):
        self.arrays, self.centres = (
            arrays,
            centres,
        )  # centres: (N, 3) map index, row, col
        self.window, self.pad = window, pad
        self.prior_dropout, self.augment, self.seed = prior_dropout, augment, seed

    def __iter__(self):
        info = get_worker_info()
        # a fresh stream per iterator (each epoch) and per worker
        seed = (
            torch.initial_seed()
            if info is not None
            else int(torch.randint(0, 2**62, (1,)).item())
        )
        rng = np.random.default_rng([self.seed, seed % 2**63])
        half = self.window // 2
        while True:
            i, r, c = self.centres[rng.integers(len(self.centres))]
            cond, z1, score = cut(
                self.arrays[i], int(r) - half, int(c) - half, self.window, self.pad
            )
            cond, z1 = torch.from_numpy(cond.copy()), torch.from_numpy(z1.copy())
            score = torch.from_numpy(score.copy())
            if self.augment:
                k, tr = int(rng.integers(4)), bool(rng.integers(2))
                cond, z1, score = (
                    d4_apply_cond(cond, k, tr),
                    d4_apply(z1, k, tr),
                    d4_apply(score, k, tr),
                )
            if rng.random() < self.prior_dropout:
                cond = cond.clone()
                cond[:N_SUMMARY] = 0.0
                cond[N_SUMMARY + 1] = 0.0  # summaries-present channel; validity is kept
            yield cond.contiguous(), z1.contiguous(), score.contiguous()


class ValWindows(Dataset):
    """Fixed validation windows, each with ``repeats`` fixed (t, z0) draws."""

    def __init__(self, arrays, window, pad, repeats, seed):
        conds, z1s, scores = [], [], []
        stride = window // 2
        for arr in arrays:
            h, w = arr[2].shape[0] - 2 * pad, arr[2].shape[1] - 2 * pad
            for r in range(-(window // 2), h, stride):
                for c in range(-(window // 2), w, stride):
                    cond, z1, score = cut(arr, r, c, window, pad)
                    if score.any():
                        conds.append(cond), z1s.append(z1), scores.append(score)
        self.cond = torch.from_numpy(np.stack(conds))
        self.z1 = torch.from_numpy(np.stack(z1s))
        self.score = torch.from_numpy(np.stack(scores))
        gen = torch.Generator().manual_seed(seed)
        n = self.cond.shape[0]
        self.t = torch.rand((repeats, n), generator=gen)
        self.z0 = torch.randn((repeats, n, N_BINS, window, window), generator=gen)
        self.repeats = repeats

    def __len__(self):
        return self.repeats * self.cond.shape[0]

    def __getitem__(self, i):
        rep, j = divmod(i, self.cond.shape[0])
        return self.cond[j], self.z1[j], self.score[j], self.t[rep, j], self.z0[rep, j]


class FieldWindowDataModule(LightningDataModule):
    def __init__(
        self,
        maps,
        window: int,
        batch_size: int = 32,
        prior_dropout: float = 0.3,
        augment: bool = True,
        val_repeats: int = 8,
        val_seed: int = 1234,
        seed: int = 0,
        num_workers: int = 4,
        val_visible: tuple[str, ...] = ("val",),
    ):
        super().__init__()
        self.maps = maps if isinstance(maps, list) else list(maps)
        self.window, self.batch_size = window, batch_size
        self.prior_dropout, self.augment = prior_dropout, augment
        self.val_repeats, self.val_seed, self.seed = val_repeats, val_seed, seed
        self.num_workers = num_workers
        names = [str(k) for k in val_visible]
        if "val" not in names or not set(names) <= {"val", "test"}:
            raise ValueError(f"val_visible must be [val] or [val, test], not {names}")
        self.val_visible = tuple(REGION_CODES[k] for k in names)
        self.standardizer: Standardizer | None = None

    def setup(self, stage: str | None = None) -> None:
        if self.standardizer is not None:
            return
        train = [m.region == TRAIN for m in self.maps]
        if not any(t.any() for t in train):
            raise ValueError("no train tiles")
        self.standardizer = Standardizer.fit(
            [m.summaries[t] for m, t in zip(self.maps, train)],
            [m.kappa[t] for m, t in zip(self.maps, train)],
        )
        pad = self.window
        self.train_arrays = [
            phase_arrays(m, self.standardizer, (TRAIN,), (TRAIN,), pad)
            for m in self.maps
        ]
        self.val_arrays = [
            phase_arrays(m, self.standardizer, self.val_visible, (VAL,), pad)
            for m in self.maps
        ]
        self.centres = np.concatenate(
            [
                np.column_stack([np.full(t.sum(), i), *np.nonzero(t)])
                for i, t in enumerate(train)
                if t.any()
            ]
        )
        self.val_dataset = ValWindows(
            self.val_arrays, self.window, pad, self.val_repeats, self.val_seed
        )
        LOGGER.info(
            "maps %d; train tiles %d; val windows %d (%d scored tiles each repeat; regions "
            "shown %s); kappa RMS %s",
            len(self.maps),
            len(self.centres),
            self.val_dataset.cond.shape[0],
            int(self.val_dataset.score.sum()),
            self.val_visible,
            np.round(self.standardizer.kappa_rms, 5),
        )

    def train_dataloader(self):
        ds = TrainWindows(
            self.train_arrays,
            self.centres,
            self.window,
            self.window,
            self.prior_dropout,
            self.augment,
            self.seed,
        )
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            persistent_workers=False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0
        )
