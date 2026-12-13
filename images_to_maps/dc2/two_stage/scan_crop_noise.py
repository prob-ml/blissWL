"""Pixel noise of every cached crop image (two-stage plan, step 4; read by ``build_bad_tiles``).

Near the edge of the simulated imaging some coadds are shallow or blank (e.g. the east edges of
tracts 4034 and 3453): the noise is several times the typical value, or a band is flat. The NPE
was not trained on such images (they were dropped from its training set with the same measure,
``splits/npe_exclude_E.txt``), so its summaries there are not to be used.

For each crop of each tract that owns mosaic tiles, per band: the robust pixel noise
1.4826 x MAD of the whole 2048 x 2048 image (``noise_image``) and of the 1024 x 1024 interior
(``noise_interior``); the number of non-finite pixels (``nonfinite``; set to 0 before the noise
is measured). Writes ``crop_noise.dir``/``tract_<t>.npz`` with arrays indexed [crop row, crop
col(, band)]; tracts whose file exists are skipped, so an interrupted run resumes.

This reads every crop (about 109 MB each): run it when nothing else depends on the page cache.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.scan_crop_noise
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import load_splits

LOGGER = logging.getLogger("scan_crop_noise")
CROPS = 27  # crops per side of a tract
INTERIOR = slice(512, 1536)  # the crop interior within its 2048-pixel image


def robust_noise(images: torch.Tensor) -> np.ndarray:
    """Per band 1.4826 x median absolute deviation from the median; images (bands, h, w)."""
    flat = images.flatten(1)
    median = flat.median(1, keepdim=True).values
    return ((flat - median).abs().median(1).values * 1.4826).numpy()


def crop_noise(path: str):
    torch.set_num_threads(1)
    images = torch.load(path, weights_only=False)[0]["images"]
    nonfinite = int((~torch.isfinite(images)).sum())
    images = torch.nan_to_num(images, nan=0.0, posinf=0.0, neginf=0.0)
    return (
        robust_noise(images),
        robust_noise(images[:, INTERIOR, INTERIOR]),
        nonfinite,
    )


def crop_path(cache: Path, tract: int, row: int, col: int) -> str:
    return str(Path(cache) / f"tract_{tract}_crop_{row:02d}_{col:02d}_size_1.pt")


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits = load_splits(Path(cfg.paths.splits))
    out_dir = Path(cfg.crop_noise.dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracts = [int(t) for t in (cfg.crop_noise.get("tracts") or splits.owner_tracts)]
    with ProcessPoolExecutor(int(cfg.crop_noise.workers)) as pool:
        for t in tracts:
            out = out_dir / f"tract_{t}.npz"
            if out.exists():
                LOGGER.info("tract %d: exists; skipped", t)
                continue
            paths = [
                crop_path(cfg.paths.dc2_cache, t, r, c)
                for r in range(CROPS)
                for c in range(CROPS)
            ]
            res = list(pool.map(crop_noise, paths, chunksize=4))
            image = np.array([r[0] for r in res]).reshape(CROPS, CROPS, -1)
            interior = np.array([r[1] for r in res]).reshape(CROPS, CROPS, -1)
            nonfinite = np.array([r[2] for r in res]).reshape(CROPS, CROPS)
            np.savez(
                out,
                noise_image=image,
                noise_interior=interior,
                nonfinite=nonfinite,
                tract=t,
            )
            LOGGER.info(
                "tract %d: median noise per band %s; crops with non-finite pixels %d",
                t,
                np.array2string(np.median(image, (0, 1)), precision=4),
                (nonfinite > 0).sum(),
            )


if __name__ == "__main__":
    main()
