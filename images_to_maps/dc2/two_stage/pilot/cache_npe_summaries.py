"""Stage 1 of the two-stage pilot: per-tile NPE summaries on every tile of every tract.

Runs the paper's mean-field NPE (``config_train_npe`` with the four-tract checkpoint) over
every cached crop of each tract, keeps each crop's 4x4 interior, and stitches the interiors
into one tract-wide tile map (``stitch_npe.stitch_interiors``: rows south to north, columns
as in the tract grid). For each tract it writes one ``.npz`` with

* ``mean``, ``log_sd``: (H, W, 12) posterior mean and log posterior SD, channels
  ``shear_1`` bins 1-4, ``shear_2`` bins 1-4, ``convergence`` bins 1-4 (``CHANNELS``);
* ``truth``: (H, W, 12) the true values, same channels;
* ``ra``, ``dec``: (H, W) tile-centre coordinates (bin-1 values);
* ``split``: (H, W) int8 split code of the crop each tile's interior belongs to
  (``SPLIT_CODES``: train 0, val 1, test 2, buffer 3), from the config's split regions;
* ``crop_loss``: (27, 27) NPE loss on each crop's interior.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.pilot.cache_npe_summaries --output-dir \
        images_to_maps/results/dc2/two_stage/npe_summaries
"""

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from images_to_maps.dc2.dc2 import assign_crop_splits, padded_crop_position
from images_to_maps.dc2.stitch_flowmatching_samples import load_config
from images_to_maps.dc2.stitch_npe import (
    FIELDS,
    predict_crop_interiors,
    stitch_interiors,
)

LOGGER = logging.getLogger("cache_npe_summaries")

DEFAULT_CKPT = (
    Path(__file__).resolve().parents[2]
    / "results/checkpoints/trained_encoder_4tracts.ckpt"
)
CHANNELS = [f"{field}_bin{b + 1}" for field in FIELDS for b in range(4)]
# "heldout": a tract outside the config's tracts, so no part of it was seen in NPE training.
SPLIT_CODES = {"train": 0, "val": 1, "test": 2, "buffer": 3, "heldout": 4}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_paper_npe(ckpt: Path, device: torch.device):
    """The paper's NPE (config_train_npe, 1024/False/True) with the given weights, frozen."""
    cfg = load_config("config_train_npe", [f"train.pretrained_weights={ckpt}"])
    enc = cfg.encoder
    if (enc.ch_max, enc.initial_downsample, enc.more_up_layers) != (1024, False, True):
        raise ValueError("config_train_npe no longer has the paper architecture")
    if list(cfg.surveys.dc2.tracts) != [3828, 3829, 4026, 4027]:
        raise ValueError("config_train_npe no longer lists the paper's four tracts")
    encoder = instantiate(cfg.encoder).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]
    encoder.load_state_dict(state, strict=True)
    return cfg, encoder.eval()


def tract_tile_splits(
    file_names: list[str], cfg, tract: int, crop_grid: int, interior: int
):
    """(crop_grid*interior)^2 int8 split codes for one tract, from the config's split regions."""
    regions = OmegaConf.to_container(cfg.surveys.dc2.split_regions, resolve=True)
    assignment = assign_crop_splits(
        file_names, regions, int(cfg.surveys.dc2.train_buffer_crops)
    )
    codes = np.full((crop_grid, crop_grid), -1, dtype=np.int8)
    for name, split in assignment.items():
        t, row, col = padded_crop_position(name)
        if t == tract:
            codes[row, col] = SPLIT_CODES[split]
    if (codes < 0).any():
        raise ValueError(f"tract {tract}: {int((codes < 0).sum())} crops have no split")
    return np.kron(codes, np.ones((interior, interior), dtype=np.int8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tracts", type=int, nargs="*", default=None)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    device = torch.device(args.device)
    cfg, encoder = load_paper_npe(args.ckpt, device)
    ckpt_hash = file_sha256(args.ckpt)
    LOGGER.info("NPE checkpoint %s (sha256 %s)", args.ckpt, ckpt_hash[:12])

    data_module = instantiate(cfg.train.data_source)
    config_tracts = {int(t) for t in cfg.surveys.dc2.tracts}
    # split regions are assigned over the config's tracts only, as in training
    config_file_names = data_module._list_file_names()
    tracts = args.tracts or sorted(config_tracts)
    # list the requested tracts too; those outside the config are held out from NPE training
    data_module.tracts = config_tracts | set(tracts)
    file_names = data_module._list_file_names()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for tract in tracts:
        names = [n for n in file_names if padded_crop_position(n)[0] == tract]
        paths = [str(Path(data_module.cached_data_path) / n) for n in names]
        LOGGER.info("tract %d: %d crops", tract, len(paths))
        dataset = data_module._get_dataset(paths, data_module.nontrain_transforms)
        loader = data_module._get_dataloader(dataset)
        out = predict_crop_interiors(encoder, loader, device)
        positions = out["positions"]

        def stitched(key):
            return stitch_interiors(out[key], positions).double().numpy()

        mean = np.concatenate([stitched(f"{f}_pred") for f in FIELDS], axis=-1)
        sd = np.concatenate([stitched(f"{f}_std") for f in FIELDS], axis=-1)
        truth = np.concatenate([stitched(f"{f}_true") for f in FIELDS], axis=-1)
        if not (np.isfinite(mean).all() and np.isfinite(sd).all() and (sd > 0).all()):
            raise ValueError(f"tract {tract}: non-finite or non-positive NPE outputs")
        if not np.isfinite(truth).all():
            LOGGER.warning(
                "tract %d: %d non-finite truth values",
                tract,
                int((~np.isfinite(truth)).sum()),
            )

        crop_grid = int(np.sqrt(len(positions)))
        interior = mean.shape[0] // crop_grid
        rows = [p[1] for p in positions]
        cols = [p[2] for p in positions]
        if min(rows) != 0 or min(cols) != 0 or crop_grid * crop_grid != len(positions):
            raise ValueError(
                f"tract {tract}: crops do not fill a square grid from (0, 0)"
            )
        if tract in config_tracts:
            # splits are assigned over all config tracts' files (val/test lie in 3828)
            split = tract_tile_splits(
                config_file_names, cfg, tract, crop_grid, interior
            )
        else:
            split = np.full(mean.shape[:2], SPLIT_CODES["heldout"], dtype=np.int8)
        crop_loss = np.zeros((crop_grid, crop_grid))
        for loss, (_, r, c) in zip(out["loss"].numpy(), positions):
            crop_loss[r, c] = loss

        path = args.output_dir / f"tract_{tract}.npz"
        np.savez(
            path,
            mean=mean.astype(np.float32),
            log_sd=np.log(sd).astype(np.float32),
            truth=truth.astype(np.float32),
            ra=stitched("ra")[..., 0],
            dec=stitched("dec")[..., 0],
            split=split,
            crop_loss=crop_loss,
            channels=np.array(CHANNELS),
            checkpoint=str(args.ckpt),
            checkpoint_sha256=ckpt_hash,
            tract=tract,
        )
        LOGGER.info(
            "tract %d: wrote %s; tiles per split %s",
            tract,
            path,
            {s: int((split == c).sum()) for s, c in SPLIT_CODES.items()},
        )


if __name__ == "__main__":
    main()
