"""NPE summaries for every tract, from an NPE that did not see it (two-stage plan, step 4).

Each tract that owns mosaic tiles (``owner_tracts``) gets its summaries from the NPE named by the
splits file (``summary_source``): with cross-fitted NPEs, the one whose fold excludes the tract;
with a single stage-1 NPE, that NPE, whose own tracts own no tiles. For every tract, all 27 x 27 cached crops are run through that
NPE and the 4 x 4 crop interiors are stitched into one 108 x 108 tile map
(``stitch_npe.stitch_interiors``: rows south to north). Writes ``tract_<t>.npz`` with

* ``mean``, ``log_sd``: (108, 108, 12) posterior mean and log SD (shear_1, shear_2,
  convergence x 4 bins), in the tract frame;
* ``truth``: (108, 108, 12) the cached true values;
* ``source``, ``checkpoint``, ``checkpoint_sha256``: which NPE produced them.

The NPE architecture is the one in ``config_train_npe_crossfit.yaml`` (NPE k's config,
``npe_fold/<k>.yaml``, which must name the tracts the splits file gives NPE k); the checkpoints
are set in ``config_two_stage.yaml`` (``summaries.checkpoints``). A tract whose file already
holds summaries from the same checkpoint (by SHA-256) is skipped, so an interrupted run resumes.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.cache_npe_summaries \
        summaries.checkpoints.E=<NPE E checkpoint>
"""

import hashlib
import logging
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from images_to_maps.dc2.dc2 import padded_crop_position
from images_to_maps.dc2.mosaic import NATIVE_TILES, load_splits
from images_to_maps.dc2.stitch_npe import (
    FIELDS,
    predict_crop_interiors,
    stitch_interiors,
)

LOGGER = logging.getLogger("cache_npe_summaries")
CHANNELS = [f"{field}_bin{b + 1}" for field in FIELDS for b in range(4)]
CONFIG_DIR = str(Path(__file__).resolve().parents[1])


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fold_config(fold: str):
    """The composed cross-fit NPE config of one fold (architecture and data settings).

    Inside a Hydra app (the scripts' ``main``, config dir ``images_to_maps/dc2``) Hydra is already
    initialized on the same config dir, so compose directly; otherwise initialize it here.
    """
    overrides = [f"npe_fold={fold}"]
    if GlobalHydra.instance().is_initialized():
        return compose(config_name="config_train_npe_crossfit", overrides=overrides)
    with initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        return compose(config_name="config_train_npe_crossfit", overrides=overrides)


def load_npe(fold: str, ckpt: Path, device):
    cfg = fold_config(fold)
    encoder = instantiate(cfg.encoder).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)["state_dict"]
    encoder.load_state_dict(state, strict=True)
    return cfg, encoder.eval()


def tract_summaries(encoder, data_module, tract: int, device):
    names = sorted(
        n
        for n in os.listdir(data_module.cached_data_path)
        if n.endswith(".pt") and n.startswith(f"tract_{tract}_")
    )
    if len(names) != 27 * 27:
        raise ValueError(f"tract {tract}: {len(names)} crops, expected 729")
    paths = [str(Path(data_module.cached_data_path) / n) for n in names]
    dataset = data_module._get_dataset(paths, data_module.nontrain_transforms)
    out = predict_crop_interiors(encoder, data_module._get_dataloader(dataset), device)
    positions = out["positions"]
    if sorted((r, c) for _, r, c in positions) != [
        (r, c) for r in range(27) for c in range(27)
    ]:
        raise ValueError(f"tract {tract}: crops do not fill the 27 x 27 grid")
    if any(padded_crop_position(n)[0] != tract for n in names):
        raise ValueError(f"tract {tract}: foreign crop files")

    def stitched(key):
        return stitch_interiors(out[key], positions).double().numpy()

    mean = np.concatenate([stitched(f"{f}_pred") for f in FIELDS], -1)
    sd = np.concatenate([stitched(f"{f}_std") for f in FIELDS], -1)
    truth = np.concatenate([stitched(f"{f}_true") for f in FIELDS], -1)
    if mean.shape[:2] != (NATIVE_TILES, NATIVE_TILES):
        raise ValueError(f"tract {tract}: stitched shape {mean.shape}")
    if not (np.isfinite(mean).all() and np.isfinite(sd).all() and (sd > 0).all()):
        raise ValueError(f"tract {tract}: non-finite or non-positive NPE outputs")
    return mean, sd, truth


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits = load_splits(Path(cfg.paths.splits))
    out_dir = Path(cfg.summaries.native_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tracts = [int(t) for t in (cfg.summaries.get("tracts") or splits.owner_tracts)]
    if not set(tracts) <= set(splits.owner_tracts):
        raise ValueError("summaries.tracts must be tracts that own mosaic tiles")
    for fold in sorted({splits.summary_source[t] for t in tracts}):
        ckpt = Path(cfg.summaries.checkpoints[fold])
        npe_cfg, encoder = load_npe(fold, ckpt, device)
        seen = splits.npe_folds[fold]["fit"] + splits.npe_folds[fold]["val"]
        if sorted(npe_cfg.surveys.dc2.tracts) != sorted(seen):
            raise ValueError(
                f"NPE {fold}: its config reads tracts {sorted(npe_cfg.surveys.dc2.tracts)}, "
                f"the splits file says {sorted(seen)}"
            )
        sha = file_sha256(ckpt)
        LOGGER.info("NPE %s: %s (sha256 %s)", fold, ckpt, sha[:12])
        data_module = instantiate(npe_cfg.train.data_source)
        for t in [t for t in tracts if splits.summary_source[t] == fold]:
            f = splits.fold_of(t)
            if f == fold:
                raise ValueError(f"tract {t} is in NPE {fold}'s own fold")
            path = out_dir / f"tract_{t}.npz"
            if path.exists() and str(np.load(path)["checkpoint_sha256"]) == sha:
                LOGGER.info(
                    "tract %d: summaries from this checkpoint exist; skipped", t
                )
                continue
            mean, sd, truth = tract_summaries(encoder, data_module, t, device)
            np.savez(
                path,
                mean=mean.astype(np.float32),
                log_sd=np.log(sd).astype(np.float32),
                truth=truth.astype(np.float32),
                channels=np.array(CHANNELS),
                source=fold,
                checkpoint=str(ckpt),
                checkpoint_sha256=sha,
                tract=t,
            )
            LOGGER.info("tract %d (fold %s): summaries from NPE %s", t, f, fold)


if __name__ == "__main__":
    main()
