"""Cross-evaluate the two fold NPEs on both val tracts (two-stage plan, step 4, before caching).

Each checkpoint in ``summaries.checkpoints`` is scored on every fold's val tract:

* ``val_loss`` and shear MSE / zero-baseline MSE (``shear_ratio``: mean over both shear
  components and the 4 bins), from ``Trainer.validate`` on that fold's val split;
* RMSE and Pearson r of the posterior mean per field and bin over the stitched 108 x 108
  interior tiles of the tract (the AJ manuscript's Table 2 metrics).

The fold-balance check (reported, not enforced): on each val tract the two NPEs' shear ratios
differ by at most ``crossval.max_shear_ratio_gap`` and their val losses by at most
``crossval.max_loss_gap`` nats. Writes ``crossval.output`` (JSON).

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.crossval_npe_folds \
        summaries.checkpoints.A=<fold A checkpoint> summaries.checkpoints.B=<fold B checkpoint>
"""

import json
import logging
from pathlib import Path

import hydra
import lightning as L
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import load_splits
from images_to_maps.dc2.two_stage.cache_npe_summaries import (
    CHANNELS,
    file_sha256,
    fold_config,
    load_npe,
    tract_summaries,
)

LOGGER = logging.getLogger("crossval_npe_folds")


def shear_ratio(metrics: dict) -> float:
    ratios = []
    for c in (1, 2):
        for k in range(4):
            mse = metrics[f"val/mode/Shear {c} MSE/bin_{k}"]
            zero = metrics[f"val/mode/Zero baseline shear {c} MSE/bin_{k}"]
            ratios.append(mse / zero)
    return float(np.mean(ratios))


def map_metrics(mean: np.ndarray, truth: np.ndarray) -> dict:
    out = {}
    for j, ch in enumerate(CHANNELS):
        a, p = truth[..., j].ravel(), mean[..., j].ravel()
        out[ch] = {
            "rmse": float(np.sqrt(np.mean((a - p) ** 2))),
            "pearson_r": float(np.corrcoef(a, p)[0, 1]),
        }
    return out


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    splits = load_splits(Path(cfg.paths.splits))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = sorted(splits.npe_folds)
    report = {"checkpoints": {}, "scores": {}}
    for ck in folds:
        path = Path(cfg.summaries.checkpoints[ck])
        report["checkpoints"][ck] = {"path": str(path), "sha256": file_sha256(path)}
        _, encoder = load_npe(ck, path, device)
        for vf in folds:
            val_tracts = splits.npe_folds[vf]["val"]
            dm = instantiate(fold_config(vf).train.data_source)
            trainer = L.Trainer(
                accelerator="gpu" if device.type == "cuda" else "cpu",
                devices=1,
                logger=False,
                enable_progress_bar=False,
                enable_checkpointing=False,
            )
            m = trainer.validate(encoder, datamodule=dm, verbose=False)[0]
            score = {
                "val_tracts": val_tracts,
                "val_loss": float(m["val/_loss"]),
                "shear_ratio": shear_ratio(m),
                "maps": {},
            }
            for t in val_tracts:
                mean, _, truth = tract_summaries(
                    encoder.to(device).eval(), dm, t, device
                )
                score["maps"][str(t)] = map_metrics(mean, truth)
            report["scores"][f"{ck}_on_{vf}"] = score
            LOGGER.info(
                "NPE %s on fold-%s val %s: val_loss %.3f, shear ratio %.3f",
                ck,
                vf,
                val_tracts,
                score["val_loss"],
                score["shear_ratio"],
            )
    balance = {}
    for vf in folds:
        s = [report["scores"][f"{ck}_on_{vf}"] for ck in folds]
        ratio_gap = max(x["shear_ratio"] for x in s) - min(x["shear_ratio"] for x in s)
        loss_gap = max(x["val_loss"] for x in s) - min(x["val_loss"] for x in s)
        balance[vf] = {
            "shear_ratio_gap": ratio_gap,
            "val_loss_gap": loss_gap,
            "pass": bool(
                ratio_gap <= cfg.crossval.max_shear_ratio_gap
                and loss_gap <= cfg.crossval.max_loss_gap
            ),
        }
    report["balance"] = balance
    report["balance_pass"] = all(b["pass"] for b in balance.values())
    out = Path(cfg.crossval.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    LOGGER.info(
        "fold balance %s: %s", "PASS" if report["balance_pass"] else "FAIL", balance
    )
    LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()
