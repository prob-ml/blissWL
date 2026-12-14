"""Checks of the stage-2 training data before a field-flow run (two-stage plan, step 5).

Builds the data module of ``config_train_field_flow`` (same overrides as the run) and reports:
region counts after the bad-tile exclusion against the geometry file; that every train, val and
test tile has finite summaries and truth; the standardizer (fit on train tiles), with each
channel's RMS scale against a robust scale (1.4826 x MAD) of the same channel, which exposes
outlier tiles inflating the scale (as the unexcluded bad tiles did on the 34-tract layout, up to
7.6x). Writes ``<paths.mosaic>/check_field_flow_data.json`` (or ``+check_output=<path>``) and fails if a check fails.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.check_field_flow_data
"""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig

from images_to_maps.dc2.two_stage.datamodule import REGION_CODES, TRAIN

LOGGER = logging.getLogger("check_field_flow_data")
MAX_SCALE_RATIO = 3.0  # RMS scale / robust scale, per channel


@hydra.main(version_base=None, config_path="..", config_name="config_train_field_flow")
def main(cfg: DictConfig) -> None:
    dm = instantiate(cfg.data)
    dm.setup("fit")
    (m,) = dm.maps
    geo_region = np.load(Path(cfg.paths.mosaic) / "mosaic_geometry.npz")["region"]
    bad = np.load(Path(cfg.paths.mosaic) / "mosaic_bad_tiles.npz")["bad"]
    report, failures = {"regions": {}}, []
    for name, code in REGION_CODES.items():
        geo_n = int((geo_region == code).sum())
        n = int((m.region == code).sum())
        n_bad = int((bad & (geo_region == code)).sum())
        report["regions"][name] = {"geometry": geo_n, "bad": n_bad, "used": n}
        if n != geo_n - n_bad:
            failures.append(f"{name}: {n} tiles used, geometry {geo_n} - bad {n_bad}")
        sel = m.region == code
        if not (
            np.isfinite(m.summaries[sel]).all() and np.isfinite(m.kappa[sel]).all()
        ):
            failures.append(f"{name}: non-finite summaries or truth")
    std = dm.standardizer
    s = m.summaries[m.region == TRAIN].astype(np.float64)
    med = np.median(s, 0)
    robust = 1.4826 * np.median(np.abs(s - med), 0)
    ratio = std.scale / robust
    report["standardizer"] = std.to_dict() | {
        "robust_scale": robust.tolist(),
        "scale_ratio": ratio.tolist(),
    }
    report["train_tiles"] = int(len(dm.centres))
    report["val_windows"] = int(dm.val_dataset.cond.shape[0])
    if not (np.isfinite(std.scale).all() and (std.scale > 0).all()):
        failures.append("standardizer scale not finite and positive")
    if (ratio > MAX_SCALE_RATIO).any():
        failures.append(
            f"standardizer scale / robust scale > {MAX_SCALE_RATIO} in channels "
            f"{np.nonzero(ratio > MAX_SCALE_RATIO)[0].tolist()}"
        )
    report["failures"] = failures
    path = Path(
        cfg.get("check_output") or Path(cfg.paths.mosaic) / "check_field_flow_data.json"
    )
    path.write_text(json.dumps(report, indent=1))
    LOGGER.info("regions %s", report["regions"])
    LOGGER.info("kappa RMS %s", np.round(std.kappa_rms, 5).tolist())
    LOGGER.info("scale / robust scale: %s", np.round(ratio, 2).tolist())
    LOGGER.info("wrote %s", path)
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))


if __name__ == "__main__":
    main()
