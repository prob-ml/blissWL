"""Sample the stage-2 field flow over regions of the mosaic (plan step 6).

``sample.regions`` (default ``[test]``, since 2026-12-17; earlier samples used ``[val, test]``)
names the regions sampled: the flow is conditioned on their tiles' summaries only (every other
tile is marked invalid, as train tiles are in validation), over the bounding box of those
regions, in one network pass per ODE step (the network is fully convolutional).
``prior=true`` withholds the summaries (the summaries-present channel is zero), giving draws
from the flow's learned prior; use a different seed from the posterior run.

Writes ``<output>``: ``samples`` (S, 4, h, w) convergence; ``box`` (row0, row1, col0, col1) of the
bounding box in the mosaic; ``regions`` (the region names shown); ``region``, ``truth`` (h, w, 12;
grid-frame shear), ``mean``, ``log_sd`` on the box; and the checkpoint, seed, steps, ODE method
and prior flag.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.sample_mosaic sample.checkpoint=<ckpt> \
        sample.output=<path>.npz [sample.prior=true sample.seed=<other seed>]
        [sample.method=euler|midpoint|rk4 sample.n_steps=<n>]
"""

import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from images_to_maps.dc2.mosaic import REGION_CODES
from images_to_maps.dc2.two_stage.datamodule import (
    TEST,
    VAL,
    load_mosaic_maps,
    phase_arrays,
)
from images_to_maps.dc2.two_stage.field_flow import N_SUMMARY
from images_to_maps.dc2.two_stage.module import FieldFlowModule

LOGGER = logging.getLogger("sample_mosaic")


def visible_box(region: np.ndarray, visible=(VAL, TEST)):
    rows, cols = np.nonzero(np.isin(region, visible))
    return int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1


def conditioning(m, standardizer, names):
    """Conditioning (N_COND, h, w) on the bounding box of the named regions, which alone are shown."""
    names = list(names)
    if not names or len(set(names)) != len(names) or not set(names) <= {"val", "test"}:
        raise ValueError(f"sample.regions must be val and/or test, not {names}")
    shown = tuple(REGION_CODES[k] for k in names)
    cond, _, _ = phase_arrays(m, standardizer, shown, (), pad=0)
    r0, r1, c0, c1 = visible_box(m.region, shown)
    return cond[:, r0:r1, c0:c1].copy(), (r0, r1, c0, c1)


@hydra.main(version_base=None, config_path="..", config_name="config_two_stage")
def main(cfg: DictConfig) -> None:
    s = cfg.sample
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = FieldFlowModule.load_from_checkpoint(
        s.checkpoint, map_location=device
    ).eval()
    (m,) = load_mosaic_maps(
        cfg.summaries.output, cfg.truth.output, cfg.truth.geometry, cfg.bad_tiles.output
    )
    names = [str(k) for k in s.regions]
    cond, (r0, r1, c0, c1) = conditioning(m, module.standardizer, names)
    cond = torch.from_numpy(cond).to(device)
    if s.prior:
        cond[:N_SUMMARY] = 0.0
        cond[N_SUMMARY + 1] = 0.0
    method = s.get(
        "method", "midpoint"
    )  # files written before 2026-12-14 used midpoint
    gen = torch.Generator(device=device).manual_seed(int(s.seed))
    LOGGER.info(
        "regions %s; box rows %d-%d cols %d-%d (%d x %d tiles); %d samples, %d steps (%s), "
        "prior=%s",
        names,
        r0,
        r1,
        c0,
        c1,
        r1 - r0,
        c1 - c0,
        s.n_samples,
        s.n_steps,
        method,
        s.prior,
    )
    samples = module.sample(
        cond,
        int(s.n_samples),
        int(s.n_steps),
        gen,
        batch=int(s.batch),
        method=method,
    )
    samples = samples * cond[N_SUMMARY][None, None]  # zero on invalid tiles
    truth = np.load(cfg.truth.output)["truth"][r0:r1, c0:c1]
    summ = np.load(cfg.summaries.output)
    out = Path(s.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        samples=samples.cpu().numpy().astype(np.float32),
        box=np.array([r0, r1, c0, c1]),
        regions=np.array(names),
        region=m.region[r0:r1, c0:c1],
        truth=truth,
        mean=summ["mean"][r0:r1, c0:c1],
        log_sd=summ["log_sd"][r0:r1, c0:c1],
        checkpoint=str(s.checkpoint),
        seed=int(s.seed),
        n_steps=int(s.n_steps),
        method=method,
        prior=bool(s.prior),
    )
    LOGGER.info("wrote %s", out)


if __name__ == "__main__":
    main()
