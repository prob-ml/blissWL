"""Sample the stage-2 convergence field flow over a whole tract; derive shear by Kaiser-Squires.

Writes a ``.pt`` in the format of ``stitch_flowmatching_samples`` (keys ``samples``,
``target``, ``posterior_mean``, ``ra``, ``dec``, ``coverage``, ``checkpoint``, ...), so
``results/flowmatching.ipynb`` and the comparison script read it unchanged. Shear samples are
the forward Kaiser-Squires transform of each convergence sample over the whole tract, with the
tract mean removed and zeros outside the tract (``field_flow.shear_from_kappa``).

``--prior`` withholds the NPE summaries (the summaries-present channel is zero, as in the
prior-dropout windows of training), so the samples are draws from the flow's learned prior.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.pilot.sample_field_flow \
        --ckpt images_to_maps/results/dc2/two_stage/large/best.pt \
        --summaries images_to_maps/results/dc2/two_stage/npe_summaries --tract 3828 \
        --output images_to_maps/results/dc2/two_stage/large/tract_3828_samples.pt
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from images_to_maps.dc2.two_stage.pilot.field_flow import (
    N_SUMMARY,
    FieldVelocityNet,
    Standardizer,
    load_tract,
    sample_field,
    shear_from_kappa,
)

LOGGER = logging.getLogger("sample_field_flow")


def load_net(ckpt: Path, device):
    state = torch.load(ckpt, map_location=device, weights_only=False)
    meta = state["meta"]
    arm = meta["arm"]
    net = FieldVelocityNet(arm["levels"], arm["base_c"], arm["blocks_per_level"])
    net.load_state_dict(state["ema"])
    return net.to(device).eval(), meta, state


def derive_shear(kappa: np.ndarray) -> np.ndarray:
    """Complex shear (S, H, W, B) from convergence samples (S, H, W, B), per bin and sample."""
    k = np.moveaxis(kappa, -1, 1)  # (S, B, H, W)
    k = k - k.mean(axis=(-2, -1), keepdims=True)
    return np.moveaxis(shear_from_kappa(k), 1, -1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--summaries", type=Path, required=True)
    p.add_argument("--tract", type=int, default=3828)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--num-steps", type=int, default=10)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prior", action="store_true")
    args = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    device = torch.device("cuda")

    net, meta, state = load_net(args.ckpt, device)
    std = Standardizer.from_dict(meta["standardizer"])
    tract = load_tract(
        args.summaries / f"tract_{args.tract}.npz", std, pad=0, device=device
    )
    cond = tract.cond.clone()
    if args.prior:
        cond[:N_SUMMARY] = 0.0
        cond[N_SUMMARY + 1] = 0.0
    gen = torch.Generator(device=device).manual_seed(args.seed)
    z = sample_field(net, cond, args.num_samples, args.num_steps, gen, args.batch)
    kappa = z.permute(0, 2, 3, 1).double().cpu().numpy() * std.kappa_rms  # (S, H, W, 4)
    LOGGER.info(
        "sampled %d maps of %s (step %d, val loss %.4f)",
        kappa.shape[0],
        kappa.shape[1:],
        state["step"],
        state["val_loss"],
    )
    gamma = derive_shear(kappa)

    d = np.load(args.summaries / f"tract_{args.tract}.npz")
    truth = d["truth"].astype(np.float32)
    h, w = truth.shape[:2]
    as_t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)  # noqa: E731
    samples = {
        "shear_1": as_t(gamma.real),
        "shear_2": as_t(gamma.imag),
        "convergence": as_t(kappa),
    }
    out = {
        "samples": samples,
        "posterior_mean": {f: s.mean(0) for f, s in samples.items()},
        "target": {
            "shear_1": as_t(truth[..., 0:4]),
            "shear_2": as_t(truth[..., 4:8]),
            "convergence": as_t(truth[..., 8:12]),
        },
        "ra": as_t(np.repeat(d["ra"][..., None], 4, -1)),
        "dec": as_t(np.repeat(d["dec"][..., None], 4, -1)),
        "coverage": torch.ones((h, w), dtype=torch.int64),
        "tract": args.tract,
        "fields": ("shear_1", "shear_2", "convergence"),
        "checkpoint": str(args.ckpt),
        "config_name": "two_stage_field_flow",
        "config_overrides": [
            f"arm={meta['args']['arm']}",
            f"prior={args.prior}",
            f"step={state['step']}",
            "shear=Kaiser-Squires from convergence",
        ],
        "num_samples": args.num_samples,
        "num_ode_steps": args.num_steps,
        "sampler": "two_stage_field_flow_prior"
        if args.prior
        else "two_stage_field_flow",
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    LOGGER.info("wrote %s", args.output)


if __name__ == "__main__":
    main()
