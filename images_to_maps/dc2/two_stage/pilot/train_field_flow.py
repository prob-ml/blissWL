"""Train the stage-2 convergence field flow on windows of frozen NPE summaries.

Training windows come only from tracts 3829, 4026 and 4027 (all their tiles are NPE-train);
tract 3828 holds the val and test regions and is never used for training. Validation is the
flow-matching loss on the val tiles of tract 3828 (``split == 1``), from a fixed set of
windows, flow times and base noise, evaluated with the EMA weights; the best EMA weights by
validation loss are kept.

``--train-tracts`` and ``--val-tracts`` replace those defaults (as in the evaluation on tracts
held out from NPE training, whose tiles all have split code 4 and so all train or validate).

Two presets differ only in reach (``--arm``):

* ``small``: no downsampling, one residual block (receptive field 9 tiles), 24x24 windows;
* ``large``: a 3-level U-Net (receptive field larger than its window), 40x40 windows.

Usage (from the repo root)::

    python -m images_to_maps.dc2.two_stage.pilot.train_field_flow --arm large \
        --summaries images_to_maps/results/dc2/two_stage/npe_summaries \
        --output-dir images_to_maps/results/dc2/two_stage/large
"""

import argparse
import copy
import csv
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from images_to_maps.dc2.two_stage.pilot.field_flow import (
    N_SUMMARY,
    FieldVelocityNet,
    Standardizer,
    cut_windows,
    d4_apply,
    d4_apply_cond,
    flow_matching_loss,
    load_tract,
)

LOGGER = logging.getLogger("train_field_flow")
TRAIN_TRACTS = (3829, 4026, 4027)
VAL_TRACT = 3828
# split codes (cache_npe_summaries.SPLIT_CODES) usable for training and for validation:
# NPE-train tiles (0) or NPE-val tiles (1) of the config tracts, and every tile of a tract held
# out from NPE training (4). Which held-out tracts train and which validate is set by tract.
TRAIN_CODES = (0, 4)
VAL_CODES = (1, 4)


def in_codes(split, codes) -> "torch.Tensor | np.ndarray":
    out = split == codes[0]
    for c in codes[1:]:
        out = out | (split == c)
    return out


ARMS = {
    "small": {"window": 24, "levels": 0, "blocks_per_level": 1, "base_c": 128},
    "large": {"window": 40, "levels": 3, "blocks_per_level": 2, "base_c": 64},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--summaries", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--prior-dropout",
        type=float,
        default=0.1,
        help="probability a training window's summaries are withheld (enables prior sampling)",
    )
    p.add_argument("--no-augment", action="store_true", help="disable D4 augmentation")
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument(
        "--val-repeats", type=int, default=8, help="(t, z0) draws per validation window"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train-tracts", type=int, nargs="+", default=list(TRAIN_TRACTS))
    p.add_argument("--val-tracts", type=int, nargs="+", default=[VAL_TRACT])
    p.add_argument(
        "--base-c", type=int, default=None, help="override the arm's base width"
    )
    return p.parse_args()


def validation_set(tracts, window: int, repeats: int, device, seed: int):
    """Fixed windows tiling each tract (stride window/2, overhanging the edges), scored on val tiles."""
    parts = []
    for tract in tracts:
        h, w = tract.shape
        starts_r = range(-(window // 2), h, window // 2)
        starts_c = range(-(window // 2), w, window // 2)
        origins = [(r, c) for r in starts_r for c in starts_c]
        parts.append(cut_windows(tract, origins, window))
    cond, z1, split = (torch.cat(x) for x in zip(*parts))
    val = in_codes(split, VAL_CODES)
    keep = val.flatten(1).any(1)
    cond, z1, split, val = cond[keep], z1[keep], split[keep], val[keep]
    gen = torch.Generator(device=device).manual_seed(seed)
    n = cond.shape[0]
    t = torch.rand((repeats, n), device=device, generator=gen)
    z0 = torch.randn((repeats, *z1.shape), device=device, generator=gen)
    return cond, z1, val, t, z0


@torch.no_grad()
def validation_loss(net, vset, chunk: int = 32) -> float:
    cond, z1, mask, t, z0 = vset
    num, den = 0.0, 0.0
    for r in range(t.shape[0]):
        for s in range(0, cond.shape[0], chunk):
            sl = slice(s, s + chunk)
            m = mask[sl].sum().item()
            loss = flow_matching_loss(
                net, cond[sl], z1[sl], mask[sl], t=t[r, sl], z0=z0[r, sl]
            )
            num += loss.item() * m
            den += m
    return num / den


def main() -> None:
    args = parse_args()
    arm = dict(ARMS[args.arm])
    if args.base_c is not None:
        arm["base_c"] = args.base_c  # saved in meta["arm"], so the sampler rebuilds it
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    window = arm["window"]

    # standardization from the training tracts' tiles only
    summaries, kappas, sha = [], [], set()
    for t in args.train_tracts:
        d = np.load(args.summaries / f"tract_{t}.npz")
        train = in_codes(d["split"], TRAIN_CODES)
        summaries.append(np.concatenate([d["mean"], d["log_sd"]], axis=-1)[train])
        kappas.append(d["truth"][..., 8:12][train])
        sha.add(str(d["checkpoint_sha256"]))
    if len(sha) != 1:
        raise ValueError("summary files come from different NPE checkpoints")
    std = Standardizer.fit(summaries, kappas)
    LOGGER.info("kappa RMS per bin %s", np.round(std.kappa_rms, 5))

    pad = window
    tracts = [
        load_tract(args.summaries / f"tract_{t}.npz", std, pad, device)
        for t in args.train_tracts
    ]
    for t, tr in zip(args.train_tracts, tracts):
        n_train = int(in_codes(tr.split, TRAIN_CODES).sum())
        LOGGER.info(
            "tract %d: %d train tiles of %d", t, n_train, tr.shape[0] * tr.shape[1]
        )
    if set(args.val_tracts) & set(args.train_tracts):
        raise ValueError("a tract is in both --train-tracts and --val-tracts")
    val_tracts = [
        load_tract(args.summaries / f"tract_{t}.npz", std, pad, device)
        for t in args.val_tracts
    ]
    vset = validation_set(val_tracts, window, args.val_repeats, device, seed=1234)
    LOGGER.info(
        "validation: %d windows, %d scored val tiles each repeat",
        vset[0].shape[0],
        int(vset[2].sum()),
    )

    net = FieldVelocityNet(
        arm["levels"], arm["base_c"], arm["blocks_per_level"], dropout=args.dropout
    ).to(device)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    LOGGER.info("arm %s: %.2fM parameters, window %d", args.arm, n_params / 1e6, window)
    opt = torch.optim.AdamW(
        net.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        frac = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 1e-6 + 0.5 * (args.lr - 1e-6) * (1 + math.cos(math.pi * frac))

    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "arm": arm,
        "standardizer": std.to_dict(),
        "train_tracts": list(args.train_tracts),
        "val_tracts": list(args.val_tracts),
        "npe_checkpoint_sha256": sha.pop(),
    }
    log_file = (args.output_dir / "log.csv").open("w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "train_loss", "val_loss", "lr", "seconds"])
    best, running, t0 = float("inf"), [], time.time()

    for step in range(args.steps):
        # random windows, each wholly or partly inside a random training tract
        conds, z1s, masks = [], [], []
        which = rng.integers(len(tracts), size=args.batch)
        for i in range(len(tracts)):
            n = int((which == i).sum())
            if n == 0:
                continue
            h, w = tracts[i].shape
            origins = list(
                zip(
                    rng.integers(-window // 2, h - window // 2, n),
                    rng.integers(-window // 2, w - window // 2, n),
                )
            )
            c, z, s = cut_windows(
                tracts[i], [(int(a), int(b)) for a, b in origins], window
            )
            conds.append(c), z1s.append(z), masks.append(in_codes(s, TRAIN_CODES))
        cond, z1, mask = torch.cat(conds), torch.cat(z1s), torch.cat(masks)
        if not args.no_augment:
            ks = rng.integers(4, size=cond.shape[0])
            trs = rng.integers(2, size=cond.shape[0]).astype(bool)
            cond = torch.stack(
                [d4_apply_cond(x, int(k), bool(tr)) for x, k, tr in zip(cond, ks, trs)]
            )
            z1 = torch.stack(
                [d4_apply(x, int(k), bool(tr)) for x, k, tr in zip(z1, ks, trs)]
            )
            mask = torch.stack(
                [d4_apply(x, int(k), bool(tr)) for x, k, tr in zip(mask, ks, trs)]
            )
        drop = torch.as_tensor(
            rng.random(cond.shape[0]) < args.prior_dropout, device=device
        )
        if drop.any():
            cond = cond.clone()
            cond[drop, :N_SUMMARY] = 0.0
            cond[drop, N_SUMMARY + 1] = 0.0  # summaries-present channel

        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        loss = flow_matching_loss(net, cond, z1, mask, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.lerp_(p, 1 - args.ema)
        running.append(loss.item())

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            val = validation_loss(ema, vset)
            train_loss = float(np.mean(running))
            running = []
            log.writerow(
                [
                    step + 1,
                    f"{train_loss:.5f}",
                    f"{val:.5f}",
                    f"{lr_at(step):.2e}",
                    f"{time.time() - t0:.0f}",
                ]
            )
            log_file.flush()
            state = {
                "ema": ema.state_dict(),
                "meta": meta,
                "step": step + 1,
                "val_loss": val,
            }
            torch.save(state, args.output_dir / "last.pt")
            if val < best:
                best = val
                torch.save(state, args.output_dir / "best.pt")
            LOGGER.info(
                "step %d: train %.4f val %.4f (best %.4f) lr %.1e %.0fs",
                step + 1,
                train_loss,
                val,
                best,
                lr_at(step),
                time.time() - t0,
            )
    (args.output_dir / "summary.json").write_text(
        json.dumps({"best_val_loss": best, **meta}, indent=2)
    )


if __name__ == "__main__":
    main()
