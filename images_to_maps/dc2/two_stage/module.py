"""LightningModule for the stage-2 convergence field flow.

The loss is the flow-matching velocity loss on scored tiles (``field_flow.flow_matching_loss``),
optimized with AdamW. An exponential moving average (EMA) of the weights is updated after every
step and saved in the checkpoint next to the trained weights. The validation loss is the squared
velocity error averaged over every scored (tile, bin) of the fixed validation windows; it is
logged for both sets of weights (``val/loss_raw``, ``val/loss_ema``).

Two settings choose between the mosaic run's training and the pilot's
(``two_stage/pilot/train_field_flow.py``):

* ``lr_schedule``: ``cosine_epoch`` is cosine annealing from ``lr`` to ``eta_min`` over
  ``max_epochs``, stepped every epoch, with no warmup (as the stage-1 NPE); ``warmup_cosine_step``
  (the pilot) is a linear warmup over ``warmup_steps`` and then cosine decay to ``eta_min`` over
  all training steps, stepped every optimizer step;
* ``eval_weights``: ``raw`` (the trained weights) or ``ema`` (the pilot). These weights give
  ``val/loss``, which selects the checkpoint, and are the ones ``sample`` uses.

Two settings change the training loss (defaults: the usual loss):

* ``loss_scales``: block sizes of the multiscale loss (``field_flow.multiscale_loss``), e.g.
  ``[1, 4, 16, 64]``; empty is the usual per-tile velocity loss;
* ``t_shift``: training times are drawn uniformly and shifted toward the noise end by
  ``field_flow.shift_time`` (1 is uniform).

Validation is the same for every setting: fixed windows, times and noise. Besides ``val/loss``, it
logs ``val/loss_ms`` (``_raw``, ``_ema``): the multiscale loss over ``val_scales`` (default
[1, 4, 16, 64]) pooled over all validation windows, for checkpoint selection on large-scale error
(``ModelCheckpoint(monitor="val/loss_ms")``; ``EarlyStoppingAll`` waits for every monitored loss).

Gradient clipping is the trainer's ``gradient_clip_val`` (the pilot: 1.0; the mosaic run: off);
the gradient norm before clipping is logged as ``grad_norm``.

The fitted ``Standardizer`` (from the datamodule) and the network settings are saved in the
checkpoint, so ``FieldFlowModule.load_from_checkpoint`` rebuilds a sampler with no data.
"""

from __future__ import annotations

import copy
import math

import torch
from lightning import Callback, LightningModule

from images_to_maps.dc2.two_stage.field_flow import (
    N_BINS,
    FieldVelocityNet,
    Standardizer,
    block_sums,
    flow_matching_loss,
    sample_field,
    tile_loss,
    velocity_error,
)


class FieldFlowModule(LightningModule):
    def __init__(
        self,
        window: int,
        levels: int,
        base_c: int = 64,
        blocks_per_level: int = 2,
        max_mult: int = 4,
        dropout: float = 0.1,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        warmup_steps: int = 1000,
        eta_min: float = 1e-6,
        ema_decay: float = 0.999,
        lr_schedule: str = "warmup_cosine_step",
        eval_weights: str = "ema",
        loss_scales: list[int] | tuple[int, ...] = (),
        t_shift: float = 1.0,
        val_scales: list[int] | tuple[int, ...] = (1, 4, 16, 64),
    ):
        super().__init__()
        if lr_schedule not in ("warmup_cosine_step", "cosine_epoch"):
            raise ValueError(f"unknown lr_schedule {lr_schedule}")
        if eval_weights not in ("ema", "raw"):
            raise ValueError(f"unknown eval_weights {eval_weights}")
        # plain types in the saved hyperparameters (save_hyperparameters reads these locals)
        loss_scales = [int(x) for x in loss_scales]
        val_scales = [int(x) for x in val_scales]
        t_shift = float(t_shift)
        if t_shift <= 0:
            raise ValueError(f"t_shift must be positive, got {t_shift}")
        if not len(val_scales):
            raise ValueError("val_scales is empty")
        self.save_hyperparameters()
        self.net = FieldVelocityNet(
            levels, base_c, blocks_per_level, dropout=dropout, max_mult=max_mult
        )
        self.ema = copy.deepcopy(self.net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.standardizer: Standardizer | None = None
        self._val_num = {"raw": 0.0, "ema": 0.0}
        self._val_den = 0.0
        self._val_ms = {}

    @property
    def eval_net(self) -> FieldVelocityNet:
        """The weights used for ``val/loss`` and sampling (``eval_weights``)."""
        return self.ema if self.hparams.eval_weights == "ema" else self.net

    # ---------------------------------------------------------------- data link and checkpoint

    def setup(self, stage: str) -> None:
        dm = (
            getattr(self.trainer, "datamodule", None)
            if self._trainer is not None
            else None
        )
        if dm is not None and getattr(dm, "standardizer", None) is not None:
            self.standardizer = dm.standardizer
            if dm.window != self.hparams.window:
                raise ValueError(
                    f"datamodule window {dm.window} != module window {self.hparams.window}"
                )

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["standardizer"] = self.standardizer.to_dict()

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.standardizer = Standardizer.from_dict(checkpoint["standardizer"])

    # ----------------------------------------------------------------------------- training

    def training_step(self, batch, batch_idx):
        cond, z1, score = batch
        h = self.hparams
        loss = flow_matching_loss(
            self.net,
            cond,
            z1,
            score,
            scales=tuple(h.get("loss_scales", ())),
            t_shift=float(h.get("t_shift", 1.0)),
        )
        self.log(
            "train/loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=cond.shape[0],
        )
        self.log(
            "lr", self.optimizers().param_groups[0]["lr"], on_step=True, on_epoch=False
        )
        return loss

    def on_before_optimizer_step(self, optimizer) -> None:
        # total gradient norm, before any clipping
        norms = [p.grad.norm() for p in self.net.parameters() if p.grad is not None]
        self.log("grad_norm", torch.stack(norms).norm(), on_step=True, on_epoch=False)

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        with torch.no_grad():
            for pe, p in zip(self.ema.parameters(), self.net.parameters()):
                pe.lerp_(p, 1 - self.hparams.ema_decay)

    def configure_optimizers(self):
        h = self.hparams
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=h.lr, weight_decay=h.weight_decay
        )
        if h.lr_schedule == "cosine_epoch":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=self.trainer.max_epochs, eta_min=h.eta_min
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
            }
        total = int(self.trainer.estimated_stepping_batches)

        def factor(step: int) -> float:  # the pilot's lr_at(step) / lr
            if step < h.warmup_steps:
                return (step + 1) / h.warmup_steps
            frac = (step - h.warmup_steps) / max(1, total - h.warmup_steps)
            return (
                h.eta_min + 0.5 * (h.lr - h.eta_min) * (1 + math.cos(math.pi * frac))
            ) / h.lr

        sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }

    # --------------------------------------------------------------------------- validation

    def on_validation_epoch_start(self) -> None:
        self._val_num = {"raw": 0.0, "ema": 0.0}
        self._val_den = 0.0
        scales = tuple(self.hparams.get("val_scales", (1, 4, 16, 64)))
        self._val_ms = {k: [[0.0, 0.0] for _ in scales] for k in ("raw", "ema")}

    def validation_step(self, batch, batch_idx):
        cond, z1, score, t, z0 = batch
        m = score.sum().item()
        scales = tuple(self.hparams.get("val_scales", (1, 4, 16, 64)))
        for name, net in (("raw", self.net), ("ema", self.ema)):
            err, mask = velocity_error(net, cond, z1, score, t=t, z0=z0)
            self._val_num[name] += tile_loss(err, mask).item() * m
            for acc, (num, den) in zip(
                self._val_ms[name], block_sums(err, mask, scales)
            ):
                acc[0] += num.item()
                acc[1] += den.item()
        self._val_den += m

    def on_validation_epoch_end(self) -> None:
        den = max(self._val_den, 1.0)
        self.log("val/loss_raw", self._val_num["raw"] / den)
        self.log("val/loss_ema", self._val_num["ema"] / den)
        self.log(
            "val/loss", self._val_num[self.hparams.eval_weights] / den, prog_bar=True
        )
        # multiscale loss pooled over all validation windows: per scale, sum of numerators over
        # sum of denominators, then the mean over scales
        ms = {
            k: sum(n / max(d, 1e-12) for n, d in v) / len(v)
            for k, v in self._val_ms.items()
        }
        self.log("val/loss_ms_raw", ms["raw"])
        self.log("val/loss_ms_ema", ms["ema"])
        self.log("val/loss_ms", ms[self.hparams.eval_weights])
        # each block size's term (eval weights), whose mean is val/loss_ms
        scales = tuple(self.hparams.get("val_scales", (1, 4, 16, 64)))
        for s, (n, d) in zip(scales, self._val_ms[self.hparams.eval_weights]):
            self.log(f"val/loss_ms_s{s}", n / max(d, 1e-12))

    # ----------------------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        n_steps: int,
        generator: torch.Generator,
        batch: int = 16,
        method: str = "midpoint",
    ):
        """Convergence samples (n_samples, N_BINS, H, W), de-standardized, from one whole map's cond."""
        z = sample_field(
            self.eval_net,
            cond,
            n_samples,
            n_steps,
            generator,
            batch=batch,
            method=method,
        )
        rms = torch.as_tensor(
            self.standardizer.kappa_rms, dtype=z.dtype, device=z.device
        )
        return z * rms.view(1, N_BINS, 1, 1)


class EarlyStoppingAll(Callback):
    """Stop when none of ``monitors`` has improved for ``patience`` validation epochs.

    Lightning's ``EarlyStopping`` follows one metric; with two checkpoint-selection losses (e.g.
    ``val/loss`` and ``val/loss_ms``), stopping on one could end the run before the other reaches
    its best. An improvement is a strictly lower (``mode="min"``) or higher value than the best so
    far, as in ``EarlyStopping`` with ``min_delta=0``; the sanity check is ignored."""

    def __init__(self, monitors, patience: int = 10, mode: str = "min"):
        super().__init__()
        if mode not in ("min", "max"):
            raise ValueError(f"unknown mode {mode}")
        if not len(monitors):
            raise ValueError("no monitors")
        self.monitors, self.patience, self.mode = list(monitors), int(patience), mode
        self.best: dict[str, float] = {}
        self.wait_count = 0
        self.stopped_epoch = -1

    def _better(self, x: float, best: float | None) -> bool:
        return best is None or (x < best if self.mode == "min" else x > best)

    def on_validation_end(self, trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        improved = False
        for k in self.monitors:
            if k not in trainer.callback_metrics:
                raise KeyError(f"EarlyStoppingAll: {k} was not logged")
            x = float(trainer.callback_metrics[k])
            if self._better(x, self.best.get(k)):
                self.best[k], improved = x, True
        self.wait_count = 0 if improved else self.wait_count + 1
        if self.wait_count >= self.patience:
            trainer.should_stop = True
            self.stopped_epoch = trainer.current_epoch

    def state_dict(self) -> dict:
        return {
            "best": dict(self.best),
            "wait_count": self.wait_count,
            "stopped_epoch": self.stopped_epoch,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.best = dict(state_dict["best"])
        self.wait_count = state_dict["wait_count"]
        self.stopped_epoch = state_dict["stopped_epoch"]
