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

Gradient clipping is the trainer's ``gradient_clip_val`` (the pilot: 1.0; the mosaic run: off);
the gradient norm before clipping is logged as ``grad_norm``.

The fitted ``Standardizer`` (from the datamodule) and the network settings are saved in the
checkpoint, so ``FieldFlowModule.load_from_checkpoint`` rebuilds a sampler with no data.
"""

from __future__ import annotations

import copy
import math

import torch
from lightning import LightningModule

from images_to_maps.dc2.two_stage.field_flow import (
    N_BINS,
    FieldVelocityNet,
    Standardizer,
    flow_matching_loss,
    sample_field,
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
    ):
        super().__init__()
        if lr_schedule not in ("warmup_cosine_step", "cosine_epoch"):
            raise ValueError(f"unknown lr_schedule {lr_schedule}")
        if eval_weights not in ("ema", "raw"):
            raise ValueError(f"unknown eval_weights {eval_weights}")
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
        loss = flow_matching_loss(self.net, cond, z1, score)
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

    def validation_step(self, batch, batch_idx):
        cond, z1, score, t, z0 = batch
        m = score.sum().item()
        for name, net in (("raw", self.net), ("ema", self.ema)):
            loss = flow_matching_loss(net, cond, z1, score, t=t, z0=z0)
            self._val_num[name] += loss.item() * m
        self._val_den += m

    def on_validation_epoch_end(self) -> None:
        den = max(self._val_den, 1.0)
        self.log("val/loss_raw", self._val_num["raw"] / den)
        self.log("val/loss_ema", self._val_num["ema"] / den)
        self.log(
            "val/loss", self._val_num[self.hparams.eval_weights] / den, prog_bar=True
        )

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
