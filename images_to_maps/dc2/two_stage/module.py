"""LightningModule for the stage-2 convergence field flow.

Training matches the pilot (``two_stage/pilot/train_field_flow.py``): the flow-matching velocity
loss on scored tiles (``field_flow.flow_matching_loss``), AdamW, a linear warmup then cosine
decay to ``eta_min`` over all training steps (stepped every optimizer step), gradient clipping
(the trainer's ``gradient_clip_val``), and an exponential moving average of the weights updated
after every step. Validation and checkpoints use the EMA weights; the validation loss is the
squared velocity error averaged over every scored (tile, bin) of the fixed validation windows.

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
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = FieldVelocityNet(
            levels, base_c, blocks_per_level, dropout=dropout, max_mult=max_mult
        )
        self.ema = copy.deepcopy(self.net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.standardizer: Standardizer | None = None
        self._val_num = self._val_den = 0.0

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

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        with torch.no_grad():
            for pe, p in zip(self.ema.parameters(), self.net.parameters()):
                pe.lerp_(p, 1 - self.hparams.ema_decay)

    def configure_optimizers(self):
        h = self.hparams
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=h.lr, weight_decay=h.weight_decay
        )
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
        self._val_num = self._val_den = 0.0

    def validation_step(self, batch, batch_idx):
        cond, z1, score, t, z0 = batch
        m = score.sum().item()
        loss = flow_matching_loss(self.ema, cond, z1, score, t=t, z0=z0)
        self._val_num += loss.item() * m
        self._val_den += m

    def on_validation_epoch_end(self) -> None:
        self.log("val/loss", self._val_num / max(self._val_den, 1.0), prog_bar=True)

    # ----------------------------------------------------------------------------- sampling

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_samples: int,
        n_steps: int,
        generator: torch.Generator,
        batch: int = 16,
    ):
        """Convergence samples (n_samples, N_BINS, H, W), de-standardized, from one whole map's cond."""
        z = sample_field(self.ema, cond, n_samples, n_steps, generator, batch=batch)
        rms = torch.as_tensor(
            self.standardizer.kappa_rms, dtype=z.dtype, device=z.device
        )
        return z * rms.view(1, N_BINS, 1, 1)
