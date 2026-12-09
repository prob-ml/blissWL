"""Stage 2 of the two-stage pilot: a convergence field flow over large windows of NPE summaries.

The network sees, on the tile grid, the 24 per-tile NPE summary channels (posterior mean and
log-SD of shear_1, shear_2 and convergence in four redshift bins; ``cache_npe_summaries``), a
tile-validity channel, a summaries-present channel, the current flow state z_t of the four
convergence bins, and the flow time t. It outputs the flow-matching velocity of the four
convergence bins. Shear is not modelled: it is derived from sampled convergence
(``shear_from_kappa``).

Everything is translation equivariant and normalizes per tile over channels only (no
statistics over space), so the network behaves the same on a training window and on a whole
tract. Windows may hang over a tract edge: tiles outside hold zeros, are marked invalid, and
are never scored, which trains the edge behaviour that the test region (on the tract's
south-east edge) needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

N_BINS = 4
N_SUMMARY = 24  # mean (shear_1, shear_2, convergence) x 4 bins, then log_sd, same order
GAMMA_MEAN_CHANNELS = (slice(0, 4), slice(4, 8))  # shear_1, shear_2 posterior means
N_COND = N_SUMMARY + 2  # + valid, summaries-present


# ----------------------------------------------------------------------------- lensing


def shear_from_kappa(kappa: np.ndarray, pad_factor: int = 2) -> np.ndarray:
    """Forward Kaiser-Squires, complex shear from convergence (..., n_rows, n_cols).

    The inverse of ``images_to_maps.dc2.kaiser_squires.kaiser_squires`` (same (column, row)
    frame, the same dropped Nyquist modes, zero-padded by ``pad_factor``): gamma_hat =
    (k1^2 - k2^2 + 2i k1 k2) / k^2 kappa_hat with k1 along columns and k2 along rows.
    """
    n_rows, n_cols = kappa.shape[-2:]
    pr, pc = pad_factor * n_rows, pad_factor * n_cols
    padded = np.zeros(kappa.shape[:-2] + (pr, pc), dtype=complex)
    padded[..., :n_rows, :n_cols] = np.nan_to_num(kappa)
    k2, k1 = np.meshgrid(np.fft.fftfreq(pr), np.fft.fftfreq(pc), indexing="ij")
    ksq = k1**2 + k2**2
    ksq[0, 0] = 1.0
    d = (k1**2 - k2**2 + 2j * k1 * k2) / ksq
    d[0, 0] = 0.0
    d[((k1 == -0.5) & (k2 != 0)) | ((k2 == -0.5) & (k1 != 0))] = 0.0
    return np.fft.ifft2(d * np.fft.fft2(padded))[..., :n_rows, :n_cols]


# ----------------------------------------------------------------------- D4 symmetry


def d4_apply(x: Tensor, k: int, transpose: bool) -> Tensor:
    """Rotate the last two (row, column) axes by k quarter turns, after an optional transpose."""
    if transpose:
        x = x.transpose(-1, -2)
    return torch.rot90(x, k, dims=(-2, -1))


def d4_shear_signs(k: int, transpose: bool) -> tuple[int, int]:
    """Signs (s1, s2) such that shear maps transform as (s1 * gamma1, s2 * gamma2).

    In the (column, row) frame gamma1 = (psi_xx - psi_yy) / 2 and gamma2 = psi_xy. A transpose
    swaps x and y: gamma1 -> -gamma1. A quarter turn is a transpose then an axis flip, and a
    flip sends gamma2 -> -gamma2, so a quarter turn gives (-1, -1) and a half turn (+1, +1).
    Verified numerically against ``shear_from_kappa`` in the unit tests.
    """
    s1, s2 = (-1 if transpose else 1), 1
    if k % 2:
        s1, s2 = -s1, -s2
    return s1, s2


def d4_apply_cond(cond: Tensor, k: int, transpose: bool) -> Tensor:
    """D4 on conditioning channels (..., N_COND, H, W): shear-mean channels change sign."""
    out = d4_apply(cond, k, transpose)
    s1, s2 = d4_shear_signs(k, transpose)
    if s1 < 0 or s2 < 0:
        out = out.clone()
        if s1 < 0:
            out[..., GAMMA_MEAN_CHANNELS[0], :, :] *= -1
        if s2 < 0:
            out[..., GAMMA_MEAN_CHANNELS[1], :, :] *= -1
    return out


# ------------------------------------------------------------------- standardization


@dataclass
class Standardizer:
    """Per-channel input scaling and per-bin convergence scaling, fitted on training tiles.

    Shear-mean channels are scaled but not centred, so a sign flip (D4) commutes with the
    standardization. Convergence is divided by its per-bin RMS (not centred), as the flow's
    target.
    """

    center: np.ndarray  # (24,)
    scale: np.ndarray  # (24,)
    kappa_rms: np.ndarray  # (4,)

    @classmethod
    def fit(
        cls, summaries: list[np.ndarray], kappas: list[np.ndarray]
    ) -> "Standardizer":
        s = np.concatenate([x.reshape(-1, N_SUMMARY) for x in summaries]).astype(
            np.float64
        )
        k = np.concatenate([x.reshape(-1, N_BINS) for x in kappas]).astype(np.float64)
        center = s.mean(0)
        center[0:8] = 0.0
        scale = np.sqrt(((s - center) ** 2).mean(0))
        return cls(center, scale, np.sqrt((k**2).mean(0)))

    def inputs(self, summaries: np.ndarray) -> np.ndarray:
        return ((summaries - self.center) / self.scale).astype(np.float32)

    def to_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("center", "scale", "kappa_rms")}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(
            *(
                np.asarray(d[k], dtype=np.float64)
                for k in ("center", "scale", "kappa_rms")
            )
        )


# -------------------------------------------------------------------------- networks


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each tile (no statistics over space)."""

    def __init__(self, c: int):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def time_features(t: Tensor, dim: int) -> Tensor:
    """Sinusoidal features of t in [0, 1], shape (B, dim)."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device) * (-math.log(1000.0) / (half - 1))
    )
    arg = 1000.0 * t[:, None] * freqs[None, :]
    return torch.cat([arg.sin(), arg.cos()], dim=1)


class ResBlock(nn.Module):
    """Pre-norm residual block with FiLM time conditioning; receptive field +4 tiles."""

    def __init__(self, c_in: int, c_out: int, t_dim: int, dropout: float):
        super().__init__()
        self.norm1 = ChannelNorm(c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.film = nn.Linear(t_dim, 2 * c_out)
        self.norm2 = ChannelNorm(c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: Tensor, temb: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(temb)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return self.skip(x) + h


class FieldVelocityNet(nn.Module):
    """Velocity of the 4 convergence bins from (z_t, conditioning, t) on a tile grid.

    ``levels`` 2x downsamplings (0 = no downsampling): the small-reach arm uses levels=0 and
    one block (receptive field 9 tiles: 3x3 in, block +4, 3x3 out); the large-reach arm uses
    levels=3 with two blocks per level. Inputs must have height and width divisible by
    2**levels (``pad_multiple``).
    """

    def __init__(
        self,
        levels: int,
        base_c: int = 64,
        blocks_per_level: int = 2,
        t_dim: int = 128,
        dropout: float = 0.1,
        max_mult: int = 4,
    ):
        super().__init__()
        self.levels = levels
        self.t_dim = t_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim)
        )
        self.inp = nn.Conv2d(N_BINS + N_COND, base_c, 3, padding=1)
        widths = [base_c * min(2**i, max_mult) for i in range(levels + 1)]
        self.down = nn.ModuleList()
        self.pools = nn.ModuleList()
        c = base_c
        for i, w in enumerate(widths):
            blocks = nn.ModuleList()
            for _ in range(blocks_per_level):
                blocks.append(ResBlock(c, w, t_dim, dropout))
                c = w
            self.down.append(blocks)
            if i < levels:
                self.pools.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid = nn.ModuleList(
            [ResBlock(c, c, t_dim, dropout) for _ in range(2 if levels else 0)]
        )
        self.up = nn.ModuleList()
        self.upsample = nn.ModuleList()
        for i in reversed(range(levels)):
            w = widths[i]
            self.upsample.append(nn.Conv2d(c, c, 3, padding=1))
            blocks = nn.ModuleList()
            for j in range(blocks_per_level):
                blocks.append(
                    ResBlock(c + (widths[i] if j == 0 else 0), w, t_dim, dropout)
                )
                c = w
            self.up.append(blocks)
        self.out_norm = ChannelNorm(c)
        self.out = nn.Conv2d(c, N_BINS, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @property
    def pad_multiple(self) -> int:
        return 2**self.levels

    def forward(self, zt: Tensor, cond: Tensor, t: Tensor) -> Tensor:
        temb = self.t_mlp(time_features(t, self.t_dim))
        h = self.inp(torch.cat([zt, cond], dim=1))
        skips = []
        for i, blocks in enumerate(self.down):
            for block in blocks:
                h = block(h, temb)
            if i < self.levels:
                skips.append(h)
                h = self.pools[i](h)
        for block in self.mid:
            h = block(h, temb)
        for upsample, blocks in zip(self.upsample, self.up):
            h = upsample(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = torch.cat([h, skips.pop()], dim=1)
            for block in blocks:
                h = block(h, temb)
        return self.out(F.silu(self.out_norm(h)))


# ------------------------------------------------------------------------------ data


@dataclass
class TractTensors:
    """One tract on the GPU, padded by ``pad`` tiles of zeros on every side."""

    cond: (
        Tensor  # (N_COND, H + 2p, W + 2p): standardized summaries, valid, present (=1)
    )
    z1: Tensor  # (N_BINS, H + 2p, W + 2p): convergence / per-bin RMS, 0 outside
    split: Tensor  # (H + 2p, W + 2p) int8 split code, -1 outside
    pad: int
    shape: tuple[int, int]


def load_tract(npz_path, std: Standardizer, pad: int, device) -> TractTensors:
    d = np.load(npz_path)
    summaries = np.concatenate([d["mean"], d["log_sd"]], axis=-1)
    kappa = d["truth"][..., 8:12]
    h, w = kappa.shape[:2]
    cond = np.zeros((N_COND, h + 2 * pad, w + 2 * pad), np.float32)
    cond[:N_SUMMARY, pad : pad + h, pad : pad + w] = std.inputs(summaries).transpose(
        2, 0, 1
    )
    cond[N_SUMMARY:, pad : pad + h, pad : pad + w] = 1.0  # valid, summaries present
    z1 = np.zeros((N_BINS, h + 2 * pad, w + 2 * pad), np.float32)
    z1[:, pad : pad + h, pad : pad + w] = (kappa / std.kappa_rms).transpose(2, 0, 1)
    split = np.full((h + 2 * pad, w + 2 * pad), -1, np.int8)
    split[pad : pad + h, pad : pad + w] = d["split"]
    to = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    return TractTensors(to(cond), to(z1), to(split), pad, (h, w))


def cut_windows(tract: TractTensors, origins: list[tuple[int, int]], size: int):
    """Windows (B, C, size, size) with origins in unpadded tract coordinates (may be negative)."""
    p = tract.pad
    cond = torch.stack(
        [tract.cond[:, r + p : r + p + size, c + p : c + p + size] for r, c in origins]
    )
    z1 = torch.stack(
        [tract.z1[:, r + p : r + p + size, c + p : c + p + size] for r, c in origins]
    )
    split = torch.stack(
        [tract.split[r + p : r + p + size, c + p : c + p + size] for r, c in origins]
    )
    return cond, z1, split


def flow_matching_loss(
    net: FieldVelocityNet,
    cond: Tensor,
    z1: Tensor,
    score_mask: Tensor,
    generator: torch.Generator | None = None,
    t: Tensor | None = None,
    z0: Tensor | None = None,
) -> Tensor:
    """Velocity MSE averaged over scored tiles and bins; z_t is zero on invalid tiles."""
    b = z1.shape[0]
    if t is None:
        t = torch.rand(b, device=z1.device, generator=generator)
    if z0 is None:
        z0 = torch.randn(z1.shape, device=z1.device, generator=generator)
    valid = cond[:, N_SUMMARY : N_SUMMARY + 1]
    zt = ((1 - t.view(b, 1, 1, 1)) * z0 + t.view(b, 1, 1, 1) * z1) * valid
    pred = net(zt, cond, t)
    m = score_mask[:, None].to(pred.dtype)
    return (((pred - (z1 - z0)) ** 2) * m).sum() / (m.sum() * N_BINS).clamp_min(1.0)


@torch.no_grad()
def sample_field(
    net: FieldVelocityNet,
    cond: Tensor,
    n_samples: int,
    n_steps: int,
    generator: torch.Generator,
    batch: int = 16,
) -> Tensor:
    """Posterior samples (n_samples, N_BINS, H, W) of standardized convergence, midpoint ODE.

    ``cond`` (N_COND, H, W) is one whole map; it is zero-padded to the network's multiple and
    the padding is marked invalid (zeros), exactly like the tiles outside a training window's
    tract. The state is held at zero on invalid tiles.
    """
    m = net.pad_multiple
    h, w = cond.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    cond_p = F.pad(cond, (0, pw, 0, ph))
    valid = cond_p[N_SUMMARY : N_SUMMARY + 1][None]
    out = []
    for start in range(0, n_samples, batch):
        n = min(batch, n_samples - start)
        c = cond_p[None].expand(n, -1, -1, -1)
        z = (
            torch.randn(
                (n, N_BINS, *cond_p.shape[-2:]), device=cond.device, generator=generator
            )
            * valid
        )
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t0 = torch.full((n,), i * dt, device=cond.device)
            v = net(z, c, t0) * valid
            z_mid = z + 0.5 * dt * v
            v = net(z_mid, c, t0 + 0.5 * dt) * valid
            z = z + dt * v
        out.append(z[..., :h, :w])
    return torch.cat(out)
