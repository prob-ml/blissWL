"""Stage 2 of the two-stage procedure: a convergence field flow conditioned on NPE summaries.

The network sees, on the tile grid, the 24 per-tile NPE summary channels (posterior mean and
log-SD of shear_1, shear_2 and convergence in four redshift bins), a tile-validity channel, a
summaries-present channel, the current flow state z_t of the four convergence bins, and the flow
time t. It outputs the flow-matching velocity of the four convergence bins. Shear is not
modelled: it is derived from sampled convergence (``shear_from_kappa``).

Everything is translation equivariant and normalizes per tile over channels only (no statistics
over space), so the network behaves the same on a training window and on a whole region. Tiles
outside the data (outside a region, or padding) hold zeros, are marked invalid, and are never
scored.

The lensing, D4, standardization, network, loss and sampler code is carried over unchanged from
the pilot (``two_stage/pilot/field_flow.py``), so results are comparable.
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


# -------------------------------------------------------------- loss and sampling


def shift_time(u: Tensor, shift: float) -> Tensor:
    """Time shift t = u / (u + shift (1 - u)) (Stable Diffusion 3's, for t = 0 noise and t = 1
    data): shift > 1 moves training times toward the noise end (shift 3: median 0.25); 1 is the
    identity."""
    return u / (u + shift * (1 - u))


def velocity_error(
    net: FieldVelocityNet,
    cond: Tensor,
    z1: Tensor,
    score_mask: Tensor,
    generator: torch.Generator | None = None,
    t: Tensor | None = None,
    z0: Tensor | None = None,
    t_shift: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Velocity error pred - (z1 - z0) (B, N_BINS, H, W) and the scored-tile mask (B, 1, H, W).

    ``t`` is drawn uniformly (then ``shift_time`` by ``t_shift``) unless given; ``z0`` is
    standard normal unless given; z_t is zero on invalid tiles."""
    b = z1.shape[0]
    if t is None:
        t = torch.rand(b, device=z1.device, generator=generator)
        if t_shift != 1.0:
            t = shift_time(t, t_shift)
    if z0 is None:
        z0 = torch.randn(z1.shape, device=z1.device, generator=generator)
    valid = cond[:, N_SUMMARY : N_SUMMARY + 1]
    zt = ((1 - t.view(b, 1, 1, 1)) * z0 + t.view(b, 1, 1, 1) * z1) * valid
    pred = net(zt, cond, t)
    m = score_mask[:, None].to(pred.dtype)
    return pred - (z1 - z0), m


def tile_loss(err: Tensor, m: Tensor) -> Tensor:
    """Squared velocity error averaged over scored tiles and bins (the usual loss)."""
    return ((err**2) * m).sum() / (m.sum() * N_BINS).clamp_min(1.0)


def block_sums(err: Tensor, m: Tensor, scales) -> list[tuple[Tensor, Tensor]]:
    """Per scale s, the (numerator, denominator) of s^2 x the mean squared s x s block mean of
    the velocity error: a block's mean is over its scored tiles, and each block is weighted by its
    fraction of scored tiles w, so numerator = s^2 sum_blocks,bins w mean^2 and denominator =
    N_BINS sum_blocks w. Averaging over a block shrinks white error by 1/s^2, so the s^2 factor
    gives each scale about the weight of the per-tile term; s = 1 is ``tile_loss``'s sums."""
    h, w = err.shape[-2:]
    out = []
    for s in scales:
        s = int(s)
        if s < 1 or h % s or w % s:
            raise ValueError(f"block size {s} does not divide the {h} x {w} window")
        cnt = F.avg_pool2d(m, s) * (s * s)  # scored tiles per block
        mean = F.avg_pool2d(err * m, s) * (s * s) / cnt.clamp_min(1.0)
        frac = cnt / (s * s)
        out.append(((s * s) * (frac * mean**2).sum(), frac.sum() * N_BINS))
    return out


def multiscale_loss(err: Tensor, m: Tensor, scales) -> Tensor:
    """Mean over ``scales`` of the block terms (``block_sums``)."""
    terms = [num / den.clamp_min(1e-12) for num, den in block_sums(err, m, scales)]
    return torch.stack(terms).mean()


def flow_matching_loss(
    net: FieldVelocityNet,
    cond: Tensor,
    z1: Tensor,
    score_mask: Tensor,
    generator: torch.Generator | None = None,
    t: Tensor | None = None,
    z0: Tensor | None = None,
    scales=(),
    t_shift: float = 1.0,
) -> Tensor:
    """Velocity MSE averaged over scored tiles and bins (``scales`` empty, the default), or the
    multiscale loss over block sizes ``scales`` (``multiscale_loss``); training times are shifted
    toward the noise end by ``t_shift`` (``shift_time``; 1, the default, is uniform)."""
    err, m = velocity_error(net, cond, z1, score_mask, generator, t, z0, t_shift)
    return multiscale_loss(err, m, scales) if len(scales) else tile_loss(err, m)


ODE_METHODS = ("euler", "midpoint", "rk4")


def ode_step(vel, z: Tensor, t: Tensor, dt: float, method: str) -> Tensor:
    """One step of dz/dt = vel(z, t) from t to t + dt (``t`` a per-sample tensor)."""
    if method == "euler":
        return z + dt * vel(z, t)
    if method == "midpoint":
        v = vel(z, t)
        z_mid = z + 0.5 * dt * v
        return z + dt * vel(z_mid, t + 0.5 * dt)
    if method == "rk4":
        k1 = vel(z, t)
        k2 = vel(z + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = vel(z + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = vel(z + dt * k3, t + dt)
        return z + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    raise ValueError(f"unknown ODE method {method!r}; one of {ODE_METHODS}")


@torch.no_grad()
def sample_field(
    net: FieldVelocityNet,
    cond: Tensor,
    n_samples: int,
    n_steps: int,
    generator: torch.Generator,
    batch: int = 16,
    method: str = "midpoint",
) -> Tensor:
    """Posterior samples (n_samples, N_BINS, H, W) of standardized convergence.

    The flow ODE dz/dt = v(z, t | cond) is integrated from t = 0 (Gaussian noise) to 1 in
    ``n_steps`` equal steps by ``method`` (``ODE_METHODS``): ``euler`` (1 network evaluation per
    step, first order), ``midpoint`` (2, second order; the default) or ``rk4`` (classical
    Runge-Kutta, 4, fourth order). The only random draw is the starting noise, so a given
    generator seed starts every method from the same noise.

    ``cond`` (N_COND, H, W) is one whole map; it is zero-padded to the network's multiple and
    the padding is marked invalid (zeros), exactly like the tiles outside a training window's
    tract. The state is held at zero on invalid tiles.
    """
    if method not in ODE_METHODS:
        raise ValueError(f"unknown ODE method {method!r}; one of {ODE_METHODS}")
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
            z = ode_step(lambda zz, tt: net(zz, c, tt) * valid, z, t0, dt, method)
        out.append(z[..., :h, :w])
    return torch.cat(out)
