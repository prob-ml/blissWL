"""Checks for the stage-2 ODE integrators (``field_flow.ode_step``, ``sample_field``).

Run from the repo root: ``python -m pytest images_to_maps/dc2/two_stage/test_ode_methods.py``.
"""

import math

import numpy as np
import pytest
import torch

from images_to_maps.dc2.two_stage.field_flow import (
    N_BINS,
    N_COND,
    N_SUMMARY,
    ODE_METHODS,
    ode_step,
    sample_field,
)


def solve(method, n_steps, z0=0.7):
    """dz/dt = t - z on [0, 1]; exact z(1) = (z0 + 1) / e."""
    z, dt = torch.tensor([z0], dtype=torch.float64), 1.0 / n_steps
    for i in range(n_steps):
        z = ode_step(
            lambda zz, tt: tt - zz,
            z,
            torch.tensor([i * dt], dtype=torch.float64),
            dt,
            method,
        )
    return float(z), (z0 + 1.0) / math.e


@pytest.mark.parametrize("method,order", [("euler", 1), ("midpoint", 2), ("rk4", 4)])
def test_convergence_order(method, order):
    errs = [abs(np.subtract(*solve(method, n))) for n in (16, 32, 64)]
    rates = [math.log2(a / b) for a, b in zip(errs, errs[1:])]
    assert all(abs(r - order) < 0.15 for r in rates), (method, rates)


def test_unknown_method():
    with pytest.raises(ValueError, match="unknown ODE method"):
        ode_step(lambda z, t: z, torch.zeros(1), torch.zeros(1), 0.1, "heun")


class Decay(torch.nn.Module):
    """Stand-in velocity network: v = -z (ignores the conditioning)."""

    pad_multiple = 8

    def forward(self, z, cond, t):
        return -z


def test_sample_field_methods():
    h, w = 13, 11  # padded to 16 x 16 inside sample_field
    cond = torch.zeros(N_COND, h, w, dtype=torch.float64)
    cond[N_SUMMARY] = 1.0
    cond[N_SUMMARY, :3, :4] = 0.0  # invalid tiles
    net = Decay()
    out = {}
    for m in ODE_METHODS:
        gen = torch.Generator().manual_seed(5)
        out[m] = sample_field(net, cond, 3, 40, gen, batch=2, method=m)
        assert out[m].shape == (3, N_BINS, h, w)
        assert (out[m][..., :3, :4] == 0).all()
    # same seed -> same starting noise: every method approaches z0 / e
    gen = torch.Generator().manual_seed(5)
    # sample_field draws float32 noise per batch of samples (2, then 1)
    z0 = torch.cat(
        [torch.randn((n, N_BINS, 16, 16), generator=gen) for n in (2, 1)]
    ).double()
    exact = (z0 * torch.nn.functional.pad(cond[N_SUMMARY], (0, 5, 0, 3)))[
        ..., :h, :w
    ] / math.e
    for m, tol in (("euler", 2e-2), ("midpoint", 2e-4), ("rk4", 1e-8)):
        assert torch.allclose(out[m], exact, atol=tol), m
    with pytest.raises(ValueError, match="unknown ODE method"):
        sample_field(net, cond, 1, 2, torch.Generator(), method="heun")
