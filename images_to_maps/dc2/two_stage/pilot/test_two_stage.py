"""Checks for the two-stage pilot's lensing, symmetry, network and window conventions.

Run from the repo root: ``python -m pytest images_to_maps/dc2/two_stage/pilot/test_two_stage.py``.
"""

import numpy as np
import torch

from images_to_maps.dc2.kaiser_squires import kaiser_squires
from images_to_maps.dc2.two_stage.pilot.field_flow import (
    N_BINS,
    N_COND,
    N_SUMMARY,
    FieldVelocityNet,
    Standardizer,
    TractTensors,
    cut_windows,
    d4_apply,
    d4_apply_cond,
    d4_shear_signs,
    shear_from_kappa,
)


def periodic_shear(kappa: np.ndarray) -> np.ndarray:
    """Exact forward KS on a periodic square map (no padding, no dropped modes), same frame."""
    n = kappa.shape[-1]
    k2, k1 = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    ksq = k1**2 + k2**2
    ksq[0, 0] = 1.0
    d = (k1**2 - k2**2 + 2j * k1 * k2) / ksq
    d[0, 0] = 0.0
    return np.fft.ifft2(d * np.fft.fft2(kappa))


def smooth_random_field(n=64, seed=0):
    rng = np.random.default_rng(seed)
    k2, k1 = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
    amp = np.exp(-(k1**2 + k2**2) / (2 * 0.08**2))
    field = np.fft.ifft2(amp * np.fft.fft2(rng.standard_normal((n, n)))).real
    return field - field.mean()


def test_d4_shear_signs_match_lensing():
    """Transforming kappa then computing shear equals transforming shear with the stated signs."""
    kappa = smooth_random_field()
    gamma = periodic_shear(kappa)
    for k in range(4):
        for transpose in (False, True):
            op = lambda a: d4_apply(torch.as_tensor(a), k, transpose).numpy()  # noqa: E731
            lhs = periodic_shear(op(kappa))
            s1, s2 = d4_shear_signs(k, transpose)
            rhs = s1 * op(gamma.real) + 1j * s2 * op(gamma.imag)
            np.testing.assert_allclose(
                lhs, rhs, atol=1e-10, err_msg=f"k={k} transpose={transpose}"
            )


def test_d4_cond_flips_only_shear_means():
    cond = torch.randn(N_COND, 8, 8)
    for k in range(4):
        for transpose in (False, True):
            out = d4_apply_cond(cond, k, transpose)
            plain = d4_apply(cond, k, transpose)
            s1, s2 = d4_shear_signs(k, transpose)
            torch.testing.assert_close(out[0:4], s1 * plain[0:4])
            torch.testing.assert_close(out[4:8], s2 * plain[4:8])
            torch.testing.assert_close(out[8:], plain[8:])


def test_shear_from_kappa_inverts_kaiser_squires():
    """KS(forward-KS(kappa)) recovers kappa away from the zero-padded edges."""
    kappa = smooth_random_field(96)
    gamma = shear_from_kappa(kappa)
    back, _ = kaiser_squires(gamma.real, gamma.imag)
    inner = (slice(24, 72), slice(24, 72))
    r = np.corrcoef(back[inner].ravel(), kappa[inner].ravel())[0, 1]
    assert r > 0.99, r


def test_standardizer_keeps_shear_means_uncentred():
    rng = np.random.default_rng(1)
    std = Standardizer.fit(
        [rng.normal(1.0, 2.0, (50, 50, N_SUMMARY))],
        [rng.normal(0, 0.01, (50, 50, N_BINS))],
    )
    assert np.all(std.center[:8] == 0) and np.all(std.center[8:] != 0)
    x = rng.normal(size=N_SUMMARY)
    flipped = x.copy()
    flipped[:8] *= -1
    a, b = std.inputs(x), std.inputs(flipped)
    np.testing.assert_allclose(a[:8], -b[:8], rtol=1e-6)


def test_network_is_size_independent():
    """Away from the edges, the output on a window equals the output on the whole map."""
    torch.manual_seed(0)
    for levels, blocks in ((0, 1), (3, 2)):
        net = FieldVelocityNet(
            levels, base_c=16, blocks_per_level=blocks, dropout=0.0
        ).eval()
        for p in (
            net.parameters()
        ):  # the zero-initialized output layer would make this trivial
            torch.nn.init.normal_(p, std=0.05)
        z = torch.randn(1, N_BINS, 64, 64)
        c = torch.randn(1, N_COND, 64, 64)
        t = torch.tensor([0.3])
        with torch.no_grad():
            full = net(z, c, t)
            win = net(z[..., 8:56, 8:56], c[..., 8:56, 8:56], t)
        if (
            levels == 0
        ):  # receptive field 9: exact equality 4+ tiles from the window edge
            torch.testing.assert_close(win[..., 4:-4, 4:-4], full[..., 12:52, 12:52])
        else:  # strided U-Net: windows aligned to its 8-tile grid agree in the centre
            diff = (win[..., 16:32, 16:32] - full[..., 24:40, 24:40]).abs().max()
            assert diff < 0.1 * full.abs().max(), diff


def test_cut_windows_marks_outside_tiles():
    h = w = 12
    pad = 6
    cond = torch.zeros(N_COND, h + 2 * pad, w + 2 * pad)
    cond[N_SUMMARY:, pad : pad + h, pad : pad + w] = 1
    split = torch.full((h + 2 * pad, w + 2 * pad), -1, dtype=torch.int8)
    split[pad : pad + h, pad : pad + w] = 0
    tract = TractTensors(
        cond, torch.zeros(N_BINS, h + 2 * pad, w + 2 * pad), split, pad, (h, w)
    )
    c, _, s = cut_windows(tract, [(-3, 9)], 6)
    valid = c[0, N_SUMMARY]
    assert valid[:3].sum() == 0 and valid[3:, :3].all() and valid[:, 3:].sum() == 0
    assert ((s[0] == 0) == valid.bool()).all()


def correlated_field(rng, shape, n: int, scale: float) -> np.ndarray:
    """Gaussian random fields (shape, n, n) with a smooth isotropic spectrum (correlation ~scale tiles)."""
    k = np.sqrt(np.add.outer(np.fft.fftfreq(n) ** 2, np.fft.fftfreq(n) ** 2))
    amp = np.exp(-0.5 * (k * scale) ** 2) + 0.05
    white = rng.standard_normal((*shape, n, n))
    return np.real(np.fft.ifft2(np.fft.fft2(white) * amp))


def test_pooled_spread_skill_is_one_when_calibrated():
    """Truth and samples drawn from the same posterior give res/spr ~ 1 and ss/tt ~ 1 at every l."""
    from images_to_maps.dc2.two_stage.pilot.evaluate_tracts import (
        binned_spectra,
        spectra_setup,
    )

    rng = np.random.default_rng(0)
    n, n_tracts, n_s = 48, 40, 100
    sp = spectra_setup(n)
    w = sp.tukey_window(0.1)
    sums = {}
    over = {}
    for _ in range(n_tracts):
        mean = correlated_field(rng, (), n, 6.0)
        truth = mean + correlated_field(rng, (), n, 3.0)
        samples = mean + correlated_field(rng, (n_s,), n, 3.0)
        narrow = mean + 0.5 * (samples - mean)  # overconfident: variance x 1/4
        for target, s in ((sums, samples), (over, narrow)):
            for k, v in binned_spectra(s, truth, sp, w).items():
                target[k] = target.get(k, 0.0) + v
    ssk = sums["res"] / sums["spr"]
    assert np.all(np.abs(ssk - 1) < 0.15), ssk
    assert np.all(np.abs(sums["ss"] / sums["tt"] - 1) < 0.15)
    assert np.all(np.abs(over["res"] / over["spr"] - 4) < 0.6)


def test_jackknife_of_a_mean_is_its_standard_error():
    from images_to_maps.dc2.two_stage.pilot.report_tracts import jackknife

    x = np.random.default_rng(1).standard_normal(25)
    v, se = jackknife(lambda w: (w * x).sum() / w.sum(), len(x))
    assert np.isclose(v, x.mean())
    assert np.isclose(se, x.std(ddof=1) / np.sqrt(len(x)))


def test_train_and_val_codes_include_held_out_tracts():
    from images_to_maps.dc2.two_stage.pilot.train_field_flow import in_codes

    split = np.array([0, 1, 2, 3, 4])
    assert in_codes(split, (0, 4)).tolist() == [True, False, False, False, True]
    assert in_codes(split, (1, 4)).tolist() == [False, True, False, False, True]
