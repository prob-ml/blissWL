"""Checks that the Lightning field flow reproduces the pilot, and its region masking.

Run from the repo root: ``python -m pytest images_to_maps/dc2/two_stage/test_field_flow_port.py``.
Tests marked ``needs_summaries`` read the pilot's per-tract summary files.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from images_to_maps.dc2.two_stage import field_flow as ff
from images_to_maps.dc2.two_stage.datamodule import (
    TEST,
    TRAIN,
    VAL,
    FieldMap,
    FieldWindowDataModule,
    TrainWindows,
    cut,
    load_tract_maps,
    phase_arrays,
)
from images_to_maps.dc2.two_stage.module import FieldFlowModule
from images_to_maps.dc2.two_stage.pilot import field_flow as pff
from images_to_maps.dc2.two_stage.pilot import train_field_flow as ptrain

SUMMARIES = Path("/nfs/turbo/lsa-regier/scratch/twhit/two_stage_eval/npe_summaries")
TRAIN_TRACTS, VAL_TRACTS = [3632, 3826], [3833]
needs_summaries = pytest.mark.skipif(
    not SUMMARIES.exists(), reason="pilot summaries not available"
)


@pytest.fixture(scope="module")
def dm():
    d = FieldWindowDataModule(
        load_tract_maps(str(SUMMARIES), {"train": TRAIN_TRACTS, "val": VAL_TRACTS}),
        window=40,
        num_workers=0,
    )
    d.setup("fit")
    return d


@needs_summaries
def test_standardizer_matches_pilot(dm):
    s, k = [], []
    for t in TRAIN_TRACTS:
        d = np.load(SUMMARIES / f"tract_{t}.npz")
        tr = ptrain.in_codes(d["split"], ptrain.TRAIN_CODES)
        s.append(np.concatenate([d["mean"], d["log_sd"]], -1)[tr])
        k.append(d["truth"][..., 8:12][tr])
    ref = pff.Standardizer.fit(s, k)
    for name in ("center", "scale", "kappa_rms"):
        np.testing.assert_allclose(
            getattr(dm.standardizer, name), getattr(ref, name), rtol=1e-6
        )


@needs_summaries
def test_train_windows_match_pilot(dm):
    std = pff.Standardizer(
        dm.standardizer.center, dm.standardizer.scale, dm.standardizer.kappa_rms
    )
    rng = np.random.default_rng(0)
    for i, t in enumerate(TRAIN_TRACTS):
        tract = pff.load_tract(SUMMARIES / f"tract_{t}.npz", std, 40, "cpu")
        origins = [
            (int(a), int(b))
            for a, b in zip(rng.integers(-20, 88, 6), rng.integers(-20, 88, 6))
        ]
        c_ref, z_ref, split = pff.cut_windows(tract, origins, 40)
        m_ref = ptrain.in_codes(split, ptrain.TRAIN_CODES)
        for j, (r, c) in enumerate(origins):
            cond, z1, score = cut(dm.train_arrays[i], r, c, 40, 40)
            np.testing.assert_allclose(cond, c_ref[j].numpy(), atol=1e-6)
            np.testing.assert_allclose(z1, z_ref[j].numpy(), atol=1e-6)
            np.testing.assert_array_equal(score, m_ref[j].numpy())


@needs_summaries
def test_val_windows_match_pilot(dm):
    std = pff.Standardizer(
        dm.standardizer.center, dm.standardizer.scale, dm.standardizer.kappa_rms
    )
    tracts = [
        pff.load_tract(SUMMARIES / f"tract_{t}.npz", std, 40, "cpu") for t in VAL_TRACTS
    ]
    cond, z1, val, _, _ = ptrain.validation_set(tracts, 40, 1, "cpu", seed=0)
    v = dm.val_dataset
    assert v.cond.shape == cond.shape
    np.testing.assert_allclose(v.cond.numpy(), cond.numpy(), atol=1e-6)
    np.testing.assert_allclose(v.z1.numpy(), z1.numpy(), atol=1e-6)
    np.testing.assert_array_equal(v.score.numpy(), val.numpy())


def test_loss_and_network_identical_to_pilot():
    torch.manual_seed(0)
    module = FieldFlowModule(window=16, levels=2, base_c=16, dropout=0.0)
    for p in (
        module.net.out.parameters()
    ):  # the zero-initialized output layer would hide differences
        torch.nn.init.normal_(p, std=0.1)
    ref = pff.FieldVelocityNet(2, 16, 2, dropout=0.0)
    ref.load_state_dict(module.net.state_dict())
    cond = torch.randn(3, ff.N_COND, 16, 16)
    z1, score = torch.randn(3, ff.N_BINS, 16, 16), torch.rand(3, 16, 16) > 0.3
    t, z0 = torch.rand(3), torch.randn(3, ff.N_BINS, 16, 16)
    a = ff.flow_matching_loss(module.net, cond, z1, score, t=t, z0=z0)
    b = pff.flow_matching_loss(ref, cond, z1, score, t=t, z0=z0)
    assert torch.equal(a, b)


def test_lr_schedule_matches_pilot():
    module = FieldFlowModule(window=16, levels=0, base_c=8)

    class T:
        estimated_stepping_batches = 60000

    module._trainer = T()
    sched = module.configure_optimizers()["lr_scheduler"]["scheduler"]
    steps, lr, warm = 60000, 2e-4, 1000

    def lr_at(step):  # the pilot's schedule
        if step < warm:
            return lr * (step + 1) / warm
        frac = (step - warm) / max(1, steps - warm)
        return 1e-6 + 0.5 * (lr - 1e-6) * (1 + math.cos(math.pi * frac))

    for s in (0, 1, 500, 999, 1000, 17000, 59999):
        assert abs(sched.lr_lambdas[0](s) * lr - lr_at(s)) < 1e-12


def receptive_field(net, size=160):
    """Extent (tiles) of input positions that change the output at the centre."""
    for p in net.out.parameters():
        torch.nn.init.normal_(p, std=0.1)
    net.eval()
    x = torch.zeros(1, ff.N_BINS, size, size, requires_grad=True)
    cond = torch.zeros(1, ff.N_COND, size, size, requires_grad=True)
    out = net(x, cond, torch.tensor([0.5]))
    out[0, :, size // 2, size // 2].sum().backward()
    g = (x.grad.abs().sum((0, 1)) + cond.grad.abs().sum((0, 1))) > 0
    rows, cols = np.nonzero(g.numpy())
    return rows.max() - rows.min() + 1, cols.max() - cols.min() + 1


def test_receptive_field_covers_window():
    torch.manual_seed(0)
    net = ff.FieldVelocityNet(levels=4, base_c=8, blocks_per_level=2)
    rf = receptive_field(net)
    assert min(rf) >= 64, rf
    small = ff.FieldVelocityNet(levels=0, base_c=8, blocks_per_level=1)
    assert receptive_field(small) == (9, 9)  # the pilot's small arm


def test_region_masking():
    h, w = 20, 30
    region = np.full((h, w), TRAIN, np.int8)
    region[:, 10:20] = VAL
    region[:, 20:] = TEST
    rng = np.random.default_rng(1)
    m = FieldMap(
        "synthetic",
        rng.normal(size=(h, w, 24)).astype(np.float32),
        rng.normal(size=(h, w, 4)).astype(np.float32),
        region,
    )
    std = ff.Standardizer(np.zeros(24), np.ones(24), np.ones(4))
    cond, z1, score = phase_arrays(m, std, (TRAIN,), (TRAIN,), pad=5)
    inner = (slice(5, 25), slice(5, 35))
    vis = cond[(ff.N_SUMMARY, *inner)]
    assert vis[:, :10].all() and not vis[:, 10:].any()
    assert (
        cond[(slice(None), *inner)][:, :, 10:] == 0
    ).all()  # no val/test summaries in training
    assert (
        z1[(slice(None), *inner)][:, :, 10:] == 0
    ).all()  # no val/test truth in training
    assert score[inner][:, :10].all() and not score[inner][:, 10:].any()
    assert not cond[:, :5].any() and not score[:5].any()  # padding is invalid
    cond, z1, score = phase_arrays(m, std, (VAL, TEST), (VAL,), pad=5)
    vis = cond[(ff.N_SUMMARY, *inner)]
    assert (
        not vis[:, :10].any() and vis[:, 10:].all()
    )  # val and test summaries are data
    assert (z1[(slice(None), *inner)][:, :, :10] == 0).all()  # never train truth
    assert (z1[(slice(None), *inner)][:, :, 20:] == 0).all()  # never test truth
    assert (
        score[inner][:, 10:20].all()
        and not score[inner][:, :10].any()
        and not score[inner][:, 20:].any()
    )
    # a tile with NaN truth leaves every region
    m.kappa[3, 3] = np.nan
    m2 = FieldMap("nan", m.summaries, m.kappa, region)
    assert m2.region[3, 3] == -1


def test_prior_dropout_and_d4():
    h = w = 24
    region = np.zeros((h, w), np.int8)
    rng = np.random.default_rng(2)
    m = FieldMap(
        "s",
        rng.normal(size=(h, w, 24)).astype(np.float32),
        rng.normal(size=(h, w, 4)).astype(np.float32),
        region,
    )
    std = ff.Standardizer(np.zeros(24), np.ones(24), np.ones(4))
    arrays = [phase_arrays(m, std, (TRAIN,), (TRAIN,), pad=8)]
    centres = np.column_stack(
        [np.zeros(h * w, int), *np.nonzero(np.ones((h, w), bool))]
    )
    ds = TrainWindows(arrays, centres, 8, 8, prior_dropout=1.0, augment=True, seed=0)
    cond, z1, score = next(iter(ds))
    assert not cond[: ff.N_SUMMARY].any() and not cond[ff.N_SUMMARY + 1].any()
    assert torch.equal(
        cond[ff.N_SUMMARY].bool(), score
    )  # validity kept, matches the scored tiles
    ds = TrainWindows(arrays, centres, 8, 8, prior_dropout=0.0, augment=True, seed=0)
    for cond, z1, score in [next(iter(ds)) for _ in range(5)]:
        assert torch.equal(cond[ff.N_SUMMARY].bool(), score)
        assert (z1[:, ~score] == 0).all()  # truth only on scored tiles


def test_summary_rotation():
    from images_to_maps.dc2.mosaic import shear_to_grid
    from images_to_maps.dc2.two_stage.build_mosaic_summaries import rotate_summaries

    rng = np.random.default_rng(3)
    mean = rng.normal(size=(5, 12))
    var = rng.uniform(0.5, 2.0, size=(5, 12))
    psi = rng.uniform(-0.2, 0.2, size=5)
    m2, v2 = rotate_summaries(mean, var, psi)
    g1, g2 = shear_to_grid(mean[:, 0:4], mean[:, 4:8], psi[:, None])
    np.testing.assert_allclose(m2[:, 0:4], g1)
    np.testing.assert_allclose(m2[:, 4:8], g2)
    np.testing.assert_array_equal(m2[:, 8:], mean[:, 8:])  # convergence untouched
    np.testing.assert_array_equal(v2[:, 8:], var[:, 8:])
    # variances of independent Gaussian components after rotation, by Monte Carlo
    n = 400_000
    d1 = mean[0, 0] + np.sqrt(var[0, 0]) * rng.normal(size=n)
    d2 = mean[0, 4] + np.sqrt(var[0, 4]) * rng.normal(size=n)
    r1, r2 = shear_to_grid(d1, d2, psi[0])
    np.testing.assert_allclose([r1.var(), r2.var()], [v2[0, 0], v2[0, 4]], rtol=0.01)


def _three_region_map(seed=4):
    """Rows 0-15 test, 16-23 val, 24-31 train (a val strip between test and train)."""
    h, w = 32, 24
    region = np.full((h, w), TRAIN, np.int8)
    region[:16] = TEST
    region[16:24] = VAL
    rng = np.random.default_rng(seed)
    return FieldMap(
        "three",
        rng.normal(size=(h, w, 24)).astype(np.float32),
        rng.normal(size=(h, w, 4)).astype(np.float32),
        region,
    )


def test_val_visible():
    m = _three_region_map()
    # default: validation windows show val summaries only
    d = FieldWindowDataModule([m], window=16, num_workers=0)
    d.setup("fit")
    pad = 16
    inner = (slice(pad, pad + 32), slice(pad, pad + 24))
    valid = d.val_arrays[0][0][(ff.N_SUMMARY, *inner)].astype(bool)
    assert (valid == (m.region == VAL)).all()
    assert not d.val_arrays[0][0][(slice(0, ff.N_SUMMARY), *inner)][
        :, m.region == TEST
    ].any()
    # some validation windows reach into the test rows, which are invalid in every one
    c = d.val_dataset.cond
    assert c.shape[0] > 0 and (c[:, ff.N_SUMMARY] == 0).any()
    # the earlier behaviour: val and test summaries shown, only val scored
    d2 = FieldWindowDataModule(
        [m], window=16, num_workers=0, val_visible=["val", "test"]
    )
    d2.setup("fit")
    valid = d2.val_arrays[0][0][(ff.N_SUMMARY, *inner)].astype(bool)
    assert (valid == np.isin(m.region, (VAL, TEST))).all()
    assert torch.equal(d.val_dataset.score, d2.val_dataset.score)
    for bad in (["test"], ["train"], ["val", "train"]):
        with pytest.raises(ValueError):
            FieldWindowDataModule([m], window=16, num_workers=0, val_visible=bad)


def test_test_only_sampling_ignores_val():
    from images_to_maps.dc2.two_stage.sample_mosaic import conditioning

    m = _three_region_map()
    std = ff.Standardizer(np.zeros(24), np.ones(24), np.ones(4))
    cond, box = conditioning(m, std, ["test"])
    assert box == (0, 16, 0, 24) and cond[ff.N_SUMMARY].all()
    # the earlier behaviour: one box over val and test, both shown
    cond_vt, box_vt = conditioning(m, std, ["val", "test"])
    assert box_vt == (0, 24, 0, 24) and cond_vt[ff.N_SUMMARY].all()
    for bad in ([], ["train"], ["test", "test"]):
        with pytest.raises(ValueError):
            conditioning(m, std, bad)
    # changing the val (and train) summaries changes nothing in the test-only samples ...
    m2 = FieldMap("changed", m.summaries.copy(), m.kappa, m.region.copy())
    m2.summaries[16:] += 5.0
    cond2, _ = conditioning(m2, std, ["test"])
    assert np.array_equal(cond, cond2)
    torch.manual_seed(0)
    module = FieldFlowModule(window=16, levels=2, base_c=8, eval_weights="raw").eval()
    module.standardizer = std
    for p in (
        module.net.out.parameters()
    ):  # the output layer starts at zero: make it respond
        torch.nn.init.normal_(p, std=0.1)

    def draw(c):
        gen = torch.Generator().manual_seed(7)
        return module.sample(torch.from_numpy(c), 2, 2, gen, batch=2)

    assert torch.equal(draw(cond), draw(cond2))
    # ... while with val shown, the test tiles' samples depend on the val summaries
    cond2_vt, _ = conditioning(m2, std, ["val", "test"])
    assert not torch.equal(draw(cond_vt)[..., :16, :], draw(cond2_vt)[..., :16, :])
