"""Tests of the large-scale training options (2026-12-17): the multiscale loss (``loss_scales``),
shifted training times (``t_shift``), the validation multiscale loss (``val/loss_ms``) and
``EarlyStoppingAll``. The defaults must reproduce the earlier loss exactly."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from images_to_maps.dc2.two_stage import field_flow as ff
from images_to_maps.dc2.two_stage.module import EarlyStoppingAll, FieldFlowModule

N = ff.N_BINS


def _old_loss(net, cond, z1, score_mask, generator=None, t=None, z0=None):
    """flow_matching_loss as it was before 2026-12-17 (copied verbatim)."""
    b = z1.shape[0]
    if t is None:
        t = torch.rand(b, device=z1.device, generator=generator)
    if z0 is None:
        z0 = torch.randn(z1.shape, device=z1.device, generator=generator)
    valid = cond[:, ff.N_SUMMARY : ff.N_SUMMARY + 1]
    zt = ((1 - t.view(b, 1, 1, 1)) * z0 + t.view(b, 1, 1, 1) * z1) * valid
    pred = net(zt, cond, t)
    m = score_mask[:, None].to(pred.dtype)
    return (((pred - (z1 - z0)) ** 2) * m).sum() / (m.sum() * ff.N_BINS).clamp_min(1.0)


def _net(seed=0, size=16):
    torch.manual_seed(seed)
    net = ff.FieldVelocityNet(2, 8, 1, dropout=0.0)
    for p in (
        net.out.parameters()
    ):  # the zero-initialized output layer would hide differences
        nn.init.normal_(p, std=0.1)
    return net


def _batch(b=3, size=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    cond = torch.randn(b, ff.N_COND, size, size, generator=g)
    cond[:, ff.N_SUMMARY] = (torch.rand(b, size, size, generator=g) > 0.1).float()
    z1 = torch.randn(b, N, size, size, generator=g)
    score = torch.rand(b, size, size, generator=g) > 0.3
    score[0, :8, :8] = False  # an empty 8 x 8 block
    return cond, z1, score


def test_default_loss_unchanged():
    net, (cond, z1, score) = _net(), _batch()
    for seed in (0, 5):
        a = ff.flow_matching_loss(
            net, cond, z1, score, torch.Generator().manual_seed(seed)
        )
        b = _old_loss(net, cond, z1, score, torch.Generator().manual_seed(seed))
        assert torch.equal(a, b)
    t, z0 = torch.rand(3), torch.randn(3, N, 16, 16)
    assert torch.equal(
        ff.flow_matching_loss(net, cond, z1, score, t=t, z0=z0),
        _old_loss(net, cond, z1, score, t=t, z0=z0),
    )
    # explicit defaults are the same as omitted ones
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    assert torch.equal(
        ff.flow_matching_loss(net, cond, z1, score, g1, scales=(), t_shift=1.0),
        _old_loss(net, cond, z1, score, g2),
    )


def _block_ref(err, m, s):
    """Direct loops: s^2 x (sum over blocks, bins of w * mean^2) / (N * sum over blocks of w)."""
    b, c, h, w = err.shape
    num = den = 0.0
    for i in range(b):
        for r in range(0, h, s):
            for q in range(0, w, s):
                mm = m[i, 0, r : r + s, q : q + s]
                cnt = mm.sum()
                frac = cnt / (s * s)
                den += c * frac
                if cnt == 0:
                    continue
                for k in range(c):
                    mean = (err[i, k, r : r + s, q : q + s] * mm).sum() / cnt
                    num += s * s * frac * mean**2
    return num, den


def test_block_sums_match_loops():
    rng = np.random.default_rng(0)
    err = rng.normal(size=(2, N, 16, 16))
    m = (rng.random((2, 1, 16, 16)) > 0.4).astype(float)
    m[1, :, 8:, 8:] = 0  # an empty 8 x 8 block
    m[0, :, :4, :4] = 1  # a full 4 x 4 block
    scales = (1, 2, 4, 8, 16)
    got = ff.block_sums(torch.from_numpy(err), torch.from_numpy(m), scales)
    for s, (num, den) in zip(scales, got):
        rn, rd = _block_ref(err, m, s)
        assert np.isclose(num.item(), rn, rtol=1e-12) and np.isclose(
            den.item(), rd, rtol=1e-12
        )
    ms = ff.multiscale_loss(torch.from_numpy(err), torch.from_numpy(m), scales)
    ref = np.mean([rn / rd for rn, rd in (_block_ref(err, m, s) for s in scales)])
    assert np.isclose(ms.item(), ref, rtol=1e-12)


def test_scale_one_is_tile_loss_and_white_noise_scaling():
    rng = np.random.default_rng(1)
    err = torch.from_numpy(rng.normal(size=(2, N, 16, 16)))
    m = torch.from_numpy((rng.random((2, 1, 16, 16)) > 0.3).astype(float))
    ((num, den),) = ff.block_sums(err, m, (1,))
    assert torch.isclose(num / den, ff.tile_loss(err, m), rtol=1e-12)
    assert torch.isclose(
        ff.multiscale_loss(err, m, (1,)), ff.tile_loss(err, m), rtol=1e-12
    )
    # white error on full blocks: every scale term is about the per-tile variance (the s^2 factor)
    big = torch.from_numpy(
        rng.normal(size=(400, N, 64, 64))
    )  # 1600 window means: SD ~0.035
    full = torch.ones(400, 1, 64, 64, dtype=big.dtype)
    terms = [n / d for n, d in ff.block_sums(big, full, (1, 4, 16, 64))]
    assert all(abs(x.item() - 1) < 0.1 for x in terms), [x.item() for x in terms]


def test_block_size_must_divide_window():
    err, m = torch.zeros(1, N, 16, 16), torch.ones(1, 1, 16, 16)
    for s in (3, 32, 0):
        with pytest.raises(ValueError):
            ff.block_sums(err, m, (s,))


class _RecordTime(nn.Module):
    def __init__(self):
        super().__init__()
        self.t = None

    def forward(self, zt, cond, t):
        self.t = t.clone()
        return torch.zeros_like(zt)


def test_time_shift():
    u = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    assert torch.equal(ff.shift_time(u, 1.0), u)
    s3 = ff.shift_time(u, 3.0)
    assert s3[0] == 0 and s3[-1] == 1 and torch.isclose(s3[2], torch.tensor(0.25))
    assert (s3[1:] > s3[:-1]).all() and (s3[1:-1] < u[1:-1]).all()
    # the same uniform draws, then shifted; given t is never shifted (validation)
    cond, z1, score = _batch()
    rec = _RecordTime()
    ff.velocity_error(rec, cond, z1, score, torch.Generator().manual_seed(9))
    t_uniform = rec.t
    ff.velocity_error(
        rec, cond, z1, score, torch.Generator().manual_seed(9), t_shift=3.0
    )
    assert torch.allclose(rec.t, ff.shift_time(t_uniform, 3.0))
    t = torch.full((3,), 0.6)
    ff.velocity_error(rec, cond, z1, score, t=t, t_shift=3.0)
    assert torch.equal(rec.t, t)
    # 75% of shifted training times fall below 0.5
    frac = (
        ff.shift_time(
            torch.rand(200000, generator=torch.Generator().manual_seed(0)), 3.0
        )
        < 0.5
    )
    assert (
        abs(frac.float().mean().item() - 0.75) < 0.01
    )  # P(u / (u + 3(1-u)) < 1/2) = P(u < 3/4)


def _module(**kw):
    torch.manual_seed(0)
    m = FieldFlowModule(window=16, levels=2, base_c=8, eval_weights="raw", **kw)
    for p in m.net.out.parameters():
        nn.init.normal_(p, std=0.1)
    m.ema.load_state_dict(m.net.state_dict())
    return m


def test_module_settings_and_defaults():
    m = _module()
    assert m.hparams.loss_scales == [] and m.hparams.t_shift == 1.0
    assert m.hparams.val_scales == [1, 4, 16, 64]
    m = _module(loss_scales=(1, 4), t_shift=3, val_scales=[1, 16])
    assert m.hparams.loss_scales == [1, 4] and m.hparams.t_shift == 3.0
    assert isinstance(m.hparams.t_shift, float) and m.hparams.val_scales == [1, 16]
    for bad in (dict(t_shift=0.0), dict(val_scales=[])):
        with pytest.raises(ValueError):
            _module(**bad)


def test_training_step_uses_settings():
    cond, z1, score = _batch()
    for kw in (dict(), dict(loss_scales=[1, 4, 16], t_shift=3.0)):
        m = _module(**kw)
        m.log = lambda *a, **k: None
        m.optimizers = lambda: SimpleNamespace(param_groups=[{"lr": 0.0}])
        torch.manual_seed(11)
        got = m.training_step((cond, z1, score), 0)
        torch.manual_seed(11)
        ref = ff.flow_matching_loss(
            m.net,
            cond,
            z1,
            score,
            scales=tuple(kw.get("loss_scales", ())),
            t_shift=kw.get("t_shift", 1.0),
        )
        assert torch.equal(got, ref)
    # the default step is the old loss
    m = _module()
    m.log = lambda *a, **k: None
    m.optimizers = lambda: SimpleNamespace(param_groups=[{"lr": 0.0}])
    torch.manual_seed(11)
    got = m.training_step((cond, z1, score), 0)
    torch.manual_seed(11)
    assert torch.equal(got, _old_loss(m.net, cond, z1, score))


def test_validation_logs():
    batches = []
    for seed in (1, 2):
        cond, z1, score = _batch(seed=seed)
        g = torch.Generator().manual_seed(seed)
        batches.append(
            (
                cond,
                z1,
                score,
                torch.rand(3, generator=g),
                torch.randn(3, N, 16, 16, generator=g),
            )
        )
    for scales in ([1], [1, 4, 16]):
        m = _module(val_scales=scales).eval()
        logged = {}
        m.log = lambda name, value, **k: logged.__setitem__(name, float(value))
        m.on_validation_epoch_start()
        with torch.no_grad():
            for i, b in enumerate(batches):
                m.validation_step(b, i)
        m.on_validation_epoch_end()
        # val/loss as before: the old loss weighted by scored tiles
        with torch.no_grad():
            old = [
                (_old_loss(m.net, *b[:3], t=b[3], z0=b[4]).item(), b[2].sum().item())
                for b in batches
            ]
        ref = sum(loss * w for loss, w in old) / sum(w for _, w in old)
        assert np.isclose(logged["val/loss"], ref, rtol=1e-6)
        assert logged["val/loss"] == logged["val/loss_raw"] == logged["val/loss_ema"]
        # val/loss_ms: per scale, pooled sums over batches, then the mean over scales
        with torch.no_grad():
            sums = [
                ff.block_sums(
                    *ff.velocity_error(m.net, *b[:3], t=b[3], z0=b[4]), scales
                )
                for b in batches
            ]
        per = [
            sum(s[j][0].item() for s in sums) / sum(s[j][1].item() for s in sums)
            for j in range(len(scales))
        ]
        assert np.isclose(logged["val/loss_ms"], np.mean(per), rtol=1e-6)
        assert (
            logged["val/loss_ms"]
            == logged["val/loss_ms_raw"]
            == logged["val/loss_ms_ema"]
        )
        assert np.allclose(
            [logged[f"val/loss_ms_s{s}"] for s in scales], per, rtol=1e-6
        )
        if scales == [1]:
            assert np.isclose(logged["val/loss_ms"], logged["val/loss"], rtol=1e-6)


def _run_stopper(seqs, patience):
    """Feed per-epoch metrics to EarlyStoppingAll; return the epoch it stops at (or None)."""
    cb = EarlyStoppingAll(list(seqs), patience=patience)
    tr = SimpleNamespace(
        sanity_checking=True,
        callback_metrics={k: torch.tensor(0.0) for k in seqs},
        should_stop=False,
        current_epoch=0,
    )
    cb.on_validation_end(tr, None)  # the sanity check is ignored
    assert cb.best == {} and cb.wait_count == 0
    tr.sanity_checking = False
    for e in range(len(next(iter(seqs.values())))):
        tr.current_epoch = e
        tr.callback_metrics = {k: torch.tensor(v[e]) for k, v in seqs.items()}
        cb.on_validation_end(tr, None)
        if tr.should_stop:
            return e, cb
    return None, cb


def test_early_stopping_all():
    # one monitor: stops `patience` epochs after the last strict improvement (as EarlyStopping)
    e, _ = _run_stopper({"a": [5, 4, 3, 3, 4, 5, 6, 7]}, patience=3)
    assert e == 5
    # two monitors: keeps going while either improves
    a = [5, 4, 3, 4, 5, 6, 7, 8, 9, 9, 9]
    b = [5, 5, 5, 4, 3, 2, 3, 4, 5, 6, 7]
    e, cb = _run_stopper({"a": a, "b": b}, patience=3)
    assert e == 8 and cb.best == {"a": 3.0, "b": 2.0} and cb.stopped_epoch == 8
    # never stops while improving; state round-trips
    e, cb = _run_stopper({"a": [5, 4, 3, 2, 1]}, patience=2)
    assert e is None
    cb2 = EarlyStoppingAll(["a"], patience=2)
    cb2.load_state_dict(cb.state_dict())
    assert cb2.best == cb.best and cb2.wait_count == cb.wait_count
    with pytest.raises(KeyError):  # a monitor that was not logged
        EarlyStoppingAll(["x"]).on_validation_end(
            SimpleNamespace(sanity_checking=False, callback_metrics={}), None
        )
    for bad in (dict(monitors=[]), dict(monitors=["a"], mode="up")):
        with pytest.raises(ValueError):
            EarlyStoppingAll(**bad)


CKPT = Path(
    "images_to_maps/results/dc2/two_stage/field_flow/mosaic102g_w64_l4_b64/checkpoints/best_epoch011.ckpt"
)


@pytest.mark.skipif(not CKPT.exists(), reason="no 102g checkpoint here")
def test_old_checkpoint_loads_with_defaults():
    m = FieldFlowModule.load_from_checkpoint(CKPT, map_location="cpu")
    assert m.hparams.loss_scales == [] and m.hparams.t_shift == 1.0
    assert m.hparams.val_scales == [1, 4, 16, 64] and m.standardizer is not None
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)["state_dict"]
    assert all(torch.equal(v, sd[k]) for k, v in m.state_dict().items())
