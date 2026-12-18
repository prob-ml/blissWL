import numpy as np
import pytest

from images_to_maps.dc2.correlation import TileCorrelation, theta_edges_from_ell
from images_to_maps.dc2.spectra import TILE_SLEN_ARCMIN as T


def _brute(a, b, edges):
    ny, nx = a.shape
    nb = len(edges) - 1
    num, cnt = np.zeros(nb), np.zeros(nb)
    for y0 in range(ny):
        for x0 in range(nx):
            for y1 in range(ny):
                for x1 in range(nx):
                    k = np.digitize(np.hypot(y1 - y0, x1 - x0) * T, edges) - 1
                    if 0 <= k < nb:
                        num[k] += a[y0, x0] * b[y1, x1]
                        cnt[k] += 1
    return num / cnt, cnt


@pytest.mark.parametrize("shape", [(9, 7), (12, 5)])
def test_matches_brute_force_pair_sum(shape):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(2, *shape)) + 0.3
    edges = np.array([0.5, 1.7, 3.3, 6.2]) * T  # no tile separation falls on an edge
    tc = TileCorrelation(*shape, edges)
    ref, cnt = _brute(a - a.mean(), b - b.mean(), edges)
    xi = tc.binned(tc.fft(a), tc.fft(b))
    np.testing.assert_allclose(tc.pairs, cnt)
    np.testing.assert_allclose(xi, ref, atol=1e-14)
    np.testing.assert_allclose(
        xi, tc.binned(tc.fft(b), tc.fft(a)), atol=1e-14
    )  # symmetric in a, b


def test_constant_map_has_zero_correlation_and_bad_input_raises():
    tc = TileCorrelation(20, 20, [1.0, 3.0, 9.0])
    f = tc.fft(np.full((20, 20), 0.7))
    np.testing.assert_allclose(tc.binned(f, f), 0, atol=1e-14)
    with pytest.raises(ValueError):
        tc.fft(np.zeros((20, 19)))
    with pytest.raises(ValueError):
        TileCorrelation(20, 20, [3.0, 1.0])
    with pytest.raises(ValueError):
        TileCorrelation(4, 4, [100.0, 200.0])  # no pairs that far apart


def test_theta_edges_from_ell():
    np.testing.assert_allclose(
        theta_edges_from_ell([7500.0, 253.0]), [10800 / 7500, 10800 / 253]
    )
