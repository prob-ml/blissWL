"""Checks for the bad-tile rules (``build_bad_tiles``) on synthetic inputs.

Run from the repo root: ``python -m pytest images_to_maps/dc2/two_stage/test_bad_tiles.py``.
"""

import numpy as np
import pytest

from images_to_maps.dc2.two_stage.build_bad_tiles import (
    blank_flags,
    native_flags,
    noise_flags,
)


def crops(flag):
    """(27, 27) bool from (108, 108) tile flags; checks flags are whole crop interiors."""
    crop = flag.reshape(27, 4, 27, 4).any(axis=(1, 3))
    assert (np.repeat(np.repeat(crop, 4, 0), 4, 1) == flag).all()
    return crop


def test_noise_flags():
    rng = np.random.default_rng(0)
    base = np.array([0.08, 0.03, 0.035, 0.064, 0.16, 0.27])
    noise = {t: base * rng.uniform(0.9, 1.1, (27, 27, 6)) for t in (1, 2)}
    noise[1][3, 4, 2] = np.nan  # unreadable
    noise[1][5, 6, 0] *= 1.6  # shallow in one band
    noise[1][7, 8, 5] = 0.0  # a flat band
    noise[2][26, 0] *= 5.0  # shallow in every band
    flags, median = noise_flags(noise, 0.3)
    np.testing.assert_allclose(median, base, rtol=0.02)
    assert sorted(zip(*np.nonzero(crops(flags[1])))) == [(3, 4), (5, 6), (7, 8)]
    assert sorted(zip(*np.nonzero(crops(flags[2])))) == [(26, 0)]
    # crop (r, c) covers native tiles [4r, 4r + 4) x [4c, 4c + 4)
    assert flags[2][104:108, 0:4].all() and flags[2].sum() == 16
    # nothing is flagged within the tolerance
    quiet = {t: base * rng.uniform(0.8, 1.2, (27, 27, 6)) for t in (1, 2)}
    assert not any(f.any() for f in noise_flags(quiet, 0.3)[0].values())
    with pytest.raises(ValueError, match="crop noise of shape"):
        noise_flags({1: np.ones((26, 27, 6))}, 0.3)


def test_sd_flags():
    rng = np.random.default_rng(1)
    native = {
        t: {"log_sd": np.log(rng.uniform(0.9, 1.1, (108, 108, 12))).astype(np.float32)}
        for t in (1, 2)
    }
    native[2]["log_sd"][41, 86, 7] = np.log(
        50.0
    )  # one channel of one tile, crop (10, 21)
    flags, median = native_flags(native, 20)
    np.testing.assert_allclose(median, 1.0, rtol=0.02)
    assert not flags[1].any()
    assert sorted(zip(*np.nonzero(crops(flags[2])))) == [(10, 21)]


def test_blank_flags():
    rng = np.random.default_rng(2)
    base = np.array([0.08, 0.03, 0.035, 0.064, 0.16, 0.27])
    image = {t: base * rng.uniform(0.9, 1.1, (27, 27, 6)) for t in (1, 2)}
    interior = {t: n * rng.uniform(0.9, 1.1, n.shape) for t, n in image.items()}
    image[1][2, 3, 4] = 0.0  # a flat band over the whole image
    interior[1][4, 5, 0] = 0.01 * base[0]  # a flat band in the interior only
    image[2][6, 7] *= 5.0  # shallow in every band: kept
    image[2][8, 9, 1] *= 0.6  # low, but above the fraction: kept
    interior[2][10, 11, 2] = np.nan  # unreadable
    flags, median = blank_flags(image, interior, 0.5)
    np.testing.assert_allclose(median, base, rtol=0.02)
    assert sorted(zip(*np.nonzero(crops(flags[1])))) == [(2, 3), (4, 5)]
    assert sorted(zip(*np.nonzero(crops(flags[2])))) == [(10, 11)]
    with pytest.raises(ValueError, match="crop noise of shape"):
        blank_flags({1: np.ones((27, 27, 6))}, {1: np.ones((27, 27, 5))}, 0.5)
