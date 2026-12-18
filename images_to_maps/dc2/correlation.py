"""Real-space two-point correlation functions of tile maps.

``TileCorrelation`` measures xi_ab(theta) between two maps on the same rectangular tile grid, binned in the separation
theta between tile centres. Each map's mean is removed first, as ``spectra.TileSpectra`` does before its FFT. The maps
are zero-padded to twice their size so the FFT gives every pair product without wrap-around:

    xi_ab(bin) = sum over offsets d in the bin of sum_x a(x) b(x + d)  /  number of tile pairs at those offsets.

Offsets d and -d fall in the same bin, so xi_ab = xi_ba. ``theta_edges_from_ell`` maps multipole bin edges to
separation bin edges with theta = pi / ell, so each separation bin covers about the scales of one multipole bin.
"""

import numpy as np

from images_to_maps.dc2.spectra import TILE_SLEN_ARCMIN

ARCMIN_PER_RADIAN = 180.0 * 60.0 / np.pi


def theta_edges_from_ell(ell_edges) -> np.ndarray:
    """Separation bin edges (arcmin, increasing) for multipole bin edges, theta = pi / ell."""
    return np.sort(np.pi / np.asarray(ell_edges, dtype=float) * ARCMIN_PER_RADIAN)


class TileCorrelation:
    def __init__(
        self, ny: int, nx: int, theta_edges, tile_slen_arcmin: float = TILE_SLEN_ARCMIN
    ):
        self.ny, self.nx, self.shape = ny, nx, (2 * ny, 2 * nx)
        self.theta_edges = np.asarray(theta_edges, dtype=float)
        if (
            self.theta_edges.ndim != 1
            or len(self.theta_edges) < 2
            or not np.all(np.diff(self.theta_edges) > 0)
        ):
            raise ValueError("theta_edges must hold at least two increasing edges")
        dy = np.fft.fftfreq(2 * ny, 1 / (2 * ny))  # integer offsets 0..ny-1, -ny..-1
        dx = np.fft.fftfreq(2 * nx, 1 / (2 * nx))
        theta = np.hypot(*np.meshgrid(dy, dx, indexing="ij")) * tile_slen_arcmin
        npairs = (
            np.clip(ny - np.abs(dy), 0, None)[:, None]
            * np.clip(nx - np.abs(dx), 0, None)[None, :]
        )
        nb = len(self.theta_edges) - 1
        idx = np.digitize(theta, self.theta_edges) - 1
        ok = (idx >= 0) & (idx < nb) & (npairs > 0)
        self._idx = np.where(
            ok, idx, nb
        ).ravel()  # out-of-range offsets go to an overflow bin, dropped
        self._nb = nb
        self.pairs = np.bincount(self._idx, npairs.ravel(), nb + 1)[:nb]
        if not (self.pairs > 0).all():
            raise ValueError("a separation bin holds no tile pairs")
        self.theta_centers = (
            np.bincount(self._idx, (npairs * theta).ravel(), nb + 1)[:nb] / self.pairs
        )  # pair-weighted

    def fft(self, m: np.ndarray) -> np.ndarray:
        """Zero-padded FFT of a (ny, nx) map after removing its mean."""
        if m.shape != (self.ny, self.nx):
            raise ValueError(f"map shape {m.shape} != {(self.ny, self.nx)}")
        return np.fft.rfft2(m - m.mean(), s=self.shape)

    def binned(self, fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
        """Binned xi_ab(theta) from two padded FFTs (``fft``)."""
        c = np.fft.irfft2(
            np.conj(fa) * fb, s=self.shape
        )  # sum_x a(x) b(x + d) at every offset d
        return np.bincount(self._idx, c.ravel(), self._nb + 1)[: self._nb] / self.pairs
