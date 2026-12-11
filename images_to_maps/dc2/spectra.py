"""Flat-sky power spectra of tile maps, binned in multipole ell.

Used by the results notebooks to compare inferred and actual maps:
``crosscorrelation.ipynb`` (posterior means from NPE) and the flow-matching
results notebook (posterior samples), so both use identical definitions.

Maps are ``(ny, nx)`` tile grids (real, or complex for shear
``gamma_1 + i gamma_2``). Each map's window-weighted mean is removed and the
map is apodized with a Tukey window before the FFT; spectra are normalized
by the window's mean square.
"""

import numpy as np
from scipy.signal.windows import tukey

TILE_SLEN_ARCMIN = 0.853  # 256 pixels at 0.2 arcsec per pixel


def log_edges_with_min_width(
    ell_min: float, ell_max: float, n_bins: int, min_width: float
) -> np.ndarray:
    """``n_bins + 1`` bin edges from ``ell_min`` to ``ell_max``, log-spaced but no closer than ``min_width``.

    Each edge is the previous edge times a common ratio, or plus ``min_width``
    if that is larger; the ratio is chosen so that the last edge is ``ell_max``.
    """
    if not 0 < ell_min < ell_max or n_bins < 1 or min_width < 0:
        raise ValueError("need 0 < ell_min < ell_max, n_bins >= 1 and min_width >= 0")

    def last_edge(ratio):
        edge = ell_min
        for _ in range(n_bins):
            edge = max(edge * ratio, edge + min_width)
        return edge

    if last_edge(1.0) > ell_max:
        raise ValueError(
            f"{n_bins} bins at least {min_width:.1f} wide do not fit between "
            f"{ell_min:.1f} and {ell_max:.1f}"
        )
    # last_edge increases with the ratio; bisect for last_edge(ratio) = ell_max
    lo, hi = 1.0, (ell_max / ell_min) ** (1.0 / n_bins) + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if last_edge(mid) < ell_max else (lo, mid)
    ratio = 0.5 * (lo + hi)
    edges = [ell_min]
    for _ in range(n_bins):
        edges.append(max(edges[-1] * ratio, edges[-1] + min_width))
    edges[-1] = ell_max  # remove the bisection's last-digit rounding
    return np.array(edges)


# Bins of the two-stage mosaic notebooks and evaluate_mosaic (chosen 2026-12-11): 10 bins evenly
# spaced in log l from 253 (3 x the test rectangle's fundamental) to 7500 (below l ~ 8300, where the
# simulation's lensing maps run out of power). On the 300 x 243-tile test rectangle the bins hold
# 26 to 9862 Fourier modes.
MOSAIC_ELL_MIN, MOSAIC_ELL_MAX, MOSAIC_N_BINS, MOSAIC_MIN_MODES = 253.0, 7500.0, 10, 20


def mosaic_edges() -> np.ndarray:
    """The ``MOSAIC_N_BINS`` + 1 log-spaced edges from ``MOSAIC_ELL_MIN`` to ``MOSAIC_ELL_MAX``."""
    return np.logspace(
        np.log10(MOSAIC_ELL_MIN), np.log10(MOSAIC_ELL_MAX), MOSAIC_N_BINS + 1
    )


def adaptive_edges(
    ny: int,
    nx: int,
    min_modes: int = 20,
    min_ratio: float = 1.1,
    tile_slen_arcmin: float = TILE_SLEN_ARCMIN,
) -> np.ndarray:
    """Bin edges covering every Fourier mode from the lowest to the Nyquist multipole, as many bins as allowed.

    Bins are built upward from just below the lowest non-zero mode of the ``(ny, nx)`` grid. Each
    bin is the narrowest that (i) holds at least ``min_modes`` Fourier modes (counted on the full
    FFT grid, so a mode and its mirror image count as two), (ii) is at least one fundamental
    multipole wide (the spacing of the Fourier grid along the longer side) and (iii) has
    upper / lower edge at least ``min_ratio``. A last bin that cannot meet these before the
    Nyquist multipole is merged into the one below. Modes beyond the Nyquist multipole (the
    corners of the Fourier grid) are not used.
    """
    if min_modes < 1 or min_ratio <= 1:
        raise ValueError("need min_modes >= 1 and min_ratio > 1")
    slen = tile_slen_arcmin * np.pi / (180.0 * 60.0)
    kx = np.fft.fftfreq(nx, d=slen) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=slen) * 2 * np.pi
    nyquist = np.pi / slen
    fundamental = 2 * np.pi / (max(ny, nx) * slen)
    ell = np.sort(np.hypot(*np.meshgrid(kx, ky)).ravel())
    top = nyquist * (1 + 1e-9)  # the last bin includes modes at the Nyquist multipole
    ell = ell[(ell > 0) & (ell < top)]
    edges = [ell[0] * (1 - 1e-9)]
    while True:
        lo = edges[-1]
        hi = max(lo * min_ratio, lo + fundamental)
        if hi < top:  # widen to the min_modes-th mode above lo, if hi does not reach it
            first = np.searchsorted(ell, lo, side="left")
            if first + min_modes > ell.size:
                hi = top
            else:
                hi = max(hi, ell[first + min_modes - 1] * (1 + 1e-9))
        if hi >= top:
            n_last = ell.size - np.searchsorted(ell, lo, side="left")
            ok = (
                n_last >= min_modes
                and top - lo >= fundamental
                and top / lo >= min_ratio
            )
            if ok or len(edges) == 1:
                edges.append(top)
            else:
                edges[-1] = top  # merge into the bin below
            break
        edges.append(hi)
    return np.array(edges)


class TileSpectra:
    """Multipole bins and spectrum estimators for an ``(ny, nx)`` tile map.

    By default the bin edges are ``n_edges`` log-spaced values from 0.9 times
    the fundamental multipole to the Nyquist multipole (the bins of the paper's
    figures). Alternatively, pass ``ell_min``, ``ell_max`` and ``n_bins`` for
    ``n_bins`` log-spaced bins from ``ell_min`` to ``ell_max``, none narrower
    than ``min_width`` (default: the fundamental multipole, the spacing of the
    Fourier grid): where log spacing would give narrower bins, at low ell, the
    bins are ``min_width`` wide instead. Or pass the bin edges themselves as
    ``ell_edges`` (e.g. from ``adaptive_edges``). In every case, bins with fewer
    than ``min_modes_per_bin`` Fourier modes are dropped.
    """

    def __init__(
        self,
        ny: int,
        nx: int,
        tile_slen_arcmin: float = TILE_SLEN_ARCMIN,
        n_edges: int = 11,
        min_modes_per_bin: int = 10,
        ell_min: float | None = None,
        ell_max: float | None = None,
        n_bins: int | None = None,
        min_width: float | None = None,
        ell_edges: np.ndarray | None = None,
    ):
        self.ny, self.nx = ny, nx
        self.tile_slen_rad = tile_slen_arcmin * np.pi / (180.0 * 60.0)

        kx = np.fft.fftfreq(nx, d=self.tile_slen_rad) * 2 * np.pi
        ky = np.fft.fftfreq(ny, d=self.tile_slen_rad) * 2 * np.pi
        ellx, elly = np.meshgrid(kx, ky)
        ell_mag = np.sqrt(ellx**2 + elly**2)

        self.ell_fundamental = 2 * np.pi / (max(ny, nx) * self.tile_slen_rad)
        self.ell_nyquist = np.pi / self.tile_slen_rad

        custom = (ell_min, ell_max, n_bins)
        if ell_edges is not None:
            if any(v is not None for v in (*custom, min_width)):
                raise ValueError("pass ell_edges alone")
            self.ell_edges = np.asarray(ell_edges, dtype=float)
            if self.ell_edges.ndim != 1 or len(self.ell_edges) < 2:
                raise ValueError("ell_edges must hold at least two edges")
            if not (self.ell_edges[0] > 0 and np.all(np.diff(self.ell_edges) > 0)):
                raise ValueError("ell_edges must be positive and increasing")
        elif all(v is None for v in custom):
            if min_width is not None:
                raise ValueError("min_width needs ell_min, ell_max and n_bins")
            self.ell_edges = np.logspace(
                np.log10(self.ell_fundamental * 0.9),
                np.log10(self.ell_nyquist),
                n_edges,
            )
        elif any(v is None for v in custom):
            raise ValueError("pass all of ell_min, ell_max and n_bins, or none")
        else:
            self.ell_edges = log_edges_with_min_width(
                ell_min,
                ell_max,
                n_bins,
                self.ell_fundamental if min_width is None else min_width,
            )
        self.min_modes_per_bin = min_modes_per_bin
        self.ell_masks_all = [
            (ell_mag >= self.ell_edges[i]) & (ell_mag < self.ell_edges[i + 1])
            for i in range(len(self.ell_edges) - 1)
        ]
        self.mode_counts = np.array([int(m.sum()) for m in self.ell_masks_all])
        self.keep_mask = self.mode_counts >= min_modes_per_bin

        self.ell_centers_all = np.sqrt(self.ell_edges[:-1] * self.ell_edges[1:])
        self.ell_centers = self.ell_centers_all[self.keep_mask]
        self.ell_xlim = (0.85 * self.ell_centers[0], 1.2 * self.ell_centers[-1])

    def radial_bin(self, p_2d: np.ndarray) -> np.ndarray:
        """Mean of a 2D Fourier-space array in each kept multipole bin."""
        c = np.zeros(len(self.ell_centers_all))
        for k, m in enumerate(self.ell_masks_all):
            if m.any():
                c[k] = p_2d[m].mean()
        return c[self.keep_mask]

    def tukey_window(self, alpha: float) -> np.ndarray:
        """2D Tukey window; ``alpha`` is the tapered fraction along each axis."""
        return np.outer(tukey(self.ny, alpha), tukey(self.nx, alpha))

    @staticmethod
    def tapered_fft(m: np.ndarray, w: np.ndarray) -> np.ndarray:
        """2D FFT of a (real or complex) map after removing its window-weighted mean and applying the window."""
        return np.fft.fft2(w * (m - np.sum(w * m) / np.sum(w)))

    def binned_cross_spectrum(
        self, fft_a: np.ndarray, fft_b: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """Binned flat-sky cross-spectrum C_ab(ell) in steradians, normalized by the window's mean square."""
        return (
            self.radial_bin(np.real(np.conj(fft_a) * fft_b))
            * self.tile_slen_rad**2
            / (self.ny * self.nx * np.mean(w**2))
        )

    def cross_correlation(
        self, fft_t: np.ndarray, fft_p: np.ndarray, w: np.ndarray
    ) -> np.ndarray:
        """r(ell) = C_tp / sqrt(C_tt C_pp)."""
        c_tp = self.binned_cross_spectrum(fft_t, fft_p, w)
        return c_tp / np.sqrt(
            self.binned_cross_spectrum(fft_t, fft_t, w)
            * self.binned_cross_spectrum(fft_p, fft_p, w)
        )
