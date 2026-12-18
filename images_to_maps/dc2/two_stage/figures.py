"""Map figures on the DC2 mosaic with sky-coordinate (RA/Dec) axes, shared by the results notebooks.

The mosaic is one ZEA projection, so its rows and columns are not lines of constant Dec and RA
(north is tilted by up to ~6 deg at the ends of the strip). Panels are drawn with astropy's
``WCSAxes`` from ``MosaicGrid.window_wcs``: tick labels are true RA/Dec and a faint coordinate
grid shows the tilt. Layouts follow ``posteriormeanmaps.ipynb`` / ``flowmatching.ipynb``: one
row per redshift bin; actual map, posterior mean and three posterior samples; a colour scale per
row spanning the [0.01, 0.99] quantiles of the actual map(s), zero at the neutral midpoint.
"""

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D

from images_to_maps.dc2.utils import save_figure

COLORBAR_QUANTILES = (0.01, 0.99)


def same_slope_cmap(vmin, vmax, base="coolwarm"):
    """Truncate a diverging colormap so zero keeps its neutral midpoint and both sides have the same slope."""
    if not vmin < 0 < vmax:
        raise ValueError(f"need vmin < 0 < vmax, got {vmin}, {vmax}")
    half = max(-vmin, vmax)
    colors = plt.get_cmap(base)(
        np.linspace(0.5 + 0.5 * vmin / half, 0.5 + 0.5 * vmax / half, 256)
    )
    cmap = LinearSegmentedColormap.from_list(f"{base}_same_slope", colors)
    cmap.set_bad("white")
    return cmap


def style_sky_axes(
    ax,
    labels: bool,
    spacing_deg=(1.0, 1.0),
    ticklabelsize=8,
    axislabelsize=10,
    grid=True,
):
    """RA/Dec ticks on the bottom/left edges only; labels on request; a faint coordinate grid."""
    ra, dec = ax.coords
    for coord, spacing, pos in ((ra, spacing_deg[0], "b"), (dec, spacing_deg[1], "l")):
        coord.set_ticks(spacing=spacing * u.deg)
        coord.set_ticks_position(pos)
        coord.set_ticklabel_position(pos)
        coord.set_axislabel_position(pos)
        coord.set_major_formatter("d" if float(spacing).is_integer() else "d.d")
        coord.set_ticklabel(size=ticklabelsize)
        coord.set_ticklabel_visible(labels)
        coord.set_ticks_visible(labels)
    ra.set_axislabel("RA" if labels else " ", size=axislabelsize, minpad=0.4)
    dec.set_axislabel("DEC" if labels else " ", size=axislabelsize, minpad=0.9)
    if grid:
        ax.coords.grid(color="black", alpha=0.3, linewidth=0.4, linestyle=":")


def _row_labels(ax, bin_labels, fontsize, label_x):
    for b, label in enumerate(bin_labels):
        ax[b, 0].text(
            label_x,
            0.5,
            label,
            transform=ax[b, 0].transAxes,
            fontsize=fontsize,
            ha="center",
            va="center",
            clip_on=False,
        )
    ax[0, 0].annotate(
        "Redshift",
        xy=(label_x, 1),
        xycoords="axes fraction",
        xytext=(0, 10),
        textcoords="offset points",
        fontsize=fontsize,
        ha="center",
        va="baseline",
    )


def _colorbars(fig, ax, handles, ranges, xoffset, width, ticklabelsize, zero_tick=True):
    for b, (handle, (lo, hi)) in enumerate(zip(handles, ranges)):
        pos = ax[b, -1].get_position()
        cax = fig.add_axes([pos.x1 + xoffset, pos.y0, width, pos.height])
        cbar = fig.colorbar(handle, cax=cax)
        ticks = [lo, 0, hi] if zero_tick else [lo, hi]
        cbar.set_ticks(ticks)
        cbar.ax.set_yticklabels([f"{v:.3f}" if v != 0 else "0" for v in ticks])
        cax.tick_params(labelsize=ticklabelsize)


def plot_maps_with_samples(
    true,
    mean,
    samples,
    wcs,
    bin_labels,
    symbol,
    outpath,
    *,
    range_maps=None,
    header="Posterior samples",
    figsize=(8.5, 7.6),
    spacing_deg=(1.0, 1.0),
    label_x=-0.95,
    margins=None,
    dpi=400,
):
    """Actual map, posterior mean and three posterior samples per redshift bin (layout of Figure 3).

    ``true``, ``mean`` (ny, nx, n_bins) and ``samples`` (>= 3, ny, nx, n_bins); NaN tiles are
    white. Each row's colour range spans ``COLORBAR_QUANTILES`` of ``range_maps`` (default: the
    actual map) for that bin.
    """
    n_bins = true.shape[-1]
    range_maps = [true] if range_maps is None else range_maps
    fig, ax = plt.subplots(n_bins, 5, figsize=figsize, subplot_kw=dict(projection=wcs))
    fontsize, axislabelsize, ticklabelsize = 12, 10, 8
    handles, ranges = [], []
    for b in range(n_bins):
        lo, hi = np.nanquantile(
            np.stack([m[..., b] for m in range_maps]), COLORBAR_QUANTILES
        )
        ranges.append((lo, hi))
        cmap = same_slope_cmap(lo, hi)
        for j, m in enumerate([true, mean, *samples[:3]]):
            handle = ax[b, j].imshow(
                m[..., b],
                origin="lower",
                interpolation="none",
                vmin=lo,
                vmax=hi,
                cmap=cmap,
            )
            style_sky_axes(
                ax[b, j],
                labels=(b == 0 and j == 0),
                spacing_deg=spacing_deg,
                ticklabelsize=ticklabelsize,
                axislabelsize=axislabelsize,
            )
        handles.append(handle)
    ax[0, 0].set_title(rf"Actual ${symbol}$", fontsize=fontsize, pad=10)
    ax[0, 1].set_title("Posterior mean", fontsize=fontsize, pad=10)
    _row_labels(ax, bin_labels, fontsize, label_x)
    fig.subplots_adjust(
        **(
            margins
            or dict(
                left=0.188, right=0.939, top=0.90, bottom=0.05, wspace=0.14, hspace=0.3
            )
        )
    )
    _colorbars(fig, ax, handles, ranges, 0.035, 0.009, ticklabelsize)
    pos_left, pos_right, pos_top = (
        a.get_position() for a in (ax[0, 2], ax[0, 4], ax[0, 0])
    )
    x_center, y_header = (pos_left.x0 + pos_right.x1) / 2, pos_top.y1 + 0.0275
    text = fig.text(
        x_center, y_header, header, ha="center", va="center", fontsize=fontsize
    )
    fig.canvas.draw()
    half = (
        text.get_window_extent().transformed(fig.transFigure.inverted()).width / 2
        + 0.008
    )
    for xa, xb in ((pos_left.x0, x_center - half), (x_center + half, pos_right.x1)):
        if xb > xa:
            fig.add_artist(
                Line2D(
                    [xa, xb],
                    [y_header, y_header],
                    transform=fig.transFigure,
                    color="black",
                    linewidth=0.8,
                )
            )
    save_figure(
        fig, outpath, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0
    )
    return fig


def plot_column_maps(
    columns,
    wcs,
    bin_labels,
    outpath,
    *,
    kinds=None,
    figsize=(6.16, 7.6),
    spacing_deg=(1.0, 1.0),
    label_x=-0.95,
    margins=None,
    cbar=(0.049, 0.013),
    dpi=400,
    sd_quantiles=(0.001, 0.999),
):
    """One column per (title, map (ny, nx, n_bins)); a shared colour scale per row.

    ``kinds`` is "sd" (sequential scale over all columns; the SD figure, Figure A3) or "signed"
    (diverging scale from the first column's quantiles).
    """
    kinds = kinds or "sd"
    n_bins = columns[0][1].shape[-1]
    fig, ax = plt.subplots(
        n_bins,
        len(columns),
        figsize=figsize,
        subplot_kw=dict(projection=wcs),
        squeeze=False,
    )
    fontsize, axislabelsize, ticklabelsize = 12, 10, 8
    handles, ranges = [], []
    for b in range(n_bins):
        if kinds == "sd":
            lo, hi = np.nanquantile(
                np.stack([m[..., b] for _, m in columns]), sd_quantiles
            )
            cmap = plt.get_cmap("Purples").copy()
            cmap.set_bad("white")
        else:
            lo, hi = np.nanquantile(columns[0][1][..., b], COLORBAR_QUANTILES)
            cmap = same_slope_cmap(lo, hi)
        ranges.append((lo, hi))
        for j, (_, m) in enumerate(columns):
            handle = ax[b, j].imshow(
                m[..., b],
                origin="lower",
                interpolation="none",
                vmin=lo,
                vmax=hi,
                cmap=cmap,
            )
            style_sky_axes(
                ax[b, j],
                labels=(b == 0 and j == 0),
                spacing_deg=spacing_deg,
                ticklabelsize=ticklabelsize,
                axislabelsize=axislabelsize,
            )
        handles.append(handle)
    for j, (title, _) in enumerate(columns):
        ax[0, j].set_title(title, fontsize=fontsize, pad=10)
    _row_labels(ax, bin_labels, fontsize, label_x)
    fig.subplots_adjust(
        **(
            margins
            or dict(
                left=0.260, right=0.922, top=0.90, bottom=0.05, wspace=0.2, hspace=0.3
            )
        )
    )
    _colorbars(
        fig,
        ax,
        handles,
        ranges,
        cbar[0],
        cbar[1],
        ticklabelsize,
        zero_tick=(kinds != "sd"),
    )
    save_figure(
        fig, outpath, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0
    )
    return fig


def plot_maps_with_sd(
    true,
    mean,
    samples,
    sd,
    wcs,
    bin_labels,
    symbol,
    outpath,
    *,
    sd_scale_maps=None,
    ticks=None,
    spacing_deg=(1.0, 1.0),
    header="Posterior samples",
    panel=1.56,
    gap=(0.12, 0.16),
    dpi=400,
):
    """Actual map, posterior mean, three posterior samples and the posterior SD per redshift bin.

    The layout of ``plot_maps_with_samples`` with a "Posterior SD" column on the right, in inches:
    square panels of side ``panel``, ``gap`` (horizontal, vertical) between them, and the sky
    coordinates on the bottom-left panel, so the rows sit close together. The signed maps share
    a colour bar per row as in ``plot_maps_with_samples``; the SD column has its own sequential
    (Purples) bar spanning the [0.001, 0.999] quantiles of ``sd_scale_maps`` (default: ``sd``) for
    that bin, the scale of ``plot_column_maps``' SD figure. ``ticks`` = (RA values, Dec values)
    in degrees fixes the tick positions; otherwise ``spacing_deg`` sets them.
    """
    n_bins = true.shape[-1]
    sd_scale_maps = [sd] if sd_scale_maps is None else sd_scale_maps
    fontsize, axislabelsize, ticklabelsize = 12, 10, 8
    gh, gv = gap
    # inches: row labels and DEC axis; titles; RA axis
    left, top, bottom = 1.9, 0.55, 0.55
    cbar_w, cbar_pad, cbar_labels = 0.09, 0.08, 0.55
    x_maps = [left + j * (panel + gh) for j in range(5)]
    x_cb1 = x_maps[-1] + panel + cbar_pad
    x_sd = x_cb1 + cbar_w + cbar_labels
    x_cb2 = x_sd + panel + cbar_pad
    width = x_cb2 + cbar_w + cbar_labels
    height = top + n_bins * panel + (n_bins - 1) * gv + bottom
    fig = plt.figure(figsize=(width, height))

    def axes_at(x, row, w=panel, projection=wcs):
        y = height - top - (row + 1) * panel - row * gv
        rect = [x / width, y / height, w / width, panel / height]
        return (
            fig.add_axes(rect, projection=projection)
            if projection is not None
            else fig.add_axes(rect)
        )

    def style(a, labels):
        if ticks is None:
            style_sky_axes(a, labels, spacing_deg, ticklabelsize, axislabelsize)
            return
        ra, dec = a.coords
        for coord, values, pos in ((ra, ticks[0], "b"), (dec, ticks[1], "l")):
            coord.set_ticks(values=list(values) * u.deg)
            coord.set_ticks_position(pos)
            coord.set_ticklabel_position(pos)
            coord.set_axislabel_position(pos)
            coord.set_major_formatter("d")
            coord.set_ticklabel(size=ticklabelsize)
            coord.set_ticklabel_visible(labels)
            coord.set_ticks_visible(labels)
        ra.set_axislabel("RA" if labels else " ", size=axislabelsize, minpad=0.4)
        dec.set_axislabel("DEC" if labels else " ", size=axislabelsize, minpad=0.9)
        a.coords.grid(color="black", alpha=0.3, linewidth=0.4, linestyle=":")

    def colorbar(handle, x, row, lo, hi, zero_tick):
        cb = fig.colorbar(handle, cax=axes_at(x, row, w=cbar_w, projection=None))
        tk = [lo, 0, hi] if zero_tick else [lo, hi]
        cb.set_ticks(tk)
        cb.ax.set_yticklabels([f"{v:.3f}" if v != 0 else "0" for v in tk])
        cb.ax.tick_params(labelsize=ticklabelsize)

    sd_cmap = plt.get_cmap("Purples").copy()
    sd_cmap.set_bad("white")
    ax = np.empty((n_bins, 6), dtype=object)
    for b in range(n_bins):
        lo, hi = np.nanquantile(true[..., b], COLORBAR_QUANTILES)
        cmap = same_slope_cmap(lo, hi)
        for j, m in enumerate([true, mean, *samples[:3]]):
            ax[b, j] = axes_at(x_maps[j], b)
            h = ax[b, j].imshow(
                m[..., b],
                origin="lower",
                interpolation="none",
                vmin=lo,
                vmax=hi,
                cmap=cmap,
            )
            style(ax[b, j], labels=(b == n_bins - 1 and j == 0))
        colorbar(h, x_cb1, b, lo, hi, True)
        slo, shi = np.nanquantile(
            np.stack([m[..., b] for m in sd_scale_maps]), (0.001, 0.999)
        )
        ax[b, 5] = axes_at(x_sd, b)
        h = ax[b, 5].imshow(
            sd[..., b],
            origin="lower",
            interpolation="none",
            vmin=slo,
            vmax=shi,
            cmap=sd_cmap,
        )
        style(ax[b, 5], labels=False)
        colorbar(h, x_cb2, b, slo, shi, False)
    ax[0, 0].set_title(rf"Actual ${symbol}$", fontsize=fontsize, pad=10)
    ax[0, 1].set_title("Posterior mean", fontsize=fontsize, pad=10)
    ax[0, 5].set_title("Posterior SD", fontsize=fontsize, pad=10)
    _row_labels(
        ax, bin_labels, fontsize, (0.62 - left) / panel
    )  # labels centred 0.62 in from the left edge
    pl, pr = ax[0, 2].get_position(), ax[0, 4].get_position()
    fig.canvas.draw()
    # the header is level with the column titles
    title = fig.transFigure.inverted().transform(ax[0, 1].title.get_window_extent())
    xc, yh = (pl.x0 + pr.x1) / 2, title[:, 1].mean()
    text = fig.text(xc, yh, header, ha="center", va="center", fontsize=fontsize)
    fig.canvas.draw()
    half = (
        text.get_window_extent().transformed(fig.transFigure.inverted()).width / 2
        + 0.008
    )
    for xa, xb in ((pl.x0, xc - half), (xc + half, pr.x1)):
        if xb > xa:
            fig.add_artist(
                Line2D(
                    [xa, xb],
                    [yh, yh],
                    transform=fig.transFigure,
                    color="black",
                    linewidth=0.8,
                )
            )
    save_figure(
        fig, outpath, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0
    )
    return fig


class _StackedLines:  # legend handle: one short line per colour, stacked vertically
    def __init__(self, colors):
        self.colors = colors


class _HandlerStacked(HandlerBase):
    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        n = len(orig_handle.colors)
        ys = [
            height * (0.5 + 0.95 * (0.5 - k / (n - 1))) - ydescent for k in range(n)
        ]  # top to bottom
        return [
            Line2D(
                [-xdescent, width - xdescent],
                [y, y],
                color=c,
                linewidth=2.5,
                transform=trans,
            )
            for y, c in zip(ys, orig_handle.colors)
        ]


def plot_spectra_and_correlations(
    ell,
    ell_xlim,
    c_true,
    c_samples,
    theta,
    theta_xlim,
    xi_true,
    xi_samples,
    bin_labels,
    outpath,
    *,
    ell_ticks=(400, 1000, 2500, 6000),
    theta_ticks=(2, 5, 12, 30),
    c_symbol=r"C_\kappa^{ij}(\ell)",
    xi_symbol=r"\xi_\kappa^{ij}(\theta)",
    c_color="#3b5fa8",
    xi_color="#c8612a",
    ratio_ylim=(0, 2),
    ratio_ticks=(0, 1, 2),
    dpi=600,
):
    """Tomographic auto- and cross-spectra (lower triangle) and real-space correlation functions (upper triangle).

    ``c_true``/``xi_true`` are (n_bins, n_bins, n) with pair (i, j), i >= j, filled; ``c_samples``/``xi_samples`` add a
    leading sample axis. Each panel shows the actual curve (dashed) and the samples' median and 90% interval (5th-95th
    percentiles), with the ratio to the actual curve underneath (only where the actual value is positive; lines break
    at non-positive values). A grid of n_bins rows x (n_bins + 2) columns: harmonic pair (i, j) in row i, column j;
    real-space pair (i, j) in row j, column i + 2, so each row has one empty cell between the two triangles.
    """
    nb = c_true.shape[0]
    pairs = [(i, j) for i in range(nb) for j in range(i + 1)]
    axis, tick = 10, 8
    ncol = nb + 2
    px, py, pw, mh, rh, gap = (
        2.0,
        2.05,
        1.45,
        0.95,
        0.62,
        0.1,
    )  # cell pitch, panel width, main/ratio heights (in)
    left, top, bottom, right = 0.85, 0.85, 0.55, 0.1
    width = left + ncol * px - (px - pw) + right
    height = top + nb * py - (py - mh - gap - rh) + bottom
    fig = plt.figure(figsize=(width, height))

    def axes_at(row, col):
        x0, y0 = left + col * px, top + row * py
        main = fig.add_axes(
            [x0 / width, 1 - (y0 + mh) / height, pw / width, mh / height]
        )
        ratio = fig.add_axes(
            [x0 / width, 1 - (y0 + mh + gap + rh) / height, pw / width, rh / height],
            sharex=main,
        )
        return main, ratio

    def draw(ax, rax, x, xlim, actual, samples, color, ticks):
        lo, med, hi = np.percentile(samples, [5, 50, 95], axis=0)
        ax.fill_between(
            x,
            np.where(lo > 0, lo, np.nan),
            np.where(hi > 0, hi, np.nan),
            color=color,
            alpha=0.25,
            linewidth=0,
        )
        ax.loglog(
            x,
            np.where(actual > 0, actual, np.nan),
            color="black",
            linestyle="--",
            linewidth=1.2,
        )
        ax.loglog(x, np.where(med > 0, med, np.nan), color=color, linewidth=1.2)
        ax.set_xlim(*xlim)
        ax.tick_params(labelbottom=False)
        show = np.where(actual > 0, 1.0, np.nan)
        rlo, rmed, rhi = np.percentile(
            samples / np.where(actual > 0, actual, np.nan), [5, 50, 95], axis=0
        )
        rax.fill_between(
            x, rlo * show, rhi * show, color=color, alpha=0.25, linewidth=0
        )
        rax.plot(x, rmed * show, color=color, linewidth=1.2)
        rax.axhline(1, color="black", linestyle="--", linewidth=0.8)
        rax.set_xscale("log")
        rax.set_xlim(*xlim)
        rax.set_ylim(*ratio_ylim)
        rax.set_yticks(list(ratio_ticks), [f"{t:g}" for t in ratio_ticks])
        rax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
        rax.xaxis.set_minor_formatter(plt.NullFormatter())
        for a in (ax, rax):
            a.spines[["top", "right"]].set_visible(False)
            a.tick_params(axis="both", which="major", labelsize=tick)

    def ylabels(ax, rax, symbol):
        ax.set_ylabel(f"${symbol}$", fontsize=axis)
        rax.set_ylabel("Ratio", fontsize=tick)
        for a in (ax, rax):
            a.yaxis.set_label_coords(-0.42, 0.5)

    for i, j in pairs:
        title = f"Bin {i + 1}" if i == j else f"Bin {i + 1} × Bin {j + 1}"
        ax, rax = axes_at(i, j)  # harmonic space
        draw(
            ax, rax, ell, ell_xlim, c_true[i, j], c_samples[:, i, j], c_color, ell_ticks
        )
        ax.set_title(title, fontsize=axis)
        if j == 0:
            ylabels(ax, rax, c_symbol)
        if i == nb - 1:
            rax.set_xlabel(r"$\ell$", fontsize=axis)
        else:
            rax.tick_params(labelbottom=False)
        ax, rax = axes_at(j, i + 2)  # real space
        draw(
            ax,
            rax,
            theta,
            theta_xlim,
            xi_true[i, j],
            xi_samples[:, i, j],
            xi_color,
            theta_ticks,
        )
        ax.set_title(title, fontsize=axis)
        if (
            i == j
        ):  # first real-space panel of its row and lowest of its column (the cells beside it are empty)
            ylabels(ax, rax, xi_symbol)
            rax.set_xlabel(r"$\theta$ (arcmin)", fontsize=axis)
        else:
            rax.tick_params(labelbottom=False)

    # one legend row, centred over the panels: line styles, then the redshift bins
    xc = (left + (ncol * px - (px - pw)) / 2) / width
    y = 1 - 0.1 / height
    styles = fig.legend(
        [
            Line2D([], [], color="black", linestyle="--", linewidth=2.5),
            _StackedLines((c_color, xi_color)),
        ],
        ["Actual", "Posterior samples"],
        handler_map={_StackedLines: _HandlerStacked()},
        loc="upper left",
        bbox_to_anchor=(0, y),
        ncol=2,
        fontsize=11,
        frameon=False,
        handlelength=3,
        columnspacing=2.0,
    )
    bins = fig.legend(
        [Line2D([], [], linestyle="none")] * nb,
        [f"Bin {b + 1}: {bin_labels[b]}" for b in range(nb)],
        loc="upper left",
        bbox_to_anchor=(0, y),
        ncol=nb,
        fontsize=11,
        frameon=False,
        handlelength=0,
        handletextpad=0,
        columnspacing=1.6,
    )
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    w1 = styles.get_window_extent().transformed(inv).width
    w2 = bins.get_window_extent().transformed(inv).width
    sep = 0.35 / width
    x0 = xc - (w1 + sep + w2) / 2
    styles.set_bbox_to_anchor((x0, y), transform=fig.transFigure)
    bins.set_bbox_to_anchor((x0 + w1 + sep, y), transform=fig.transFigure)
    save_figure(
        fig, outpath, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0
    )
    return fig
