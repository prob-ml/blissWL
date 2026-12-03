"""Utility functions for DC2 data processing and paper figures.

The data-processing functions are local copies of utilities from bliss core
modules, to make the weak lensing DC2 case study fully standalone.
"""

from pathlib import Path

import numpy as np
import torch
from astropy.io.fits import Header
from astropy.wcs import WCS


def wcs_from_wcs_header_str(wcs_header_str: str):
    """Parse WCS from FITS header string."""
    return WCS(Header.fromstring(wcs_header_str))


def plocs_from_ra_dec(ras, decs, wcs):
    """Convert RA/DEC coordinates to BLISS pixel coordinates.

    BLISS pixel coordinates have (0, 0) as the lower-left corner, whereas standard pixel
    coordinates begin at (-0.5, -0.5). BLISS pixel coordinates are in row-column order,
    whereas standard pixel coordinates are in column-row order.

    Args:
        ras: Tensor of RA coordinates in degrees.
        decs: Tensor of DEC coordinates in degrees.
        wcs: WCS object to use for transformation.

    Returns:
        Tensor containing the locations in pixel coordinates (row, col).
    """
    ras = ras.numpy().squeeze()
    decs = decs.numpy().squeeze()

    pt, pr = wcs.all_world2pix(ras, decs, 0)  # convert to pixel coordinates
    pt = torch.tensor(pt) + 0.5  # For consistency with BLISS
    pr = torch.tensor(pr) + 0.5
    return torch.stack((pr, pt), dim=-1)


def get_bands_flux_and_psf(bands, catalog, median=True):
    """Extract flux and PSF parameters for specified bands from catalog.

    Args:
        bands: Tuple of band names (e.g., ('u', 'g', 'r', 'i', 'z', 'y'))
        catalog: Pandas DataFrame with catalog data
        median: If True, return median PSF params; if False, return per-object params

    Returns:
        Tuple of (fluxes, psf_params) tensors
    """
    flux_list = []
    psf_params_list = []
    for b in bands:
        flux_list.append(torch.from_numpy((catalog[f"flux_{b}"]).values))
        psf_params_name = [
            "IxxPSF_pixel_",
            "IyyPSF_pixel_",
            "IxyPSF_pixel_",
            "psf_fwhm_",
        ]
        psf_params_cur_band = []
        for i in psf_params_name:
            if median:
                median_psf = np.nanmedian((catalog[f"{i}{b}"]).values).astype(
                    np.float32
                )
                psf_params_cur_band.append(median_psf)
            else:
                psf_params_cur_band.append(catalog[f"{i}{b}"].values.astype(np.float32))
        psf_params_list.append(torch.tensor(np.array(psf_params_cur_band)))

    return torch.stack(flux_list).t(), torch.stack(psf_params_list).unsqueeze(0)


# --- Paper figures ---


def flatten_png(path) -> None:
    """Composite an RGBA PNG onto white in place, keeping its dpi tag.

    ``out = rint(rgb * a + 255 * (1 - a))`` with ``a = alpha / 255``; non-RGBA files are left
    unchanged.
    """
    from PIL import Image  # imported here so the data pipeline does not load Pillow

    path = Path(path)
    with Image.open(path) as im:
        im.load()
        if im.mode != "RGBA":
            return
        dpi = im.info.get("dpi")
        rgba = np.asarray(im).astype(np.float64)

    alpha = rgba[..., 3:4] / 255.0
    rgb = np.rint(rgba[..., :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    save_kwargs = {"optimize": True, "compress_level": 9}
    if dpi is not None:
        save_kwargs["dpi"] = dpi
    Image.fromarray(rgb, "RGB").save(path, **save_kwargs)


def save_figure(fig, path, **savefig_kwargs) -> None:
    """``fig.savefig(path, **savefig_kwargs)``, then flatten the PNG onto white.

    Matplotlib always writes PNGs with an alpha channel. pdfTeX must decode and re-encode every
    PNG that has one, which made a pdflatex pass of the AJ manuscript take ~23 s instead of ~2 s.
    ``save_figure`` saves with ``fig.savefig`` and then composites the PNG onto white, writing
    8-bit RGB with the same dpi tag. On a white page the result looks the same as the
    transparent original; the dpi tag matters because pdfTeX uses it for the image's natural size,
    and dropping it shifts nearby TikZ labels slightly.
    """
    fig.savefig(path, **savefig_kwargs)
    if Path(path).suffix.lower() == ".png":
        flatten_png(path)
