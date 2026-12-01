"""Save paper figures as opaque PNGs.

Matplotlib always writes PNGs with an alpha channel. pdfTeX must decode and re-encode every
PNG that has one, which made a pdflatex pass of the AJ manuscript take ~23 s instead of ~2 s.
``save_figure`` saves with ``fig.savefig`` and then composites the PNG onto white, writing
8-bit RGB with the same dpi tag. On a white page the result looks the same as the
transparent original; the dpi tag matters because pdfTeX uses it for the image's natural size,
and dropping it shifts nearby TikZ labels slightly.
"""

from pathlib import Path

import numpy as np
from PIL import Image


def flatten_png(path) -> None:
    """Composite an RGBA PNG onto white in place, keeping its dpi tag.

    ``out = rint(rgb * a + 255 * (1 - a))`` with ``a = alpha / 255``; non-RGBA files are left
    unchanged.
    """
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
    """``fig.savefig(path, **savefig_kwargs)``, then flatten the PNG onto white."""
    fig.savefig(path, **savefig_kwargs)
    if Path(path).suffix.lower() == ".png":
        flatten_png(path)
