"""Cheap image-quality features: blur, contrast, skew, resolution, uneven background (shadow/photocopy)."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..restore import estimate_skew


def image_quality(image: Image.Image) -> dict[str, float]:
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    scale = 1000.0 / max(w, 1)
    g = cv2.resize(gray, (1000, max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if w > 0 else gray
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    contrast = float(g.std())
    skew = estimate_skew(g)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    ex, ey = float((gx * gx).mean()), float((gy * gy).mean())
    aniso = min(ex, ey) / max(ex, ey, 1e-9)        # ~0.9 sharp text, < 0.3 motion blur
    # background unevenness: spread of the paper brightness across a coarse grid (shadows, photocopy toner)
    bg = cv2.resize(cv2.dilate(g, np.ones((9, 9), np.uint8)), (8, 8), interpolation=cv2.INTER_AREA)
    return {"iq_blur": blur, "iq_contrast": contrast, "iq_skew_abs": abs(skew), "iq_skew_signed": skew,
            "iq_min_side": float(min(h, w)), "iq_bg_unevenness": float(bg.max() - bg.min()),
            "iq_blur_aniso": aniso, "iq_paper": float(np.percentile(g, 90))}
