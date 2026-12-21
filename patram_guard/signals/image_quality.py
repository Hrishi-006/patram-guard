"""Cheap image-quality features: blur, contrast, skew, resolution."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image


def image_quality(image: Image.Image) -> dict[str, float]:
    gray = np.asarray(image.convert("L"))
    h, w = gray.shape
    scale = 1000.0 / max(w, 1)
    g = cv2.resize(gray, (1000, max(1, int(h * scale))), interpolation=cv2.INTER_AREA) if w > 0 else gray
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    contrast = float(g.std())
    skew = _skew_deg(g)
    return {"iq_blur": blur, "iq_contrast": contrast, "iq_skew_abs": abs(skew),
            "iq_min_side": float(min(h, w))}


def _skew_deg(gray: np.ndarray) -> float:
    """Dominant text-line angle from Hough lines on dark pixels (0 = level)."""
    try:
        bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        bw = cv2.dilate(bw, np.ones((1, 15), np.uint8))
        lines = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=200, minLineLength=bw.shape[1] // 5,
                                maxLineGap=20)
        if lines is None:
            return 0.0
        angles = []
        for x1, y1, x2, y2 in lines[:, 0]:
            a = math.degrees(math.atan2(y2 - y1, x2 - x1))
            if abs(a) < 45:
                angles.append(a)
        return float(np.median(angles)) if angles else 0.0
    except cv2.error:
        return 0.0
