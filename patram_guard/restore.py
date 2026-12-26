"""Classical page restoration for degraded scans: deskew, shadow / photocopy-grey removal, sharpening and
upscaling. Patram re-reads the restored page and that reading becomes one more vote (and one more
candidate answer). Restoration never replaces the original read: the calibrator learns how far to trust
agreement between the two, and `eval.py report` prints raw accuracy on original vs restored pages by
degradation, so the win (or loss) is measured, not assumed.

No model is involved here: only OpenCV, so Patram stays the only reader.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def needs_restore(iq: dict, cfg: dict | None = None) -> list[str]:
    """Which repairs a page needs, from the image-quality features (empty list = page looks clean)."""
    # Defaults measured on the stress set (clean pages: blur ~2000, aniso ~0.9, paper 255, unevenness 0)
    c = {"skew_deg": 0.6, "blur_var": 500.0, "blur_aniso": 0.5, "noise_var": 20000.0, "min_side": 900,
         "bg_unevenness": 18.0, "paper": 240.0}
    c.update(cfg or {})
    todo = []
    blur = iq.get("iq_blur", 1e9)
    if blur >= c["noise_var"]:
        todo.append("denoise")          # binarised photocopy speckle
    if iq.get("iq_skew_abs", 0.0) >= c["skew_deg"]:
        todo.append("deskew")
    if iq.get("iq_bg_unevenness", 0.0) >= c["bg_unevenness"] or iq.get("iq_paper", 255.0) < c["paper"]:
        todo.append("flatten")
    if blur < c["blur_var"] or iq.get("iq_blur_aniso", 1.0) < c["blur_aniso"]:
        todo.append("sharpen")
    if iq.get("iq_min_side", 1e9) < c["min_side"]:
        todo.append("upscale")
    return todo


def deskew(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)   # grow the canvas: never crop text
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(gray, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=255)


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper background: removes shadows / uneven light and lifts the grey
    cast of photocopies, then stretches contrast. Text strokes are thin, so a large median of a dilated
    page is a good background estimate."""
    k = max(15, (min(gray.shape[:2]) // 40) | 1)
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), k)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    lo, hi = np.percentile(norm, (1, 99.5))
    if hi - lo < 1:
        return norm
    return np.clip((norm.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def sharpen(gray: np.ndarray, amount: float = 1.0) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), 1.6)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def restore(image: Image.Image, iq: dict, todo: list[str] | None = None, skew_deg: float | None = None) -> Image.Image:
    """Returns a NEW image (never modifies `image`). `skew_deg` is the signed angle from image_quality."""
    todo = needs_restore(iq) if todo is None else todo
    gray = np.asarray(image.convert("L")).copy()
    if "upscale" in todo:
        f = min(2.0, 1200.0 / max(1, min(gray.shape[:2])))
        if f > 1.05:
            gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    if "denoise" in todo:
        gray = cv2.medianBlur(gray, 3)
    if "flatten" in todo:
        gray = flatten_background(gray)
    if "deskew" in todo:
        ang = iq.get("iq_skew_signed", 0.0) if skew_deg is None else skew_deg
        if abs(ang) > 0.2:
            gray = deskew(gray, ang)
    if "sharpen" in todo:
        gray = sharpen(gray, 0.8 if iq.get("iq_blur", 0) > 60 else 1.4)
    return Image.fromarray(gray).convert("RGB")


def estimate_skew(gray: np.ndarray) -> float:
    """Signed dominant text-line angle in degrees (positive = text rises to the right in image coords),
    from the minimum-area rectangles of dilated text lines. Robust for |angle| up to ~15 degrees."""
    try:
        bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        bw = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        angles, weights = [], []
        for c in contours:
            if len(c) < 5:
                continue
            (cx, cy), (w, h), a = cv2.minAreaRect(c)
            if w < h:
                w, h = h, w
                a = a + 90
            if w < 60 or w < 3 * h:          # keep long, thin text-line blobs only
                continue
            a = ((a + 90) % 180) - 90        # to (-90, 90]
            if abs(a) > 20:
                continue
            angles.append(a)
            weights.append(w)
        if not angles:
            return 0.0
        order = np.argsort(angles)
        a_s, w_s = np.asarray(angles)[order], np.asarray(weights)[order]
        cum = np.cumsum(w_s)
        return float(a_s[np.searchsorted(cum, cum[-1] / 2)])     # weighted median
    except cv2.error:
        return 0.0
