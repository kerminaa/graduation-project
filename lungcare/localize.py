"""Heatmap + lung mask -> where is the infection? (numpy/OpenCV only, no TensorFlow.)

Convention: a chest X-ray is viewed as if facing the patient, so the patient's RIGHT lung
appears on the LEFT side of the image.
"""
import cv2
import numpy as np
from PIL import Image

from . import config


def limit_size(pil_img, max_side=config.MAX_INPUT_SIDE):
    """Shrink big pictures so the longest side is at most max_side."""
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    k = max_side / max(w, h)
    return pil_img.resize((max(1, int(w * k)), max(1, int(h * k))), Image.BILINEAR)


def upsample_cam(cam, size_wh):
    """Small heatmap (7x7) -> heatmap at the picture size (width, height), values 0-1."""
    big = cv2.resize(cam.astype(np.float32), size_wh, interpolation=cv2.INTER_CUBIC)
    return np.clip(big, 0.0, 1.0)


def _grow(mask, k):
    """Make the mask a little bigger with a round brush of size k."""
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def restrict_to_lungs(cam, mask, dilate_frac=0.02):
    """Zero the heat outside the (slightly enlarged) lung mask and re-normalise.
    Returns (restricted heatmap, share of the heat that was inside the lungs)."""
    grown = _grow(mask, max(3, int(cam.shape[1] * dilate_frac)) | 1)
    total = float(cam.sum())
    inside = float((cam * grown).sum() / total) if total > 0 else 0.0
    out = cam * grown
    m = out.max()
    if m > 0:
        out = out / m
    return out.astype(np.float32), inside


def soft_lung_area(mask, margin=config.HEATMAP_LUNG_MARGIN):
    """1 inside the lungs and a little past their edge, fading smoothly to 0 further out."""
    w = mask.shape[1]
    grown = _grow(mask, max(3, int(w * margin) * 2 + 1))
    soft = cv2.GaussianBlur(grown.astype(np.float32), (0, 0), max(1.0, w * margin / 2))
    return np.clip(soft * 1.5, 0, 1)


def describe_zones(cam, mask, thresh=config.HEATMAP_ZONE_THRESHOLD,
                   min_share=config.ZONE_MIN_SHARE, min_pixels=50):
    """Name the lung zones that hold the focus. Zones are measured inside the lung bounding box."""
    empty = {"zones": [], "laterality": "indeterminate", "focus_pct": 0.0}
    ys, xs = np.nonzero(mask)
    hot = (cam >= thresh) & (mask > 0)
    n = int(hot.sum())
    if ys.size == 0 or n < min_pixels:
        return empty

    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    hy, hx = np.nonzero(hot)
    rows = np.clip(((hy - y0) / max(y1 - y0 + 1, 1) * 3).astype(int), 0, 2)
    image_left = hx < (x0 + x1) / 2
    zones = {}
    for r, row_name in enumerate(["upper", "mid", "lower"]):
        for left in (True, False):
            share = float(np.sum((rows == r) & (image_left == left)) / n)
            if share >= min_share:
                zones[f"{'right' if left else 'left'} {row_name} zone"] = share

    left_share = float(image_left.mean())
    laterality = ("bilateral" if 0.25 <= left_share <= 0.75
                  else "right" if left_share > 0.75 else "left")
    return {
        "zones": sorted(zones, key=zones.get, reverse=True),
        "laterality": laterality,
        "focus_pct": float(n / max(int(mask.sum()), 1) * 100),
    }


def overlay_heatmap(pil_img, cam):
    """Blend a jet heatmap over the X-ray (stronger heat = more colour; no heat = untouched)."""
    base = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    jet = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    w = (np.clip(cam, 0, 1) ** 1.2 * 0.65)[..., None]
    return Image.fromarray((base * (1 - w) + jet.astype(np.float32) * w).astype(np.uint8))


def overlay_outline(pil_img, mask, color=(255, 105, 150)):
    """Draw the lung outline on the X-ray."""
    rgb = np.array(pil_img.convert("RGB"))
    if mask is not None:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, cnts, -1, color, max(2, pil_img.width // 200))
    return Image.fromarray(rgb)
