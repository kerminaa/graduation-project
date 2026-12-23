"""Lung segmentation helpers (U-Net).

The lung mask is used to:
  * cut the X-ray to a box around both lungs before the classifier sees it (when the model was
    trained that way, "crop" in threshold.json). Only a box with a margin is cut, never the mask
    shape itself: a U-Net can miss cloudy (opacified) lung, which is exactly where pneumonia is,
  * keep the heatmap on the lungs,
  * name the lung zones (right/left, upper/mid/lower) in the report,
  * reject pictures in which no lungs can be found.

The raw mask is cleaned first: keep up to two lung-sized shapes and fill each with its convex
hull (this recovers opacified areas that sit inside the lung outline).
TensorFlow is imported lazily so the cleaning code can be tested without it.
"""
import cv2
import numpy as np
from PIL import Image

MIN_COMPONENT_FRAC = 0.03
MIN_TOTAL_FRAC = 0.10
MAX_TOTAL_FRAC = 0.75
MIN_BOX_WIDTH = 0.55
MIN_BOX_HEIGHT = 0.40


def load_unet(path):
    """Load unet_lungs.keras."""
    import tensorflow as tf
    return tf.keras.models.load_model(str(path), compile=False)


def clean_mask(mask):
    """2-D bool/0-1 array -> cleaned uint8 0/1 mask, or None if it is not trustworthy."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = MIN_COMPONENT_FRAC * m.size
    comps = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    comps = sorted(comps, reverse=True)[:2]
    if not comps:
        return None
    out = np.zeros_like(m)
    for _, i in comps:
        cnts, _ = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(out, [cv2.convexHull(np.vstack(cnts))], 1)
    if not MIN_TOTAL_FRAC <= out.mean() <= MAX_TOTAL_FRAC:
        return None
    return out


def _resize_mask(cleaned, size_wh):
    """Mask from the U-Net size (256x256) back to the picture size."""
    big = cv2.resize(cleaned.astype(np.float32), size_wh, interpolation=cv2.INTER_LINEAR)
    return (big > 0.5).astype(np.uint8)


def _unet_input(pil_img, size):
    """Picture -> grey size x size float array, as the U-Net was trained."""
    return np.asarray(pil_img.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)


def predict_mask(unet, pil_img, threshold=0.5):
    """Returns (mask at the picture's own size or None, status 'ok' | 'unreliable')."""
    g = _unet_input(pil_img, unet.input_shape[1])
    prob = np.asarray(unet.predict_on_batch(g[None, ..., None]))[0, ..., 0]
    cleaned = clean_mask(prob > threshold)
    if cleaned is None:
        return None, "unreliable"
    return _resize_mask(cleaned, pil_img.size), "ok"


def predict_masks(unet, pil_images, batch_size=16, threshold=0.5):
    """Batch version of predict_mask, used by the training notebook to crop thousands of X-rays:
    a list of masks (None where unreliable)."""
    size = unet.input_shape[1]
    batch = np.stack([_unet_input(p, size) for p in pil_images])[..., None]
    probs = unet.predict(batch, batch_size=batch_size, verbose=0)[..., 0]
    masks = []
    for prob, pil in zip(probs, pil_images):
        cleaned = clean_mask(prob > threshold)
        masks.append(None if cleaned is None else _resize_mask(cleaned, pil.size))
    return masks


def _is_both_lungs(mask):
    """True if the mask is wide and tall enough to hold both lungs."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    return (xs.max() - xs.min()) >= MIN_BOX_WIDTH * w and (ys.max() - ys.min()) >= MIN_BOX_HEIGHT * h


def lung_box(mask, size, margin=0.10):
    """(left, top, right, bottom) around the lungs; the whole picture if there is no mask.
    A cloudy (sick) lung is often missed by the outline. If what was found is too small to be both
    lungs, the picture is not cut, or the missed lung would be thrown away."""
    w, h = size
    if mask is None or not mask.any() or not _is_both_lungs(mask):
        return 0, 0, w, h
    ys, xs = np.nonzero(mask)
    mx, my = int((xs.max() - xs.min()) * margin), int((ys.max() - ys.min()) * margin)
    return (max(0, int(xs.min()) - mx), max(0, int(ys.min()) - my),
            min(w, int(xs.max()) + mx + 1), min(h, int(ys.max()) + my + 1))


def _spine_column(grey, mask):
    """x position of the spine: the brightest upright band next to the inner edge of the found lung."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    band = np.asarray(grey, np.float32)[ys.min():ys.max() + 1].mean(axis=0)
    band = cv2.GaussianBlur(band[None, :], (0, 0), max(1.0, w * 0.02))[0]
    if xs.mean() < w / 2:
        lo, hi = int(xs.max()), min(w - 1, int(xs.max() + 0.3 * w))
    else:
        lo, hi = max(0, int(xs.min() - 0.3 * w)), int(xs.min())
    return lo + int(np.argmax(band[lo:hi + 1])) if hi > lo else w / 2


def both_lungs(mask, pil_img):
    """The U-Net often finds only ONE lung: it misses the cloudy, sick one. If so, the missing lung is
    estimated as the mirror image of the found one, mirrored across the spine (the chest is roughly
    symmetrical). Tested on the 624 test X-rays by hiding one of two found lungs: the spine mirror
    overlapped the real lung better than mirroring across the middle of the picture.
    Returns (mask with both lungs or None, "found" | "estimated" | "none")."""
    if mask is None or not mask.any():
        return None, "none"
    if _is_both_lungs(mask):
        return mask, "found"
    c = _spine_column(np.asarray(pil_img.convert("L")), mask)
    ys, xs = np.nonzero(mask)
    nx = np.round(2 * c - xs).astype(int)
    ok = (nx >= 0) & (nx < mask.shape[1])
    mirror = np.zeros_like(mask)
    mirror[ys[ok], nx[ok]] = 1
    mirror = cv2.morphologyEx(mirror, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    both = ((mask > 0) | (mirror > 0)).astype(np.uint8)
    if not _is_both_lungs(both):
        return None, "none"
    return both, "estimated"
