"""The whole analysis: check the image -> find the lungs -> classify -> heatmap -> lung zones -> report."""
import time

import numpy as np
from PIL import Image

from . import config
from . import localize as loc
from . import segmentation as seg
from .classifier import Classifier, preprocess
from .gradcam import make_gradcam_heatmap
from .report import build_findings, template_report


class NotAnXray(Exception):
    """The picture does not look like a chest X-ray."""


class LungsNotFound(NotAnXray):
    """No lungs could be found: the app gives no result and sends the user to a doctor instead."""


NO_LUNGS_MESSAGE = ("Because of the picture quality, the app cannot read this X-ray, so it gives no result. "
                    "Please send it to a doctor in the Ask a doctor section.")


class LungCarePipeline:
    """Loads both models once, then analyze() checks one X-ray at a time."""

    def __init__(self, classifier_path=config.CLASSIFIER_PATH, unet_path=config.UNET_PATH):
        self.classifier = Classifier(classifier_path)
        self.threshold = config.load_threshold()
        self.crop = config.load_crop()
        self.unet = None
        try:
            if unet_path and unet_path.exists():
                self.unet = seg.load_unet(unet_path)
        except Exception as e:
            print("U-Net could not be loaded, lung outline disabled:", e)
        if self.crop and self.unet is None:
            raise RuntimeError("This classifier was trained on lung crops: put unet_lungs.keras in models/.")

    def warm_up(self):
        """The first run is slow while TensorFlow compiles, so do it at start-up."""
        blank = Image.new("RGB", (512, 512), (90, 90, 90))
        self.classifier.predict(blank)
        make_gradcam_heatmap(self.classifier.model, preprocess(blank, self.classifier.size)[0])
        if self.unet is not None:
            seg.predict_mask(self.unet, blank)

    def classify(self, full, shown, mask):
        """The one path from picture to score, used by the app and by evaluate.py.
        full = the uploaded picture, shown = the display-sized copy the lung mask was made on."""
        box = seg.lung_box(mask if self.crop else None, shown.size)
        k = full.width / shown.width
        seen = full.crop(tuple(int(round(v * k)) for v in box))
        return self.classifier.predict(seen), seen, box

    def _heatmap(self, pil, seen, box, mask, score, threshold):
        """Heatmap picture, lung zones and the share of heat inside the chest."""
        pneumonia = score > threshold
        small = make_gradcam_heatmap(self.classifier.model, preprocess(seen, self.classifier.size)[0])
        cam = np.zeros((pil.height, pil.width), np.float32)
        cam[box[1]:box[3], box[0]:box[2]] = loc.upsample_cam(small, (box[2] - box[0], box[3] - box[1]))

        lungs, _ = seg.both_lungs(mask, pil)
        if lungs is not None:
            cam *= loc.soft_lung_area(lungs)
        cam *= 1.0 if pneumonia else float(np.clip(score / max(threshold, 1e-6), 0, 1)) ** 2
        marked = bool(cam.max() > 0.12)

        zone_info, inside = None, None
        if pneumonia and marked and lungs is not None:
            lb = seg.lung_box(lungs, pil.size)
            chest = np.zeros(cam.shape, np.float32)
            chest[lb[1]:lb[3], lb[0]:lb[2]] = 1
            _, inside = loc.restrict_to_lungs(cam, chest)
            in_lungs, _ = loc.restrict_to_lungs(cam, lungs)
            zone_info = loc.describe_zones(in_lungs, lungs)
        return loc.overlay_heatmap(pil, cam), marked, zone_info, inside

    def analyze(self, pil_img, patient=None, threshold=None, strict=False, need_lungs=False):
        """strict=True or need_lungs=True: stop with LungsNotFound when no lungs are found.
        Otherwise the X-ray is still checked, with a warning."""
        t0 = time.time()
        threshold = self.threshold if threshold is None else threshold
        full = pil_img.convert("RGB")
        pil = loc.limit_size(full)
        warnings = []

        mask, mask_status = None, "unavailable"
        if self.unet is not None:
            try:
                mask, mask_status = seg.predict_mask(self.unet, pil)
            except Exception as e:
                print("Lung segmentation failed:", e)
                mask_status = "unreliable"
        if mask_status == "unreliable":
            if strict or need_lungs:
                raise LungsNotFound(NO_LUNGS_MESSAGE)
            warnings.append("We could not find the lungs clearly. Check that this is a front-view chest X-ray.")

        t_lungs = time.time()
        score, seen, box = self.classify(full, pil, mask)
        t_score = time.time()

        heat_img, marked, zone_info, inside, heatmap_ok = None, False, None, None, True
        try:
            heat_img, marked, zone_info, inside = self._heatmap(pil, seen, box, mask, score, threshold)
        except Exception as e:
            print("Heatmap failed:", type(e).__name__, e)
            heatmap_ok = False
            warnings.append("The highlight picture could not be made for this X-ray.")

        f = build_findings(score, threshold, patient, zone_info, mask_status, inside, heatmap_ok)
        print(f"Checked in: lungs {t_lungs - t0:.1f}s | score {t_score - t_lungs:.1f}s | "
              f"heatmap {time.time() - t_score:.1f}s")
        return {
            "label": f["label"], "score": f["score"], "threshold": f["threshold"],
            "confidence": f["confidence"], "certainty": f["certainty"],
            "findings": f, "warnings": warnings,
            "original": pil, "heatmap": heat_img, "marked": marked,
            "lung_outline": loc.overlay_outline(pil, mask) if mask is not None else None,
            "report": template_report(f),
            "seconds": time.time() - t0,
        }
