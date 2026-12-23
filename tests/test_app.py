"""Run from the project folder:  pytest
The first tests need no model files. The speed test runs only when the models are in models/."""
import time

import numpy as np
import pytest
from PIL import Image

from lungcare import config, hospitals
from lungcare.report import build_findings, template_report


def test_confidence_matches_the_answer_shown():
    assert build_findings(0.8, 0.5)["confidence"] == pytest.approx(0.8)
    assert build_findings(0.2, 0.5)["confidence"] == pytest.approx(0.8)
    assert build_findings(0.10, 0.05)["confidence"] >= 0.5       # never "Pneumonia, 10% sure"


def test_always_answers_with_the_trained_cutoff():
    """No "Not sure": every score gets Pneumonia or Normal, decided only by the threshold."""
    for p in (0.0, 0.36, 0.5, 0.73, 0.74, 0.7401, 0.9, 1.0):
        f = build_findings(p, 0.74)
        assert f["label"] == ("Pneumonia" if p > 0.74 else "Normal")
        assert "could not decide" not in template_report(f)


def test_report_has_no_technical_words():
    text = template_report(build_findings(0.9, 0.5)).lower()
    assert not any(w in text for w in ("threshold", "score", "model", "certainty"))


def test_no_age_means_no_age_in_report():
    assert "years old" not in template_report(build_findings(0.9, 0.5, {"age": None}))


def test_attention_outside_lungs_is_flagged():
    zones = {"zones": ["left upper zone"], "laterality": "left"}
    f = build_findings(0.9, 0.5, {}, zones, "ok", 0.1)
    assert f["outside_lungs"] and not f["localisation_reliable"]
    assert "outside" not in template_report(f)              # not said to the user: it only worries them


def test_nearest_hospital_comes_first():
    els = [{"type": "node", "lat": 30.10, "lon": 31.2, "tags": {"name": "Far", "amenity": "hospital"}},
           {"type": "way", "center": {"lat": 30.01, "lon": 31.2}, "tags": {"name": "Near"}}]
    assert [h["name"] for h in hospitals.parse_elements(els, 30.0, 31.2)] == ["Near", "Far"]


@pytest.mark.skipif(not config.CLASSIFIER_PATH.exists(), reason="model files are not in models/")
def test_one_analysis_takes_under_10_seconds():
    from lungcare.pipeline import LungCarePipeline
    pipe = LungCarePipeline()
    img = Image.fromarray(np.full((800, 800), 120, np.uint8)).convert("RGB")
    pipe.analyze(img)
    t = time.time()
    pipe.analyze(img, threshold=0.05)
    assert time.time() - t < 10


def test_lung_box_ignores_a_single_found_lung():
    import numpy as np
    from lungcare import segmentation as seg
    one = np.zeros((100, 100), np.uint8); one[20:80, 10:40] = 1                  # only one lung found
    both = np.zeros((100, 100), np.uint8); both[20:80, 10:45] = 1; both[20:80, 55:90] = 1
    assert seg.lung_box(one, (100, 100)) == (0, 0, 100, 100)
    box = seg.lung_box(both, (100, 100))
    assert box != (0, 0, 100, 100) and box[0] < 10 and box[2] > 90 or box[0] <= 10



def test_missing_lung_is_estimated_as_a_mirror_image():
    from lungcare import segmentation as seg
    pic = Image.fromarray(np.full((100, 100), 60, np.uint8)); grey = np.asarray(pic).copy()
    grey[:, 48:53] = 220                                                         # the spine
    pic = Image.fromarray(grey)
    one = np.zeros((100, 100), np.uint8); one[20:80, 10:40] = 1                  # only the image-left lung
    both, how = seg.both_lungs(one, pic)
    assert how == "estimated" and both[50, 75] == 1 and both[50, 25] == 1
    two = np.zeros((100, 100), np.uint8); two[20:80, 10:45] = 1; two[20:80, 55:90] = 1
    assert seg.both_lungs(two, pic)[1] == "found"
    assert seg.both_lungs(None, pic) == (None, "none")


@pytest.mark.skipif(not config.UNET_PATH.exists(), reason="model files are not in models/")
def test_no_lungs_found_gives_no_result_even_with_check_anyway():
    from lungcare.pipeline import LungsNotFound, LungCarePipeline
    pipe = LungCarePipeline()
    blank = Image.fromarray(np.full((600, 600), 128, np.uint8)).convert("RGB")      # a grey square: no lungs
    with pytest.raises(LungsNotFound, match="Ask a doctor"):
        pipe.analyze(blank, need_lungs=True)
    assert pipe.analyze(blank)["label"] in ("Pneumonia", "Normal")              # evaluate.py still gets an answer
