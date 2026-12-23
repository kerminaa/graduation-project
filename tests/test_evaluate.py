"""The measures used by evaluate.py (no model files needed)."""
import numpy as np
import pytest

import evaluate as ev


def test_prediction_metrics():
    m = ev.prediction_metrics([1, 1, 1, 0, 0], [0.9, 0.8, 0.1, 0.7, 0.2], 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["accuracy"] == pytest.approx(0.6)
    assert m["sensitivity"] == pytest.approx(2 / 3) and m["specificity"] == pytest.approx(0.5)


def test_auc_matches_the_rank_formula():
    rng = np.random.default_rng(0)
    truth = rng.random(200) < 0.6
    scores = np.round(rng.random(200) * 0.6 + truth * 0.3, 2)          # with ties
    _, _, auc = ev.roc(truth, scores)
    pos, neg = scores[truth], scores[~truth]
    expected = ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))
    assert auc == pytest.approx(expected)
    assert ev.roc([1, 1], [0.2, 0.9])[2] is None                       # one class only: no AUC


def test_dice_and_iou():
    a = np.array([[1, 1], [0, 0]])
    b = np.array([[1, 0], [0, 0]])
    assert ev.overlap(a, b) == pytest.approx((2 / 3, 1 / 2))
    assert ev.overlap(a, a) == pytest.approx((1.0, 1.0))
