"""Test how well LungCare AI performs: prediction, heatmap and lung outline.

    python evaluate.py PATH\\TO\\chest_xray\\test
    python evaluate.py PATH\\TO\\chest_xray\\test --masks PATH\\TO\\lung_masks --limit 100

  X-ray folder   needs two sub-folders, NORMAL and PNEUMONIA (as in the Kaggle dataset).
  --masks        optional: a folder of X-rays with hand-drawn lung masks, to measure the lung outline
                 (for example Montgomery/Shenzhen from notebook 02). A mask is matched to its X-ray by
                 file name: "abc.png" and "abc_mask.png", with "mask" somewhere in the mask's path.
  --limit N      test only N pictures per class (quicker; the default tests all of them).

Every picture goes through exactly the same steps as the web app. The results are saved in
results/evaluation_<date>/: report.html (open it in a browser), metrics.json and predictions.csv.
"""
import argparse
import base64
import contextlib
import csv
import io
import json
import random
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from lungcare import config
from lungcare import localize as loc
from lungcare import segmentation as seg

PICTURES = (".jpg", ".jpeg", ".png")
TARGET_ACCURACY = 0.85
TARGET_SECONDS = 10


# ------------------------------------------------------------------ measures
def confusion(truth, predicted):
    """Counts of true/false positives and negatives."""
    t, p = np.asarray(truth, bool), np.asarray(predicted, bool)
    return {"tp": int((t & p).sum()), "fn": int((t & ~p).sum()), "fp": int((~t & p).sum()), "tn": int((~t & ~p).sum())}


def prediction_metrics(truth, scores, threshold):
    """Accuracy, sensitivity, specificity, precision and F1 at this threshold."""
    c = confusion(truth, np.asarray(scores) > threshold)
    n = sum(c.values())
    div = lambda a, b: a / b if b else 0.0
    precision, recall = div(c["tp"], c["tp"] + c["fp"]), div(c["tp"], c["tp"] + c["fn"])
    return {**c, "total": n, "threshold": threshold,
            "accuracy": div(c["tp"] + c["tn"], n), "sensitivity": recall,
            "specificity": div(c["tn"], c["tn"] + c["fp"]), "precision": precision,
            "f1": div(2 * precision * recall, precision + recall)}


def roc(truth, scores):
    """ROC points and the area under the curve (no extra libraries needed)."""
    t, s = np.asarray(truth, bool), np.asarray(scores, float)
    if t.all() or not t.any():
        return [], [], None
    order = np.argsort(-s, kind="mergesort")
    t, s = t[order], s[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tpr = np.r_[0, np.cumsum(t)[last] / t.sum()]
    fpr = np.r_[0, np.cumsum(~t)[last] / (~t).sum()]
    area = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
    return fpr.tolist(), tpr.tolist(), float(area)


def overlap(pred, true):
    """Dice and IoU of two 0/1 masks of the same size."""
    pred, true = pred.astype(bool), true.astype(bool)
    inter, total, union = (pred & true).sum(), pred.sum() + true.sum(), (pred | true).sum()
    return (2 * inter / total if total else 1.0), (inter / union if union else 1.0)


def summary(values):
    """n, mean, median and worst of a list (None values are skipped)."""
    v = np.asarray([x for x in values if x is not None], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "worst": float(v.min())}


# ------------------------------------------------------------------ data
def pictures(folder):
    """All pictures in a folder and its sub-folders, sorted."""
    return sorted(f for f in Path(folder).rglob("*") if f.suffix.lower() in PICTURES)


def xray_set(folder, limit):
    """[(file, has pneumonia)] from the NORMAL and PNEUMONIA sub-folders."""
    items = []
    for truth in ("NORMAL", "PNEUMONIA"):
        files = pictures(Path(folder) / truth)
        if not files:
            sys.exit(f"No pictures found in {Path(folder) / truth}")
        if limit and len(files) > limit:
            files = sorted(random.Random(0).sample(files, limit))
        items += [(f, truth == "PNEUMONIA") for f in files]
    return items


def mask_pairs(folder):
    """(x-ray, mask) pairs, matched by name like notebook 02."""
    images, masks = {}, {}
    for f in pictures(folder):
        if "mask" in str(f.relative_to(folder)).lower():
            masks[f.stem.lower().replace("_mask", "")] = f
        else:
            images[f.stem.lower()] = f
    names = sorted(set(images) & set(masks))
    if not names:
        sys.exit(f"No X-ray/mask pairs found in {folder}")
    return [(images[n], masks[n]) for n in names]


# ------------------------------------------------------------------ report
def thumb(img, side=260):
    """Small JPEG data URL of a picture, for the HTML report."""
    if img is None:
        return ""
    img = img.convert("RGB")
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def pct(x):
    """0.913 -> '91.3%'."""
    return "n/a" if x is None else f"{x * 100:.1f}%"


def roc_svg(fpr, tpr):
    """The ROC curve as a small SVG drawing."""
    if not fpr:
        return ""
    pts = " ".join(f"{30 + x * 260:.1f},{220 - y * 200:.1f}" for x, y in zip(fpr, tpr))
    return f"""<svg viewBox="0 0 300 250" class="roc" role="img" aria-label="ROC curve">
<path d="M30 20V220H290" fill="none" stroke="#b9a3a3"/><path d="M30 220L290 20" stroke="#b9a3a3" stroke-dasharray="4 4"/>
<polyline points="{pts}" fill="none" stroke="#6674b4" stroke-width="2.5"/>
<text x="160" y="242" text-anchor="middle">False alarm rate</text>
<text transform="translate(16 120) rotate(-90)" text-anchor="middle">Pneumonia found</text></svg>"""


def write_html(path, m, examples):
    """Write report.html: summary, prediction, heatmap, lung outline, speed and examples."""
    p, s, h, t = m["prediction"], m["segmentation"], m["heatmap"], m["speed"]
    ok = lambda good: '<b class="pass">Pass</b>' if good else '<b class="fail">Below target</b>'
    seg_rows = f"<tr><td>X-rays where two lungs were found</td><td>{pct(s['found_rate'])}</td></tr>"
    if s.get("dice"):
        d, i = s["dice"], s["iou"]
        seg_rows += (f"<tr><td>Dice with hand-drawn masks ({d['n']} X-rays)</td><td>{d['mean']:.3f} average, "
                     f"{d['median']:.3f} median, {d['worst']:.3f} worst</td></tr>"
                     f"<tr><td>IoU with hand-drawn masks</td><td>{i['mean']:.3f} average, {i['median']:.3f} median, "
                     f"{i['worst']:.3f} worst</td></tr>"
                     f"<tr><td>Masks where no outline could be made</td><td>{s['mask_failures']}</td></tr>")
    else:
        seg_rows += "<tr><td>Dice / IoU</td><td>Run with --masks to measure them against hand-drawn masks.</td></tr>"
    inside = h["inside_lungs"]
    groups = []
    for key, title in (("tp", "Pneumonia, found"), ("fn", "Pneumonia, missed"),
                       ("fp", "Normal, called pneumonia"), ("tn", "Normal, called normal")):
        cards = "".join(f"""<figure><div class="trio"><img src="{e['x']}" alt=""><img src="{e['h']}" alt=""><img src="{e['o']}" alt=""></div>
<figcaption>{e['name']} · confidence {e['conf'] * 100:.0f}%</figcaption></figure>""" for e in examples.get(key, []))
        groups.append(f"<h3>{title}</h3>" + (cards or '<p class="mut">None in this test.</p>'))
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>LungCare AI · Performance test</title>
<style>
body{{margin:0;background:#f6f1ea;color:#3f3b45;font:15px/1.6 "Segoe UI",system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:1.5rem}}
h1{{font-weight:600;color:#2f3966}}h2{{color:#2f3966;margin-top:2rem}}
section{{background:#fffdf9;border:1px solid #e6ddd3;border-radius:20px;padding:1rem 1.3rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.4rem .6rem;border-bottom:1px solid #ece5dc}}
.pass{{color:#25506b;background:#d5e7f2;border-radius:99px;padding:0 .6rem}}.fail{{color:#fff;background:#c0394f;border-radius:99px;padding:0 .6rem}}
.mut{{color:#7d7684}}.cm td{{text-align:center;width:33%}}.cm .hit{{background:#e9e8f8}}.cm .miss{{background:#efdfcc}}
.roc{{width:100%;max-width:340px;display:block}}.roc text{{fill:#7d7684;font-size:11px}}
figure{{display:inline-block;margin:.4rem;vertical-align:top}}.trio{{display:flex;gap:4px}}.trio img{{width:170px;border-radius:8px}}
figcaption{{font-size:.8rem;color:#7d7684}}
</style></head><body><main>
<h1>LungCare AI · Performance test</h1>
<p class="mut">{m['date']} · {p['total']} X-rays from {m['xray_folder']} · cut-off {p['threshold']}</p>

<section><h2>Summary</h2><table>
<tr><td>Accuracy (target {TARGET_ACCURACY:.0%})</td><td>{pct(p['accuracy'])}</td><td>{ok(p['accuracy'] >= TARGET_ACCURACY)}</td></tr>
<tr><td>Time for one full check (target under {TARGET_SECONDS} s)</td><td>{t['mean']:.1f} s average, {t['worst']:.1f} s slowest</td><td>{ok(t['worst'] < TARGET_SECONDS)}</td></tr>
<tr><td>Lung outline found</td><td>{pct(s['found_rate'])}</td><td></td></tr>
<tr><td>Heatmap mostly inside the chest (pneumonia found)</td><td>{pct(h['mostly_inside_rate'])}</td><td></td></tr>
</table></section>

<section><h2>1. Prediction</h2>
<table class="cm"><tr><th></th><th>Called Pneumonia</th><th>Called Normal</th></tr>
<tr><th>Really Pneumonia</th><td class="hit">{p['tp']}</td><td class="miss">{p['fn']} missed</td></tr>
<tr><th>Really Normal</th><td class="miss">{p['fp']} false alarms</td><td class="hit">{p['tn']}</td></tr></table>
<table>
<tr><td>Accuracy</td><td>{pct(p['accuracy'])}</td><td class="mut">How often the answer was right.</td></tr>
<tr><td>Sensitivity</td><td>{pct(p['sensitivity'])}</td><td class="mut">Of the X-rays with pneumonia, how many it found.</td></tr>
<tr><td>Specificity</td><td>{pct(p['specificity'])}</td><td class="mut">Of the normal X-rays, how many it called normal.</td></tr>
<tr><td>Precision</td><td>{pct(p['precision'])}</td><td class="mut">When it said pneumonia, how often that was right.</td></tr>
<tr><td>F1 score</td><td>{pct(p['f1'])}</td><td class="mut">Balance of precision and sensitivity.</td></tr>
<tr><td>AUC</td><td>{'n/a' if p['auc'] is None else f"{p['auc']:.3f}"}</td><td class="mut">How well it separates the two. 1.0 is perfect, 0.5 is guessing.</td></tr>
</table>{roc_svg(m['roc']['fpr'], m['roc']['tpr'])}</section>

<section><h2>2. Heatmap</h2>
<p class="mut">There are no hand-drawn infection areas in this dataset, so the heatmap is checked for the things it must do:
stay inside the chest, point at named lung zones when pneumonia is found, and stay quiet on normal X-rays.</p>
<table>
<tr><td>Pneumonia found: heatmap mostly inside the chest</td><td>{pct(h['mostly_inside_rate'])}</td></tr>
<tr><td>Pneumonia found: average share of the heatmap inside the chest</td><td>{'n/a' if not inside else pct(inside['mean'])}</td></tr>
<tr><td>Pneumonia found: lung zones named in the report</td><td>{pct(h['zones_named_rate'])}</td></tr>
<tr><td>Normal called normal: no coloured area shown</td><td>{pct(h['normal_quiet_rate'])}</td></tr>
<tr><td>Heatmap could not be made</td><td>{h['failed']}</td></tr>
</table></section>

<section><h2>3. Lung outline (U-Net)</h2><table>{seg_rows}</table></section>

<section><h2>4. Speed</h2><table>
<tr><td>Average time for one full check</td><td>{t['mean']:.2f} s</td></tr>
<tr><td>Slowest</td><td>{t['worst']:.2f} s</td></tr>
<tr><td>Over {TARGET_SECONDS} seconds</td><td>{t['over_target']}</td></tr>
</table><p class="mut">The models are warmed up first, as the app does at start-up, so the slow first run is not counted.</p></section>

<section><h2>5. Examples</h2><p class="mut">Each example: X-ray, heatmap, lung outline.</p>{''.join(groups)}</section>
</main></body></html>"""
    path.write_text(html, encoding="utf-8")


# ------------------------------------------------------------------ main
def check_masks(pipe, folder):
    """Dice and IoU of the U-Net against hand-drawn lung masks."""
    dice, iou, fails = [], [], 0
    pairs = mask_pairs(Path(folder))
    for n, (xf, mf) in enumerate(pairs, 1):
        shown = loc.limit_size(Image.open(xf).convert("RGB"))
        true = np.asarray(Image.open(mf).convert("L").resize(shown.size, Image.NEAREST)) > 127
        pred, _ = seg.predict_mask(pipe.unet, shown)
        if pred is None:
            fails += 1
            pred = np.zeros(true.shape, np.uint8)
        d, i = overlap(pred, true)
        dice.append(d)
        iou.append(i)
        print(f"\rLung masks: {n}/{len(pairs)}", end="", flush=True)
    print()
    return {"dice": summary(dice), "iou": summary(iou), "mask_failures": fails, "mask_folder": str(folder)}


def main():
    """Check every X-ray, then save metrics.json, predictions.csv and report.html."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xrays", help="folder with NORMAL and PNEUMONIA sub-folders")
    ap.add_argument("--masks", help="folder with X-rays and hand-drawn lung masks")
    ap.add_argument("--limit", type=int, default=0, help="pictures per class (0 = all)")
    ap.add_argument("--examples", type=int, default=4, help="example pictures per group in the report")
    ap.add_argument("--out", default=str(config.ROOT / "results"), help="where to save the results")
    ap.add_argument("--no-open", action="store_true", help="do not open the report when finished")
    a = ap.parse_args()

    items = xray_set(a.xrays, a.limit)
    print("Loading models...")
    from lungcare.pipeline import LungCarePipeline
    pipe = LungCarePipeline()
    pipe.warm_up()

    rows, seconds, examples = [], [], {"tp": [], "fn": [], "fp": [], "tn": []}
    found = inside_ok = zones_named = quiet = failed = n_tp = n_tn = 0
    inside_vals = []
    for n, (f, truth) in enumerate(items, 1):
        img = Image.open(f).convert("RGB")
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            r = pipe.analyze(img)
        seconds.append(time.time() - t0)
        fd = r["findings"]
        said = r["label"] == "Pneumonia"
        key = ("tp" if said else "fn") if truth else ("fp" if said else "tn")
        found += fd["mask_status"] == "ok"
        failed += not fd["heatmap_ok"]
        if key == "tp":
            n_tp += 1
            inside_vals.append(fd["inside_lungs"])
            inside_ok += fd["inside_lungs"] is not None and not fd["outside_lungs"]
            zones_named += bool(fd["zones"])
        if key == "tn":
            n_tn += 1
            quiet += not r["marked"]
        if len(examples[key]) < a.examples:
            examples[key].append({"name": f.name, "conf": r["confidence"], "x": thumb(r["original"]),
                                  "h": thumb(r["heatmap"]), "o": thumb(r["lung_outline"])})
        rows.append({"file": str(f), "truth": "Pneumonia" if truth else "Normal", "answer": r["label"],
                     "right": (said == truth), "score": round(r["score"], 5), "confidence": round(r["confidence"], 4),
                     "lungs_found": fd["mask_status"] == "ok", "heat_inside_chest": fd["inside_lungs"],
                     "zones": "; ".join(fd["zones"]), "seconds": round(seconds[-1], 2)})
        print(f"\r{n}/{len(items)} checked", end="", flush=True)
    print()

    truth = [r["truth"] == "Pneumonia" for r in rows]
    scores = [r["score"] for r in rows]
    fpr, tpr, auc = roc(truth, scores)
    share = lambda a, b: a / b if b else None
    metrics = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "xray_folder": str(a.xrays),
        "prediction": {**prediction_metrics(truth, scores, pipe.threshold), "auc": auc},
        "heatmap": {"pneumonia_found": n_tp, "mostly_inside_rate": share(inside_ok, n_tp),
                    "inside_lungs": summary(inside_vals), "zones_named_rate": share(zones_named, n_tp),
                    "normal_called_normal": n_tn, "normal_quiet_rate": share(quiet, n_tn), "failed": failed},
        "segmentation": {"found_rate": found / len(rows)},
        "speed": {"mean": float(np.mean(seconds)), "worst": float(np.max(seconds)),
                  "over_target": int(sum(s >= TARGET_SECONDS for s in seconds))},
        "roc": {"fpr": fpr, "tpr": tpr},
    }
    if a.masks:
        if pipe.unet is None:
            sys.exit("unet_lungs.keras is missing from models/, so the lung outline cannot be tested.")
        metrics["segmentation"].update(check_masks(pipe, a.masks))

    out = Path(a.out) / ("evaluation_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_html(out / "report.html", metrics, examples)

    p, s = metrics["prediction"], metrics["segmentation"]
    print(f"\nAccuracy {pct(p['accuracy'])} | sensitivity {pct(p['sensitivity'])} | specificity {pct(p['specificity'])}"
          f" | AUC {'n/a' if auc is None else f'{auc:.3f}'}")
    print(f"Missed pneumonia {p['fn']} | false alarms {p['fp']} | lungs found {pct(s['found_rate'])}")
    if s.get("dice"):
        print(f"Lung outline Dice {s['dice']['mean']:.3f} | IoU {s['iou']['mean']:.3f}")
    print(f"Average time per X-ray {metrics['speed']['mean']:.1f} s")
    print(f"\nFull report: {out / 'report.html'}")
    if not a.no_open:
        webbrowser.open((out / "report.html").resolve().as_uri())


if __name__ == "__main__":
    main()
