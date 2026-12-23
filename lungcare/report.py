"""Results -> written report. Every sentence comes from something the system computed."""
from datetime import date

from . import config
from .advice import advice_for


def adjust_probability(p, threshold):
    """Rescale so the decision threshold maps to 0.5 (no change when the threshold is 0.5)."""
    t = min(max(threshold, 1e-3), 1 - 1e-3)
    return 0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / (1 - t)


def confidence_from(p, threshold):
    """How sure the model is about the answer it gave: 0.5 to 1."""
    adj = adjust_probability(p, threshold)
    return adj if p > threshold else 1 - adj


def certainty_from(conf):
    """Confidence -> "high", "moderate" or "low"."""
    if conf >= config.HIGH_CONFIDENCE:
        return "high"
    return "moderate" if conf >= config.MODERATE_CONFIDENCE else "low"


def build_findings(p, threshold, patient=None, zone_info=None, mask_status="unavailable",
                   inside_fraction=None, heatmap_ok=True):
    """Everything the report says, as a dict. p is the model's pneumonia probability."""
    pneu = p > threshold
    confidence = confidence_from(p, threshold)
    outside = inside_fraction is not None and inside_fraction < config.MIN_INSIDE_LUNG
    reliable = bool(pneu and heatmap_ok and mask_status == "ok" and zone_info and zone_info["zones"]
                    and inside_fraction is not None and not outside)
    return {
        "label": "Pneumonia" if pneu else "Normal",
        "score": float(p),
        "threshold": float(threshold),
        "confidence": confidence,
        "certainty": certainty_from(confidence),
        "zones": zone_info["zones"] if reliable else [],
        "laterality": zone_info["laterality"] if reliable else "indeterminate",
        "mask_status": mask_status,
        "heatmap_ok": heatmap_ok,
        "outside_lungs": outside,
        "inside_lungs": inside_fraction,
        "localisation_reliable": reliable,
        "patient": patient or {},
    }


def _location_sentence(f):
    """Where the computer looked, in words."""
    if not f["localisation_reliable"]:
        return "The exact area could not be identified."
    side = {"bilateral": "on both sides of the chest", "right": "mainly on the patient's right side",
            "left": "mainly on the patient's left side"}[f["laterality"]]
    return f"The computer looked {side}, most of all at the {', '.join(f['zones'])} of the lungs."


def template_report(f):
    """The written report shown to the user and offered as a download."""
    p = f["patient"]
    who = []
    if p.get("age") is not None:
        who.append(f"{int(p['age'])} years old")
    if p.get("sex") not in (None, "", "Prefer not to say"):
        who.append(str(p["sex"]).lower())

    lines = ["CHEST X-RAY REPORT (first check by computer)", f"Date: {date.today().isoformat()}"]
    if (p.get("name") or "").strip():
        lines.append(f"Patient: {p['name'].strip()}")
    if who:
        lines.append(f"Details: {', '.join(who)}")

    adv = advice_for(f["label"], f["certainty"])
    found = ("The X-ray shows signs that may be pneumonia. " + _location_sentence(f) if f["label"] == "Pneumonia"
             else "No signs of pneumonia were found on this X-ray.")
    lines += ["", "RESULT", f"{f['label']} (confidence {f['confidence'] * 100:.0f}%)",
              "", "WHAT WAS SEEN", found,
              "", "WHAT TO DO", adv["summary"]]
    lines += [f"- {s}" for s in adv["steps"]]
    lines += ["", "GET URGENT HELP IF YOU HAVE"] + [f"- {s}" for s in adv["warning_signs"]]
    lines += ["", "PLEASE NOTE",
              "Confidence is how sure the computer is. It can still be wrong. " + config.DISCLAIMER]
    return "\n".join(lines)
