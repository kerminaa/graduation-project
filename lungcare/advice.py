"""Cautious health guidance written into the report.
No drug names or doses: only "see a doctor" level advice and warning signs."""

WARNING_SIGNS = [
    "Difficulty breathing, fast breathing, or breathlessness at rest",
    "Chest pain when breathing in or coughing",
    "Blue or grey lips or fingertips",
    "Confusion or unusual drowsiness",
    "A high fever that does not settle",
    "Coughing up blood",
]

PNEUMONIA_ADVICE = (
    "See a doctor as soon as possible, ideally today, and show them this report and the original X-ray.",
    ["Do not start antibiotics on your own. The right treatment depends on the cause, "
     "which only a doctor can decide.",
     "Rest, drink plenty of fluids, and avoid smoking and smoky places until you are examined.",
     "Cover coughs and wash your hands to avoid spreading infection to others.",
     "Children, older adults and people with other illnesses should be seen without delay."])

NORMAL_ADVICE = (
    "No pneumonia pattern was detected, but a screening tool can miss early or subtle disease.",
    ["If you still have cough, fever or shortness of breath, see a doctor even though the result is normal.",
     "Keep resting and drinking fluids while you have symptoms."])


def advice_for(label, certainty):
    """Advice for the result: a summary, steps, and warning signs."""
    summary, steps = PNEUMONIA_ADVICE if label == "Pneumonia" else NORMAL_ADVICE
    steps = list(steps)
    if certainty == "low":
        steps.insert(0, "Ask a doctor to check this X-ray, because the computer is not sure.")
    return {"summary": summary, "steps": steps, "warning_signs": WARNING_SIGNS}
