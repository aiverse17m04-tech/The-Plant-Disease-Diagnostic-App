# Diagnosis for one photo: top-3 answers, the "not sure" rule, treatment tips and an occlusion explanation.
# Used by app.py and the Colab notebook.

import json
import os

import joblib
import numpy as np

from .features import IMG_SIZE, load_image, proposed_features

HERE = os.path.dirname(os.path.abspath(__file__))
# Below this confidence the app answers "not sure, please ask an expert" instead of a diagnosis.
# Chosen from the reject curve in results/metrics.json (report Section 7).
NOT_SURE_THRESHOLD = 0.5


def load_model(path="models/leafguard_svm.joblib"):
    return joblib.load(path)


def load_treatments():
    with open(os.path.join(HERE, "treatments.json"), encoding="utf-8") as fh:
        data = json.load(fh)
    data.pop("_note", None)
    return data


def pretty_name(class_name):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')"""
    crop, _, disease = class_name.partition("___")
    crop = crop.replace("_", " ").replace(",", "").strip()
    disease = disease.replace("_", " ").strip()
    return crop, disease


def _proba(bundle, X):
    model = bundle["model"]
    p = model.predict_proba(X)
    return p, list(model.classes_)


def diagnose(photo, bundle, treatments=None, threshold=NOT_SURE_THRESHOLD):
    """photo: a path or file-like object. Returns a dict with the top 3 answers and advice."""
    img = load_image(photo)
    p, classes = _proba(bundle, proposed_features(img)[None, :])
    p = p[0]
    order = np.argsort(p)[::-1][:3]
    names = bundle["class_names"]
    top3 = [{"class": names[classes[k]], "confidence": float(p[k])} for k in order]
    best = top3[0]
    treatments = treatments if treatments is not None else load_treatments()
    return {
        "image": img,
        "top3": top3,
        "not_sure": best["confidence"] < threshold,
        "healthy": best["class"].endswith("healthy"),
        "advice": treatments.get(best["class"]),
        "label_index": int(classes[order[0]]),
    }


def explain(img, bundle, label_index, patch=16):
    """Occlusion map: cover one patch at a time with grey and measure how much the confidence in the
    predicted class drops. Big drop = that part of the leaf mattered for the decision.
    Returns an (IMG_SIZE/patch) x (IMG_SIZE/patch) array scaled to 0..1."""
    _, classes = _proba(bundle, proposed_features(img)[None, :])
    col = classes.index(label_index)
    n = IMG_SIZE // patch
    batch = []
    for r in range(n):
        for c in range(n):
            im2 = img.copy()
            im2[r * patch:(r + 1) * patch, c * patch:(c + 1) * patch] = 0.5
            batch.append(proposed_features(im2))
    base = bundle["model"].predict_proba(proposed_features(img)[None, :])[0, col]
    drops = base - bundle["model"].predict_proba(np.stack(batch))[:, col]
    heat = np.clip(drops, 0, None).reshape(n, n)
    return heat / heat.max() if heat.max() > 0 else heat
