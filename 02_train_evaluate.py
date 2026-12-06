# Step 2: feature extraction, Baseline vs Proposed training, evaluation, robustness and explainability
# (report Sections VI and VII)
#
# Run with:  python 02_train_evaluate.py      (about 10-15 minutes on a 2-core laptop CPU)
# Needs:     data/plantvillage_subset/ from 00_get_data.py
# Output:    results/metrics.json, results/*.csv, models/leafguard_svm.joblib, models/baseline_lr.joblib

import glob
import io
import json
import os
import time
import warnings

import joblib
import numpy as np
from joblib import Parallel, delayed
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from leafguard.features import (IMG_SIZE, PROPOSED_BLOCKS, baseline_features, load_image,
                                proposed_block_slices, proposed_features)

warnings.filterwarnings("ignore", category=FutureWarning)  # SVC(probability=...) is deprecated from sklearn 1.9
SEED = 42
DATA_DIR = "data/plantvillage_subset"
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 1. Load file list and labels
paths = sorted(glob.glob(os.path.join(DATA_DIR, "*", "*")))
class_names = sorted({os.path.basename(os.path.dirname(p)) for p in paths})
y = np.array([class_names.index(os.path.basename(os.path.dirname(p))) for p in paths])
healthy_ids = [i for i, c in enumerate(class_names) if c.endswith("healthy")]
log(f"{len(paths)} images, {len(class_names)} classes")


# ---------------------------------------------------------------- 2. Feature extraction (cached)
def both_features(img):
    # proposed features are computed WITH the HOG block so that Attempt 1 (with HOG) can be re-checked;
    # the final model uses only the first 255 values (no HOG), see Section 6.2 of the report
    return baseline_features(img), proposed_features(img, include_hog=True)


cache = "data/features.npz"
if os.path.exists(cache):
    z = np.load(cache)
    Xb, Xp_hog = z["Xb"], z["Xp"]
else:
    out = Parallel(n_jobs=-1, batch_size=32)(delayed(both_features)(load_image(p)) for p in paths)
    Xb = np.stack([o[0] for o in out])
    Xp_hog = np.stack([o[1] for o in out])
    np.savez_compressed(cache, Xb=Xb, Xp=Xp_hog)
N_FINAL = sum(n for _, n in PROPOSED_BLOCKS)  # 255
Xp = Xp_hog[:, :N_FINAL]  # final proposed features: colour + texture, no HOG
log(f"features: baseline {Xb.shape}, attempt-1 (with HOG) {Xp_hog.shape}, final proposed {Xp.shape}")

# ---------------------------------------------------------------- 3. Stratified split 70 / 15 / 15
idx = np.arange(len(paths))
idx_train, idx_tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, stratify=y[idx_tmp], random_state=SEED)
log(f"split: train {len(idx_train)}, val {len(idx_val)}, test {len(idx_test)}")


def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def make_svm(C, gamma, probability=False):
    # probability=True: Platt scaling + pairwise coupling (5-fold internal CV). We compared it with
    # CalibratedClassifierCV (sigmoid / isotonic); it separated right from wrong answers best, which the
    # app's "not sure" rule needs.
    return make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, kernel="rbf", probability=probability,
                                               random_state=SEED))


def macro_f1(model, X, idx_fit, idx_eval):
    model.fit(X[idx_fit], y[idx_fit])
    return f1_score(y[idx_eval], model.predict(X[idx_eval]), average="macro")


# ---------------------------------------------------------------- 4. Hyper-parameter tuning on the validation set
tuning = {"baseline_lr": [], "proposed_svm": []}
for C in [0.1, 1.0, 10.0]:
    tuning["baseline_lr"].append({"C": C, "val_macro_f1": macro_f1(make_lr(C), Xb, idx_train, idx_val)})
best_lr = max(tuning["baseline_lr"], key=lambda r: r["val_macro_f1"])
log(f"baseline tuning: {tuning['baseline_lr']}")

# Attempt 1 (documented, discarded): colour + texture + HOG shape features (2,019 values)
attempt1_val_f1 = macro_f1(make_svm(10.0, 0.5 / Xp_hog.shape[1]), Xp_hog, idx_train, idx_val)
log(f"attempt 1 (with HOG) val macro-F1: {attempt1_val_f1:.4f}")

# Attempt 2 (final): colour + texture only
n_feat = Xp.shape[1]
for C in [3.0, 10.0, 30.0, 100.0]:
    for g_mult in [0.25, 0.5, 1.0]:
        gamma = g_mult / n_feat  # 'scale' equals 1/n_features after standardisation
        tuning["proposed_svm"].append({"C": C, "gamma_x_nfeat": g_mult,
                                       "val_macro_f1": macro_f1(make_svm(C, gamma), Xp, idx_train, idx_val)})
best_svm = max(tuning["proposed_svm"], key=lambda r: r["val_macro_f1"])
log(f"svm tuning: {tuning['proposed_svm']}")

# ---------------------------------------------------------------- 5. Ablation (on validation set): what each part contributes
ablation = {
    "Logistic Regression + colour histogram (baseline)": best_lr["val_macro_f1"],
    "Logistic Regression + proposed features": macro_f1(make_lr(best_lr["C"]), Xp, idx_train, idx_val),
    "SVM (RBF) + colour histogram": macro_f1(make_svm(best_svm["C"], 1.0 / Xb.shape[1]), Xb, idx_train, idx_val),
    "SVM (RBF) + colour/texture/HOG features (attempt 1)": attempt1_val_f1,
    "SVM (RBF) + proposed features (proposed)": best_svm["val_macro_f1"],
}
log(f"ablation: {ablation}")

# Explainability 1: drop one feature group at a time and measure the loss in validation macro-F1
group_importance = {}
for name, sl in proposed_block_slices().items():
    keep = np.ones(n_feat, bool)
    keep[sl] = False
    Xd = Xp[:, keep]
    f1 = macro_f1(make_svm(best_svm["C"], best_svm["gamma_x_nfeat"] / Xd.shape[1]), Xd, idx_train, idx_val)
    group_importance[name] = {"val_macro_f1_without": f1, "drop": best_svm["val_macro_f1"] - f1}
colour_cols = np.r_[0:64 + 128 + 9]
texture_cols = np.r_[64 + 128 + 9:N_FINAL]
for name, cols in [("ALL colour blocks", colour_cols), ("ALL texture (LBP) blocks", texture_cols)]:
    keep = np.setdiff1d(np.arange(n_feat), cols)
    Xd = Xp[:, keep]
    f1 = macro_f1(make_svm(best_svm["C"], best_svm["gamma_x_nfeat"] / Xd.shape[1]), Xd, idx_train, idx_val)
    group_importance[name] = {"val_macro_f1_without": f1, "drop": best_svm["val_macro_f1"] - f1}
log(f"group importance: {group_importance}")

# ---------------------------------------------------------------- 6. Final models: refit on train+val, evaluate ONCE on test
idx_fit = np.concatenate([idx_train, idx_val])
baseline = make_lr(best_lr["C"]).fit(Xb[idx_fit], y[idx_fit])
proposed = make_svm(best_svm["C"], best_svm["gamma_x_nfeat"] / n_feat, probability=True).fit(Xp[idx_fit], y[idx_fit])
log("final models fitted")


def predict_label(model, X):
    # use argmax of the probabilities everywhere (SVC.predict can disagree slightly with predict_proba)
    return model.classes_[model.predict_proba(X).argmax(1)]


def evaluate(model, X):
    proba = model.predict_proba(X[idx_test])
    pred = model.classes_[proba.argmax(1)]
    yt = y[idx_test]
    is_h_true, is_h_pred = np.isin(yt, healthy_ids), np.isin(pred, healthy_ids)
    return {
        "accuracy": accuracy_score(yt, pred),
        "macro_f1": f1_score(yt, pred, average="macro"),
        "top3_accuracy": top_k_accuracy_score(yt, proba, k=3, labels=model.classes_),
        "healthy_vs_diseased_accuracy": float(np.mean(is_h_true == is_h_pred)),
        "missed_disease_rate": float(np.mean(is_h_pred[~is_h_true])),  # diseased leaf called healthy
    }, pred, proba


m_base, pred_base, proba_base = evaluate(baseline, Xb)
m_prop, pred_prop, proba_prop = evaluate(proposed, Xp)
log(f"TEST baseline {m_base}")
log(f"TEST proposed {m_prop}")

rep_base = classification_report(y[idx_test], pred_base, target_names=class_names, output_dict=True, zero_division=0)
rep_prop = classification_report(y[idx_test], pred_prop, target_names=class_names, output_dict=True, zero_division=0)
with open("results/per_class_f1.csv", "w") as fh:
    fh.write("class,f1_baseline,f1_proposed,support\n")
    for c in class_names:
        fh.write(f"\"{c}\",{rep_base[c]['f1-score']:.4f},{rep_prop[c]['f1-score']:.4f},{rep_prop[c]['support']:.0f}\n")
np.save("results/confusion_proposed.npy", confusion_matrix(y[idx_test], pred_prop, labels=range(len(class_names))))

with open("results/test_predictions.csv", "w") as fh:
    fh.write("path,true,pred_baseline,pred_proposed,confidence_proposed\n")
    for k, i in enumerate(idx_test):
        fh.write(f"\"{paths[i]}\",\"{class_names[y[i]]}\",\"{class_names[pred_base[k]]}\","
                 f"\"{class_names[pred_prop[k]]}\",{proba_prop[k].max():.4f}\n")

# ---------------------------------------------------------------- 7. Reject option: "not sure, ask an expert" below a confidence threshold
reject_curve = []
conf = proba_prop.max(1)
correct = pred_prop == y[idx_test]
for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    keep = conf >= t
    reject_curve.append({"threshold": t, "coverage": float(keep.mean()),
                         "accuracy_on_answered": float(correct[keep].mean()) if keep.any() else None})
log(f"reject curve: {reject_curve}")


# ---------------------------------------------------------------- 8. Robustness: photos that do NOT look like lab images
def perturb(path, kind, rng=None):
    im = Image.open(path).convert("RGB")
    if kind == "random":  # random mix of field-like changes, used for training-time augmentation
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.4, 1.3))
        r, g, b = im.split()
        fr, fb = rng.uniform(0.8, 1.3), rng.uniform(0.75, 1.2)
        im = Image.merge("RGB", (r.point(lambda v: min(255, int(v * fr))), g, b.point(lambda v: min(255, int(v * fb)))))
        if rng.random() < 0.5:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 2.5)))
        if rng.random() < 0.5:
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=int(rng.integers(8, 60)))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        if rng.random() < 0.5:
            w, h = im.size
            im = im.rotate(float(rng.uniform(-40, 40)), resample=Image.BILINEAR, fillcolor=(0, 0, 0))
            im = im.crop((w // 8, h // 8, w - w // 8, h - h // 8))
    elif kind == "dim light (brightness x0.5)":
        im = ImageEnhance.Brightness(im).enhance(0.5)
    elif kind == "warm white balance":
        r, g, b = im.split()
        r = r.point(lambda v: min(255, int(v * 1.25)))
        b = b.point(lambda v: int(v * 0.8))
        im = Image.merge("RGB", (r, g, b))
    elif kind == "out of focus (blur r=2)":
        im = im.filter(ImageFilter.GaussianBlur(2))
    elif kind == "heavy JPEG compression (q=10)":
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=10)
        buf.seek(0)
        im = Image.open(buf).convert("RGB")
    elif kind == "rotated 30 deg + zoom":
        w, h = im.size
        im = im.rotate(30, resample=Image.BILINEAR, fillcolor=(0, 0, 0)).crop((w // 8, h // 8, w - w // 8, h - h // 8))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    return load_image(buf)


# 8a. Mitigation attempt: train the proposed model again on original + 2 randomly "field-like" copies of every
#     training image (data augmentation), then evaluate on the same clean and perturbed test images.
rng = np.random.default_rng(SEED)
aug_jobs = [(paths[i], int(rng.integers(1 << 31))) for i in idx_fit for _ in range(2)]
aug = Parallel(n_jobs=-1, batch_size=32)(
    delayed(proposed_features)(perturb(p, "random", np.random.default_rng(sd))) for p, sd in aug_jobs)
X_aug = np.concatenate([Xp[idx_fit], np.stack(aug)])
y_aug = np.concatenate([y[idx_fit], np.repeat(y[idx_fit], 2)])
proposed_aug = make_svm(best_svm["C"], best_svm["gamma_x_nfeat"] / n_feat, probability=True).fit(X_aug, y_aug)
m_aug, pred_aug, proba_aug = evaluate(proposed_aug, Xp)
log(f"TEST proposed + augmentation {m_aug}")
conf_a, corr_a = proba_aug.max(1), pred_aug == y[idx_test]
reject_curve_aug = [{"threshold": t, "coverage": float((conf_a >= t).mean()),
                     "accuracy_on_answered": float(corr_a[conf_a >= t].mean()) if (conf_a >= t).any() else None}
                    for t in [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]
log(f"reject curve (augmented): {reject_curve_aug}")
np.save("results/confusion_proposed_augmented.npy",
        confusion_matrix(y[idx_test], pred_aug, labels=range(len(class_names))))

robustness = {"clean (original lab photo)": {"baseline": m_base["accuracy"], "proposed": m_prop["accuracy"],
                                             "proposed_augmented": m_aug["accuracy"]}}
# sanity check: the perturbation pipeline with NO change must give the clean accuracy
feats0 = Parallel(n_jobs=-1, batch_size=32)(delayed(proposed_features)(perturb(paths[i], "none")) for i in idx_test)
assert abs(accuracy_score(y[idx_test], predict_label(proposed, np.stack(feats0))) - m_prop["accuracy"]) < 1e-9
for kind in ["dim light (brightness x0.5)", "warm white balance", "out of focus (blur r=2)",
             "heavy JPEG compression (q=10)", "rotated 30 deg + zoom"]:
    feats = Parallel(n_jobs=-1, batch_size=32)(delayed(both_features)(perturb(paths[i], kind)) for i in idx_test)
    fb = np.stack([f[0] for f in feats])
    fp = np.stack([f[1] for f in feats])[:, :N_FINAL]
    robustness[kind] = {"baseline": accuracy_score(y[idx_test], predict_label(baseline, fb)),
                        "proposed": accuracy_score(y[idx_test], predict_label(proposed, fp)),
                        "proposed_augmented": accuracy_score(y[idx_test], predict_label(proposed_aug, fp))}
    log(f"robustness {kind}: {robustness[kind]}")

# ---------------------------------------------------------------- 9. Save everything
joblib.dump({"model": proposed, "class_names": class_names, "img_size": IMG_SIZE}, "models/leafguard_svm_clean.joblib", compress=3)
# the app uses the augmented model: almost the same accuracy on lab photos, far more robust on real phone photos
joblib.dump({"model": proposed_aug, "class_names": class_names, "img_size": IMG_SIZE}, "models/leafguard_svm.joblib", compress=3)
joblib.dump({"model": baseline, "class_names": class_names, "img_size": IMG_SIZE}, "models/baseline_lr.joblib", compress=3)

metrics = {
    "n_images": len(paths), "n_classes": len(class_names),
    "split": {"train": len(idx_train), "val": len(idx_val), "test": len(idx_test)},
    "feature_dims": {"baseline": int(Xb.shape[1]), "proposed": int(Xp.shape[1])},
    "tuning": tuning, "best_baseline": best_lr, "best_proposed": best_svm,
    "ablation_val_macro_f1": ablation, "group_importance": group_importance,
    "test": {"baseline": m_base, "proposed": m_prop, "proposed_augmented": m_aug},
    "reject_curve": reject_curve, "reject_curve_augmented": reject_curve_aug, "robustness_accuracy": robustness,
    "runtime_seconds": round(time.time() - t0),
}
with open("results/metrics.json", "w") as fh:
    json.dump(metrics, fh, indent=2)
log("saved results/metrics.json and models/")
