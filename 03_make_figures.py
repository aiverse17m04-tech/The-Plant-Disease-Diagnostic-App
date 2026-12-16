# Step 3: build the report and presentation figures from the results of 02_train_evaluate.py
#
# Run with:  python 03_make_figures.py
# Needs:     results/metrics.json, results/per_class_f1.csv, data/full_class_counts.csv, models/leafguard_svm.joblib
# Output:    figures/fig1_class_balance.png ... figures/fig8_explanation.png

import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from leafguard.features import IMG_SIZE
from leafguard.predict import diagnose, explain, load_model, pretty_name

os.makedirs("figures", exist_ok=True)
GREEN, DARK, AMBER, GREY = "#2F7A3A", "#12261C", "#E8A33D", "#A9BCA6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
M = json.load(open("results/metrics.json"))


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=160)
    plt.close()
    print("saved", name)


# 1. class balance of the full dataset (why we sample 150 per class)
rows = list(csv.DictReader(open("data/full_class_counts.csv")))
names = [r["class"].replace("___", ": ").replace("_", " ") for r in rows]
counts = [int(r["n_images_full_dataset"]) for r in rows]
plt.figure(figsize=(10, 6))
plt.barh(names, counts, color=GREEN)
plt.axvline(150, color=AMBER, ls="--", label="150 used per class")
plt.xlabel("images in the full PlantVillage dataset")
plt.gca().invert_yaxis()
plt.legend()
save("fig1_class_balance")

# 2. one example image for 12 classes
classes = sorted(os.listdir("data/plantvillage_subset"))
pick = classes[::max(1, len(classes) // 12)][:12]
fig, axs = plt.subplots(3, 4, figsize=(10, 8))
for ax, c in zip(axs.ravel(), pick):
    f = sorted(glob.glob(f"data/plantvillage_subset/{c}/*"))[0]
    ax.imshow(plt.imread(f))
    crop, dis = pretty_name(c)
    ax.set_title(f"{crop}\n{dis}", fontsize=9)
    ax.axis("off")
save("fig2_sample_images")

# 3. ablation on the validation set
ab = M["ablation_val_macro_f1"]
plt.figure(figsize=(9, 4))
labels = list(ab)
plt.barh(labels, [ab[k] for k in labels], color=[GREY if "baseline" in k else GREEN for k in labels])
for i, k in enumerate(labels):
    plt.text(ab[k] + 0.005, i, f"{ab[k]:.3f}", va="center")
plt.xlim(0, 1.05)
plt.xlabel("validation macro-F1")
plt.gca().invert_yaxis()
save("fig3_ablation")

# 4. test results
T = M["test"]
keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("top3_accuracy", "Top-3 accuracy"),
        ("healthy_vs_diseased_accuracy", "Healthy vs diseased")]
x = np.arange(len(keys))
plt.figure(figsize=(9, 4))
for j, (m, lab, col) in enumerate([("baseline", "Baseline (colour, LR)", GREY), ("proposed", "Proposed (colour + texture, SVM)", GREEN),
                                   ("proposed_augmented", "Proposed + augmentation (app)", AMBER)]):
    vals = [T[m][k] for k, _ in keys]
    plt.bar(x + (j - 1) * 0.27, vals, 0.27, label=lab, color=col)
    for xi, v in zip(x, vals):
        plt.text(xi + (j - 1) * 0.27, v + 0.01, f"{v:.1%}", ha="center", fontsize=7)
plt.xticks(x, [lab for _, lab in keys])
plt.ylim(0, 1.12)
plt.legend(loc="lower right", fontsize=8)
save("fig4_test_results")

# 5. robustness
R = M["robustness_accuracy"]
conds = list(R)
x = np.arange(len(conds))
plt.figure(figsize=(10, 4))
for j, (m, lab, col) in enumerate([("baseline", "Baseline", GREY), ("proposed", "Proposed", GREEN),
                                   ("proposed_augmented", "Proposed + augmentation", AMBER)]):
    plt.bar(x + (j - 1) * 0.27, [R[c][m] for c in conds], 0.27, label=lab, color=col)
plt.xticks(x, [c.replace(" (", "\n(") for c in conds], fontsize=8)
plt.ylabel("test accuracy")
plt.ylim(0, 1)
plt.legend(fontsize=8)
save("fig5_robustness")

# 6. reject option
plt.figure(figsize=(6, 4))
for key, lab, col in [("reject_curve", "Proposed", GREEN), ("reject_curve_augmented", "Proposed + augmentation", AMBER)]:
    rc = [r for r in M[key] if r["accuracy_on_answered"] is not None]
    plt.plot([r["coverage"] for r in rc], [r["accuracy_on_answered"] for r in rc], "o-", color=col, label=lab)
    for r in rc:
        plt.annotate(f"{r['threshold']:.1f}", (r["coverage"], r["accuracy_on_answered"]), fontsize=7,
                     textcoords="offset points", xytext=(3, 3))
plt.xlabel("share of photos answered (coverage)")
plt.ylabel("accuracy on answered photos")
plt.legend(fontsize=8)
save("fig6_reject_curve")

# 7. per-class F1
rows = list(csv.DictReader(open("results/per_class_f1.csv")))
rows.sort(key=lambda r: float(r["f1_proposed"]))
plt.figure(figsize=(9, 9))
y = np.arange(len(rows))
plt.barh(y + 0.2, [float(r["f1_baseline"]) for r in rows], 0.4, color=GREY, label="Baseline")
plt.barh(y - 0.2, [float(r["f1_proposed"]) for r in rows], 0.4, color=GREEN, label="Proposed")
plt.yticks(y, [r["class"].replace("___", ": ").replace("_", " ") for r in rows], fontsize=7)
plt.xlabel("test F1 score")
plt.legend()
save("fig7_per_class_f1")

# 8. explanation example (occlusion map) for three test photos
bundle = load_model()
test_rows = list(csv.DictReader(open("results/test_predictions.csv")))
examples = [r for r in test_rows if r["true"] == r["pred_proposed"] and not r["true"].endswith("healthy")][:3]
fig, axs = plt.subplots(2, 3, figsize=(9, 6))
for k, r in enumerate(examples):
    res = diagnose(r["path"], bundle)
    heat = explain(res["image"], bundle, res["label_index"])
    big = np.kron(heat, np.ones((IMG_SIZE // heat.shape[0],) * 2))
    crop, dis = pretty_name(res["top3"][0]["class"])
    axs[0, k].imshow(res["image"])
    axs[0, k].set_title(f"{crop}: {dis}\n{res['top3'][0]['confidence']:.0%}", fontsize=9)
    axs[1, k].imshow(res["image"])
    axs[1, k].imshow(big, cmap="Reds", alpha=0.55)
    axs[1, k].set_title("parts that mattered most", fontsize=9)
    for a in axs[:, k]:
        a.axis("off")
save("fig8_explanation")
