# Step 0: download a stratified subset of the PlantVillage dataset (report Section IV)
#
# PlantVillage (Hughes & Salathe, 2015; Mohanty et al., 2016) is public on GitHub:
#   https://github.com/spMohanty/PlantVillage-Dataset   (folder raw/color, 38 classes, 54,305 images)
# Instead of downloading all ~1 GB, we use a git "partial clone" + sparse checkout and fetch only
# IMAGES_PER_CLASS randomly chosen images per class (fixed seed, so every team member gets the same files).
#
# Run with:  python 00_get_data.py            (needs git >= 2.27 and internet)
# Output:    data/plantvillage_subset/<class>/<image>.jpg
#            data/full_class_counts.csv   (image count per class in the FULL dataset, for the balance figure)

import collections
import csv
import os
import random
import shutil
import subprocess

REPO = "https://github.com/spMohanty/PlantVillage-Dataset"
IMAGES_PER_CLASS = 150
SEED = 42
CLONE_DIR = "data/_pv_clone"
OUT_DIR = "data/plantvillage_subset"


def run(*cmd, cwd=None):
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def main():
    os.makedirs("data", exist_ok=True)
    if not os.path.isdir(CLONE_DIR):
        print("Cloning file list only (no images yet)...")
        run("git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", REPO, CLONE_DIR)

    # 1. List every image in raw/color and group by class folder
    files = run("git", "ls-tree", "-r", "--name-only", "HEAD", cwd=CLONE_DIR).splitlines()
    by_class = collections.defaultdict(list)
    for f in files:
        parts = f.split("/")
        if len(parts) == 4 and parts[:2] == ["raw", "color"] and parts[3].lower().endswith((".jpg", ".jpeg", ".png")):
            by_class[parts[2]].append(f)

    with open("data/full_class_counts.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "n_images_full_dataset"])
        for c in sorted(by_class):
            w.writerow([c, len(by_class[c])])
    print(f"{len(by_class)} classes, {sum(map(len, by_class.values()))} images in the full dataset")

    # 2. Pick IMAGES_PER_CLASS images per class with a fixed seed
    rng = random.Random(SEED)
    selected = []
    for c in sorted(by_class):
        lst = sorted(by_class[c])
        rng.shuffle(lst)
        selected += lst[:IMAGES_PER_CLASS]

    # 3. Sparse checkout downloads only the selected images
    run("git", "sparse-checkout", "init", "--no-cone", cwd=CLONE_DIR)
    escaped = ["/" + s.replace("[", "\\[").replace("]", "\\]") for s in selected]
    with open(os.path.join(CLONE_DIR, ".git", "info", "sparse-checkout"), "w") as fh:
        fh.write("\n".join(escaped) + "\n")
    print(f"Downloading {len(selected)} images...")
    run("git", "read-tree", "-mu", "HEAD", cwd=CLONE_DIR)

    # 4. Copy into a clean folder structure: data/plantvillage_subset/<class>/<file>
    for s in selected:
        _, _, cls, name = s.split("/")
        dst = os.path.join(OUT_DIR, cls)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(CLONE_DIR, s), os.path.join(dst, name))
    print(f"Done: {OUT_DIR}")


if __name__ == "__main__":
    main()
