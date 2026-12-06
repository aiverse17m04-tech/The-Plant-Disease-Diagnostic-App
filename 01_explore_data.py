# Step 1: load PlantVillage and look at the data (report Section IV, Data collection)
# Run with:  python 01_explore_data.py

from collections import Counter
import os

import matplotlib.pyplot as plt
from datasets import load_dataset, ClassLabel

# 1. Download the dataset from Hugging Face (about 800 MB the first time; cached after that)
ds = load_dataset("mohanty/PlantVillage", "color")
print(ds)  # shows the splits (train/test) and how many images are in each

# 2. Find the label column automatically, so the script works even if its name differs
train = ds["train"]
label_col = next(name for name, feat in train.features.items() if isinstance(feat, ClassLabel))
class_names = train.features[label_col].names
print(f"\nLabel column: '{label_col}', number of classes: {len(class_names)}")

# 3. Count images per class to check whether the data is balanced
counts = Counter(train[label_col])
os.makedirs("figures", exist_ok=True)

plt.figure(figsize=(10, 9))
order = sorted(counts, key=counts.get)
plt.barh([class_names[i] for i in order], [counts[i] for i in order])
plt.xlabel("Number of training images")
plt.title("PlantVillage: images per class (training split)")
plt.tight_layout()
plt.savefig("figures/class_balance.png", dpi=150)
print("Saved figures/class_balance.png")

# 4. Show one example image from 8 different classes
image_col = next(name for name, feat in train.features.items() if name != label_col)
seen, examples = set(), []
for row in train.shuffle(seed=42).select(range(2000)):
    if row[label_col] not in seen:
        seen.add(row[label_col])
        examples.append(row)
    if len(examples) == 8:
        break

fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, row in zip(axes.flat, examples):
    ax.imshow(row[image_col])
    ax.set_title(class_names[row[label_col]].replace("___", "\n"), fontsize=8)
    ax.axis("off")
plt.tight_layout()
plt.savefig("figures/sample_images.png", dpi=150)
print("Saved figures/sample_images.png")
