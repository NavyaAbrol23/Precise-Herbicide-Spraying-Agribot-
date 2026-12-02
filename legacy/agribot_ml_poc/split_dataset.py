import os
import shutil
import random

SOURCE_DIR = r"C:\path\to\AGRIBOT\CottonWeedID15"
OUTPUT_DIR = r"C:\path\to\AGRIBOT\agribot_ml_poc\DATASET"
VAL_SPLIT = 0.2
SEED = 0

random.seed(SEED)

classes = sorted(os.listdir(SOURCE_DIR))
print(f"Found {len(classes)} classes: {classes}")

for split in ["train", "val"]:
    for cls in classes:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)
    images = [f for f in os.listdir(cls_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    random.shuffle(images)

    n_val = max(1, int(len(images) * VAL_SPLIT))
    val_imgs = images[:n_val]
    train_imgs = images[n_val:]

    for img in train_imgs:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(OUTPUT_DIR, "train", cls, img))
    for img in val_imgs:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(OUTPUT_DIR, "val", cls, img))

    print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val")

print("\nDone. Dataset split complete.")