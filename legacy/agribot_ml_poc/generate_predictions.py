import os
import json
import random
from PIL import Image, ImageDraw, ImageFont

RESULTS_DIR = "results"
OUT_DIR = os.path.join(RESULTS_DIR, "annotated_predictions")
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(RESULTS_DIR, "eval_results.json")) as f:
    data = json.load(f)

samples = data["val_samples"]       # list of [filepath, true_label_idx]
preds = data["preds"]
labels = data["labels"]
confidences = data["confidences"]
class_names = data["class_names"]

# Pair everything up
combined = list(zip(samples, preds, labels, confidences))

correct = [c for c in combined if c[1] == c[2]]
incorrect = [c for c in combined if c[1] != c[2]]

random.seed(0)
random.shuffle(correct)
random.shuffle(incorrect)

N_CORRECT = 8
N_INCORRECT = 2 if len(incorrect) >= 4 else len(incorrect)

selected = correct[:N_CORRECT] + incorrect[:N_INCORRECT]

print(f"Total correct in val set: {len(correct)}")
print(f"Total incorrect in val set: {len(incorrect)}")
print(f"Annotating {len(selected)} images "
      f"({N_CORRECT} correct, {N_INCORRECT} incorrect)")

try:
    font = ImageFont.truetype("arial.ttf", 28)
except:
    font = ImageFont.load_default()

for i, ((filepath, _), pred_idx, true_idx, conf) in enumerate(selected):
    img = Image.open(filepath).convert("RGB")

    # Resize for consistent presentation-friendly output
    img.thumbnail((600, 600))

    draw = ImageDraw.Draw(img)

    pred_name = class_names[pred_idx]
    true_name = class_names[true_idx]
    is_correct = pred_idx == true_idx

    label_color = (0, 200, 0) if is_correct else (220, 30, 30)
    tag = "CORRECT" if is_correct else "WRONG"

    text_lines = [
        f"Predicted: {pred_name} ({conf*100:.1f}%)",
        f"Actual: {true_name}",
        tag,
    ]

    # Draw a semi-opaque bar behind text for readability
    bar_height = 26 * len(text_lines) + 10
    draw.rectangle([(0, 0), (img.width, bar_height)], fill=(0, 0, 0))

    y = 5
    for line in text_lines:
        draw.text((10, y), line, fill=label_color if line == tag else (255, 255, 255), font=font)
        y += 26

    status = "correct" if is_correct else "incorrect"
    out_path = os.path.join(OUT_DIR, f"{i:02d}_{status}_{pred_name}.png")
    img.save(out_path)

print(f"\nSaved {len(selected)} annotated images to {OUT_DIR}")