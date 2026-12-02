import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets, models, transforms
import torch.utils.data as data
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---- Config ----
DATA_DIR = r"C:\path\to\AGRIBOT\agribot_ml_poc\DATASET"
IMG_SIZE = 224
BATCH_SIZE = 32
MODEL_PATH = "models/mobilenet_v3_small_weeds.pth"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

with open("class_names.json") as f:
    class_names = json.load(f)
num_classes = len(class_names)

# ---- 1. Plot training curves from history ----
with open("training_history.json") as f:
    history = json.load(f)

epochs = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs, history["train_loss"], label="Train Loss")
plt.plot(epochs, history["val_loss"], label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training / Validation Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, history["train_acc"], label="Train Acc")
plt.plot(epochs, history["val_acc"], label="Val Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training / Validation Accuracy")
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=150)
plt.close()
print("Saved training_curves.png")

# ---- 2. Load model ----
model = models.mobilenet_v3_small(weights=None)
in_features = model.classifier[3].in_features
model.classifier[3] = torch.nn.Linear(in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ---- 3. Run inference on validation set ----
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_dataset = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), val_transform)
val_loader = data.DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

all_preds = []
all_labels = []
all_confidences = []

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        confs, preds = torch.max(probs, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_confidences.extend(confs.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
all_confidences = np.array(all_confidences)

overall_acc = (all_preds == all_labels).mean()
print(f"Validation accuracy (recomputed): {overall_acc:.4f}")

# ---- 4. Confusion matrix ----
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(10, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False)
plt.title("Confusion Matrix - Validation Set")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()
print("Saved confusion_matrix.png")

# ---- 5. Save raw prediction results for the annotated-image step next ----
results = {
    "val_samples": val_dataset.samples,  # list of (filepath, label_idx)
    "preds": all_preds.tolist(),
    "labels": all_labels.tolist(),
    "confidences": all_confidences.tolist(),
    "class_names": class_names,
    "overall_val_accuracy": float(overall_acc),
}
with open(os.path.join(OUT_DIR, "eval_results.json"), "w") as f:
    json.dump(results, f)
print("Saved eval_results.json")