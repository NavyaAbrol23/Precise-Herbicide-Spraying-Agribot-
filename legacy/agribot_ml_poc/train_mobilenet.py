import os
import time
import copy
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
import torch.utils.data as data

# ---- Config ----
DATA_DIR = r"C:\path\to\AGRIBOT\agribot_ml_poc\DATASET"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8
LR = 0.001
NUM_WORKERS = 0

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---- Transforms ----
image_transforms = {
    "train": transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
    "val": transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]),
}

# ---- Datasets & loaders ----
image_datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_DIR, x), image_transforms[x])
    for x in ["train", "val"]
}
dataloaders = {
    x: data.DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True,num_workers=NUM_WORKERS, pin_memory=True)
    for x in ["train", "val"]
}
dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "val"]}
class_names = image_datasets["train"].classes
num_classes = len(class_names)

print(f"Found {num_classes} classes: {class_names}")
print(f"Train size: {dataset_sizes['train']}, Val size: {dataset_sizes['val']}")

# Save class names for later inference use
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

# ---- Model: MobileNetV3-Small ----
model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
in_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

# ---- Training loop ----
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

start = time.time()

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 20)

    for phase in ["train", "val"]:
        model.train() if phase == "train" else model.eval()

        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in dataloaders[phase]:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == "train"):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                if phase == "train":
                    loss.backward()
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        if phase == "train":
            scheduler.step()

        epoch_loss = running_loss / dataset_sizes[phase]
        epoch_acc = running_corrects.double() / dataset_sizes[phase]

        print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        history[f"{phase}_loss"].append(epoch_loss)
        history[f"{phase}_acc"].append(epoch_acc.item())

        if phase == "val" and epoch_acc > best_val_acc:
            best_val_acc = epoch_acc
            best_model_wts = copy.deepcopy(model.state_dict())

elapsed = time.time() - start
print(f"\nTraining complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s")
print(f"Best val accuracy: {best_val_acc:.4f}")

# ---- Save best model ----
model.load_state_dict(best_model_wts)
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/mobilenet_v3_small_weeds.pth")
print("Model saved to models/mobilenet_v3_small_weeds.pth")

# ---- Save training history ----
with open("training_history.json", "w") as f:
    json.dump(history, f, indent=2)
print("Training history saved to training_history.json")