import os
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

bands = ["blueir_balance", "hotmirror_balance", "k590_balance", "k665_balance", "k720_balance", "k850_balance"]
checkpoint_dir = "checkpoints"
data_dir = "data/val"
batch_size = 32
device = torch.device("cpu")  # change to "cuda" if using GPU

results = []

for band in bands:
    print(f"\n🔍 Evaluating {band} on validation set...")

    val_path = os.path.join(data_dir, band)
    if not os.path.exists(val_path):
        print(f"❌ {val_path} does not exist. Skipping...")
        continue

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder(val_path, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    checkpoint_path = os.path.join(checkpoint_dir, f"{band}_resnet50.pt")
    if not os.path.exists(checkpoint_path):
        print(f"⚠️ Checkpoint not found for {band}. Skipping...")
        continue

    model = models.resnet50(weights=None)
    num_features = model.fc.in_features
    model.fc = torch.nn.Linear(num_features, len(dataset.classes))
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=dataset.classes, yticklabels=dataset.classes)
    plt.title(f"{band} Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.savefig(f"{band}_confusion_matrix.png")
    plt.close()

    # Classification report
    report = classification_report(all_labels, all_preds, target_names=dataset.classes, output_dict=True)
    df = pd.DataFrame(report).transpose()
    df.to_csv(f"{band}_classification_report.csv", index=True)

    print(f"✅ Saved confusion matrix and metrics for {band}")

print("\n🎉 Evaluation complete for all bands!")
