import argparse
import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

def evaluate_band(band, model_name, batch_size, checkpoint_dir, split):
    # Accept both val/validation
    if split == "validation":
        split = "val"

    data_dir = os.path.join("data", split, band)
    if not os.path.exists(data_dir):
        print(f"❌ {data_dir} does not exist. Skipping...")
        return

    print(f"\n🔍 Evaluating {band} on {split} set...")

    # transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    num_classes = len(dataset.classes)

    # Model selection
    if model_name.lower() == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name.lower() == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported")

    # Load checkpoint
    checkpoint_path = os.path.join(checkpoint_dir, f"{band}_{model_name}.pt")
    if not os.path.exists(checkpoint_path):
        print(f"⚠️ No checkpoint found for {band} at {checkpoint_path}, skipping...")
        return

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\n📊 Confusion Matrix:")
    print(cm)

    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=dataset.classes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bands", nargs="+", required=True,
                        help="List of bands e.g. blueir_balance hotmirror_balance ...")
    parser.add_argument("--model", type=str, default="resnet50",
                        help="Model name (resnet50, resnet18)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--split", type=str, default="val",
                        help="Dataset split: train / val / test / validation")
    args = parser.parse_args()

    for band in args.bands:
        evaluate_band(band, args.model, args.batch_size, args.checkpoint_dir, args.split)
