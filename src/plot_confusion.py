import os
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def evaluate_band(band, model_name, batch_size, checkpoint_path, device, split='val'):
    data_dir = os.path.join("data", split, band)
    if not os.path.exists(data_dir):
        print(f"❌ {data_dir} does not exist. Skipping...")
        return None, None, None

    # Dataset and DataLoader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # Load model
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(dataset.classes))
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    return y_true, y_pred, dataset.classes

def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bands", nargs="+", required=True)
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs("plots", exist_ok=True)

    for band in args.bands:
        checkpoint_path = os.path.join(args.checkpoint_dir, f"{band}_{args.model}.pt")
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ No checkpoint found for {band} at {checkpoint_path}, skipping...")
            continue

        print(f"🔍 Evaluating {band} on {args.split} set...")
        y_true, y_pred, classes = evaluate_band(band, args.model, args.batch_size, checkpoint_path, args.device, args.split)
        if y_true is None:
            continue

        # Save confusion matrix
        save_file = os.path.join("plots", f"{band}_confusion.png")
        plot_confusion_matrix(y_true, y_pred, classes, save_file)
        print(f"✅ Confusion matrix saved: {save_file}")

        # Optional: print classification report
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=classes))
