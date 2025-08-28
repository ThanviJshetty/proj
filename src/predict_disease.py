import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import sys
from collections import Counter

# Paths to your checkpoints
checkpoint_paths = {
    "blueir": "checkpoints/blueir_resnet50.pt",
    "hotmirror": "checkpoints/hotmirror_resnet50.pt",
    "k590": "checkpoints/k590_resnet50.pt",
    "k665": "checkpoints/k665_resnet50.pt",
    "k720": "checkpoints/k720_resnet50.pt",
    "k850": "checkpoints/k850_resnet50.pt",
}

# Define transform (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Load model
def load_resnet50(checkpoint_path):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)  # 2 classes
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

# Predict single image
def predict_image(model, image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()  # 0 or 1

if __name__ == "__main__":
    if len(sys.argv) != 7:
        print("Usage: python src/predict_disease.py <blueir_img> <hotmirror_img> <k590_img> <k665_img> <k720_img> <k850_img>")
        sys.exit(1)

    image_paths = dict(zip(checkpoint_paths.keys(), sys.argv[1:]))

    predictions = []
    for band, ckpt_path in checkpoint_paths.items():
        model = load_resnet50(ckpt_path)
        pred = predict_image(model, image_paths[band])
        predictions.append(pred)
        print(f"{band} -> {'Healthy' if pred == 0 else 'Unhealthy'}")

    # Majority voting
    final_vote = Counter(predictions).most_common(1)[0][0]
    print("\nFinal Prediction (Majority Vote):", "Healthy ✅" if final_vote == 0 else "Unhealthy ❌")
