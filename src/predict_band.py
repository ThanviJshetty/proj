import torch
from torchvision import transforms, models
from PIL import Image
import argparse
import os

# ------------------------------
# Argument parser
# ------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--band", type=str, required=True, help="Band name")
parser.add_argument("--model", type=str, default="resnet50", help="Model architecture")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint")
parser.add_argument("--image", type=str, required=True, help="Path to test image")
parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
args = parser.parse_args()

device = torch.device(args.device)

# ------------------------------
# Load model
# ------------------------------
num_classes = 6  # your leaf classes: Papaya_diseased, Papaya_healthy, etc.

if args.model.lower() == "resnet50":
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
else:
    raise NotImplementedError("Only resnet50 is supported currently")

checkpoint = torch.load(args.checkpoint, map_location=device)
model.load_state_dict(checkpoint)
model.to(device)
model.eval()

# ------------------------------
# Image preprocessing
# ------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

image = Image.open(args.image).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)

# ------------------------------
# Inference
# ------------------------------
with torch.no_grad():
    outputs = model(image_tensor)
    probs = torch.nn.functional.softmax(outputs, dim=1)
    conf, pred = torch.max(probs, 1)

# ------------------------------
# Map class index to name
# ------------------------------
class_names = [
    "Papaya_diseased", "Papaya_healthy",
    "Potato_diseased", "Potato_healthy",
    "Tomato_diseased", "Tomato_healthy"
]

print(f"Predicted Class: {class_names[pred.item()]}")
print(f"Confidence: {conf.item():.4f}")
