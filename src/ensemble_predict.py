import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# Bands we trained
BANDS = ["K850_balance", "R650_balance", "G550_balance", "B450_balance"]

# Load preprocessing transform (same as validation)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def load_model(band, num_classes, device):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    ckpt_path = os.path.join("checkpoints", f"{band}_resnet50.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def ensemble_predict(image_path, class_names, device="cpu"):
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    # Load all models
    models_list = []
    for band in BANDS:
        model = load_model(band, len(class_names), device)
        models_list.append(model)

    # Collect predictions
    with torch.no_grad():
        outputs = [model(x) for model in models_list]
        avg_output = torch.mean(torch.stack(outputs), dim=0)
        _, predicted = avg_output.max(1)

    return class_names[predicted.item()]

if __name__ == "__main__":
    # Example usage
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Make sure to pass same class order used in training
    class_names = ["healthy", "diseaseA", "diseaseB", "diseaseC"]

    test_image = "data/test/K850_balance/sample.jpg"
    pred = ensemble_predict(test_image, class_names, device)
    print("✅ Ensemble Prediction:", pred)
