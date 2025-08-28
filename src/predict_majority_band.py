import torch
import torchvision.models as models
from PIL import Image
from torchvision import transforms
import os

# -----------------------------
# 1. Checkpoint paths
# -----------------------------
checkpoint_folder = "CheckPoints"
checkpoint_files = [
    "blueIr_balance_resnet50.pt",
    "hotmirror_balance_resnet50.pt",
    "k590_balance_resnet50.pt",
    "k665_balance_resnet50.pt",
    "k720_balance_resnet50.pt",
    "k850_balance_resnet50.pt",
]

checkpoint_paths = [os.path.join(checkpoint_folder, f) for f in checkpoint_files]

# -----------------------------
# 2. Load a single PAD model
# -----------------------------
def load_pad_model(checkpoint_path):
    model = models.resnet50(weights=None)   # no need for pretrained weights
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, 2)  # 2 classes (healthy/unhealthy)

    # Load checkpoint (already trained with 2-class head)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

# Load all 6 PAD models
pad_models = [load_pad_model(path) for path in checkpoint_paths]

# -----------------------------
# 3. Preprocess image
# -----------------------------
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def preprocess_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_tensor = preprocess(img)
    img_tensor = img_tensor.unsqueeze(0)  # add batch dimension
    return img_tensor

# -----------------------------
# 4. Predict with a single model
# -----------------------------
def predict_with_model(model, img_tensor):
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
        return "healthy" if pred.item() == 0 else "unhealthy"

# -----------------------------
# 5. Majority voting
# -----------------------------
def majority_vote(img_path):
    img_tensor = preprocess_image(img_path)
    results = [predict_with_model(model, img_tensor) for model in pad_models]

    print("Band-wise results:", results)

    healthy_count = results.count("healthy")
    unhealthy_count = results.count("unhealthy")

    return "healthy" if healthy_count > unhealthy_count else "unhealthy"

# -----------------------------
# 6. Test
# -----------------------------
if __name__ == "__main__":
    img_path = "data/leaf_images/unhealthy/img_1507.jpg"  # test image path
    final_result = majority_vote(img_path)
    print("Final result (majority vote):", final_result)
