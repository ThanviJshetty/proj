# src/models/model_utils.py
import timm
import torch.nn as nn

def get_model(num_classes, model_name="resnet50", pretrained=True):
    """
    Create model and adapt final head to num_classes.
    Supported model_name examples: 'resnet50', 'resnet101', 'vit', or any timm name.
    """
    model_name = model_name.lower()
    try:
        if "resnet" in model_name:
            if "101" in model_name:
                m = timm.create_model("resnet101", pretrained=pretrained)
            else:
                m = timm.create_model("resnet50", pretrained=pretrained)
            # timm resnets usually have .fc
            if hasattr(m, "fc"):
                in_f = m.fc.in_features
                m.fc = nn.Linear(in_f, num_classes)
            elif hasattr(m, "classifier"):
                in_f = m.classifier.in_features
                m.classifier = nn.Linear(in_f, num_classes)
            return m
        elif "vit" in model_name:
            m = timm.create_model("vit_base_patch16_224", pretrained=pretrained)
            m.head = nn.Linear(m.head.in_features, num_classes)
            return m
        else:
            # attempt to create by exact timm name
            m = timm.create_model(model_name, pretrained=pretrained)
            # adapt known head names
            if hasattr(m, "fc"):
                m.fc = nn.Linear(m.fc.in_features, num_classes)
            elif hasattr(m, "classifier"):
                m.classifier = nn.Linear(m.classifier.in_features, num_classes)
            elif hasattr(m, "head"):
                m.head = nn.Linear(m.head.in_features, num_classes)
            return m
    except Exception as e:
        # fallback to resnet50
        m = timm.create_model("resnet50", pretrained=pretrained)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
