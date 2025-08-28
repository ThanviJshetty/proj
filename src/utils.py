import os
import torch
import json
import config

def save_checkpoint(model, optimizer, epoch, best_acc, band, backbone, extra=None):
    """
    Saves a dict with model state, optimizer state and metadata.
    """
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    fname = f"{band}_{backbone}.pt"
    path = os.path.join(config.CHECKPOINT_DIR, fname)
    payload = {
        "epoch": epoch,
        "best_acc": best_acc,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "meta": extra or {}
    }
    torch.save(payload, path)
    return path

def load_checkpoint(model, band, backbone):
    """
    Loads checkpoint for band+backbone. Returns (model, checkpoint_dict).
    Raises FileNotFoundError if missing.
    """
    fname = f"{band}_{backbone}.pt"
    path = os.path.join(config.CHECKPOINT_DIR, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    chk = torch.load(path, map_location="cpu")
    # load weights into model (caller should move model to device)
    model.load_state_dict(chk["model_state"])
    return model, chk
