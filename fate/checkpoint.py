"""Model loading and portable inference checkpoints."""

from pathlib import Path

import torch

from .model import FATE


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "backbone" in checkpoint and checkpoint["backbone"] != model.backbone:
        raise ValueError(
            f"Checkpoint uses {checkpoint['backbone']}; select the matching model configuration"
        )
    state = checkpoint.get("model", checkpoint)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    # Conventional convex-upsample weights are unused by adaptive flow readout.
    unused = {
        "upsample_weight.0.weight",
        "upsample_weight.0.bias",
        "upsample_weight.2.weight",
        "upsample_weight.2.bias",
    }
    state = {k: v for k, v in state.items() if k not in unused}
    model.load_state_dict(state, strict=True)
    return model


def load_model(path, backbone="dinov3", iterations=5, device="cuda"):
    model = FATE(backbone=backbone, iterations=iterations)
    load_weights(model, path)
    return model.to(device).eval()


def save_weights(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "backbone": model.backbone}, temporary)
    temporary.replace(path)
