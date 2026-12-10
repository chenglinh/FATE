"""RGB images and optical flow in Middlebury, KITTI, and NumPy formats."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .flow_viz import flow_to_image


def read_image(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def image_tensor(path):
    return torch.from_numpy(read_image(path)).permute(2, 0, 1).float()[None]


def read_flow(path):
    path = Path(path)
    if path.suffix == ".flo":
        with path.open("rb") as f:
            if f.read(4) != b"PIEH":
                raise ValueError(f"Invalid Middlebury flow: {path}")
            w, h = np.fromfile(f, "<i4", count=2)
            flow = np.fromfile(f, "<f4").reshape(h, w, 2)
    elif path.suffix == ".pfm":
        with path.open("rb") as f:
            header = f.readline().decode().strip()
            if header != "PF":
                raise ValueError(f"Expected a three-channel PFM flow: {path}")
            w, h = map(int, f.readline().decode().split())
            scale = float(f.readline().decode())
            flow = np.fromfile(f, "<f4" if scale < 0 else ">f4").reshape(h, w, 3)
            flow = np.flipud(flow)[..., :2].astype(np.float32)
    elif path.suffix == ".png":
        encoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if (
            encoded is None
            or encoded.dtype != np.uint16
            or encoded.ndim != 3
            or encoded.shape[-1] != 3
        ):
            raise ValueError(f"Invalid KITTI flow: {path}")
        encoded = encoded[..., ::-1].astype(np.float32)
        return (encoded[..., :2] - 32768) / 64, encoded[..., 2] > 0
    elif path.suffix == ".npy":
        flow = np.load(path, allow_pickle=False).astype(np.float32)
    else:
        raise ValueError(f"Unsupported flow format: {path.suffix}")
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Expected H×W×2 flow, got {flow.shape}: {path}")
    valid = np.isfinite(flow).all(axis=-1) & (np.abs(flow) < 1000).all(axis=-1)
    return flow, valid


def write_flow(path, flow):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flow = np.asarray(flow, dtype=np.float32)
    if flow.ndim != 3 or flow.shape[-1] != 2 or not np.isfinite(flow).all():
        raise ValueError("Flow must be a finite H×W×2 array")
    with path.open("wb") as f:
        f.write(b"PIEH")
        np.array([flow.shape[1], flow.shape[0]], dtype="<i4").tofile(f)
        flow.astype("<f4").tofile(f)


def save_prediction(path, flow, kitti=False):
    """Write a .flo array and RGB flow visualization, optionally KITTI PNG."""
    path = Path(path)
    if isinstance(flow, torch.Tensor):
        flow = flow.detach().float().cpu().permute(1, 2, 0).numpy()
    write_flow(path.parent / (path.name + ".flo"), flow)
    Image.fromarray(flow_to_image(flow)).save(path.parent / (path.name + ".png"))
    if kitti:
        encoded = np.concatenate(
            [flow * 64 + 32768, np.ones_like(flow[..., :1])], axis=-1
        )
        encoded = encoded.clip(0, 65535).astype(np.uint16)[..., ::-1]
        destination = path.parent / "kitti" / (path.name + ".png")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), encoded):
            raise OSError(f"Could not write {destination}")
