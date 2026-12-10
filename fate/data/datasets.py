"""Dataset layouts and frame pairing used for training and evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..io import read_flow, read_image
from .augment import FlowAugmentor


@dataclass(frozen=True)
class Pair:
    image1: Path
    image2: Path
    flow: Path | None
    name: str
    mask: Path | None = None


class FlowDataset(Dataset):
    def __init__(self, pairs, augment=None):
        self.pairs = list(pairs)
        self.augment = augment
        if not self.pairs:
            raise FileNotFoundError(
                "No image pairs found; check the dataset root and split"
            )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        image1, image2 = read_image(pair.image1), read_image(pair.image2)
        if image1.shape != image2.shape:
            raise ValueError(f"Image dimensions differ: {pair.image1}, {pair.image2}")
        if pair.flow is None:
            flow = np.zeros((*image1.shape[:2], 2), dtype=np.float32)
            valid = np.zeros(image1.shape[:2], dtype=np.float32)
        else:
            flow, valid = read_flow(pair.flow)
            if pair.mask is not None:
                valid = (
                    1 - np.load(pair.mask, allow_pickle=False).astype(np.float32) / 100
                )
            if flow.shape[:2] != image1.shape[:2]:
                raise ValueError(f"Image and flow dimensions differ: {pair.flow}")
            if valid.shape != flow.shape[:2]:
                raise ValueError(
                    f"Validity mask dimensions differ: {pair.mask or pair.flow}"
                )
            finite = np.isfinite(flow).all(axis=-1)
            valid = (valid >= 0.5) & finite
            flow = np.where(valid[..., None], flow, 0)
        if self.augment:
            image1, image2, flow, valid = self.augment(image1, image2, flow, valid)

        def tensor(array):
            return torch.from_numpy(np.ascontiguousarray(array)).float()

        return {
            "image1": tensor(image1).permute(2, 0, 1),
            "image2": tensor(image2).permute(2, 0, 1),
            "flow": tensor(flow).permute(2, 0, 1),
            "valid": tensor(valid),
            "name": pair.name,
            "labeled": pair.flow is not None,
        }


def image_pairs(name, root, split, rendering="clean"):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    pairs = []
    if name == "sintel":
        if split not in ("training", "test") or rendering not in ("clean", "final"):
            raise ValueError(
                "Sintel requires split=training|test and rendering=clean|final"
            )
        for scene in sorted((root / split / rendering).iterdir()):
            images = sorted(scene.glob("*.png"))
            for a, b in zip(images, images[1:]):
                if int(b.stem.split("_")[-1]) != int(a.stem.split("_")[-1]) + 1:
                    raise ValueError(f"Nonadjacent Sintel frames: {a}, {b}")
                flow = root / split / "flow" / scene.name / a.with_suffix(".flo").name
                pairs.append(
                    Pair(
                        a,
                        b,
                        flow if split == "training" else None,
                        f"{scene.name}/{a.stem}",
                    )
                )
    elif name == "kitti":
        if split not in ("training", "testing"):
            raise ValueError("KITTI requires split=training|testing")
        for a in sorted((root / split / "image_2").glob("*_10.png")):
            b = a.with_name(a.name.replace("_10.png", "_11.png"))
            flow = root / split / "flow_occ" / a.name
            pairs.append(Pair(a, b, flow if split == "training" else None, a.stem))
    elif name == "chairs":
        if split not in ("training", "validation"):
            raise ValueError("FlyingChairs requires split=training|validation")
        directory = root / "FlyingChairs_release/data"
        images, flows = sorted(directory.glob("*.ppm")), sorted(directory.glob("*.flo"))
        split_file = root / "chairs_split.txt"
        if not split_file.is_file():
            raise FileNotFoundError(
                f"Download the official FlyingChairs split file to {split_file}"
            )
        labels = np.loadtxt(split_file, dtype=np.int32).reshape(-1)
        if len(images) != 2 * len(flows) or len(labels) != len(flows):
            raise ValueError(
                "FlyingChairs images, flow files, and split entries do not match"
            )
        if not np.isin(labels, [1, 2]).all():
            raise ValueError(f"Invalid FlyingChairs split labels: {split_file}")
        for i, flow in enumerate(flows):
            prefix = flow.name.removesuffix("_flow.flo")
            expected = [directory / f"{prefix}_img{j}.ppm" for j in (1, 2)]
            if images[2 * i : 2 * i + 2] != expected:
                raise ValueError(f"FlyingChairs image/flow names do not match: {flow}")
            if labels[i] == (1 if split == "training" else 2):
                pairs.append(
                    Pair(images[2 * i], images[2 * i + 1], flow, images[2 * i].stem)
                )
    elif name == "things":
        split = split.upper()
        if split not in ("TRAIN", "TEST") or rendering not in ("clean", "final"):
            raise ValueError(
                "FlyingThings3D requires split=TRAIN|TEST and rendering=clean|final"
            )
        image_root = root / f"frames_{rendering}pass" / split
        for direction in ("into_future", "into_past"):
            for directory in sorted(image_root.glob("*/*/left")):
                images = sorted(directory.glob("*.png"))
                relative = directory.relative_to(image_root).parent
                flow_dir = root / "optical_flow" / split / relative / direction / "left"
                flows = sorted(flow_dir.glob("*.pfm"))
                if len(flows) != len(images):
                    raise ValueError(
                        f"Flow/image count mismatch: {directory}, {flow_dir}"
                    )
                prefix = (
                    "OpticalFlowIntoFuture"
                    if direction == "into_future"
                    else "OpticalFlowIntoPast"
                )
                expected = [
                    flow_dir / f"{prefix}_{image.stem}_L.pfm" for image in images
                ]
                if flows != expected:
                    raise ValueError(
                        f"FlyingThings3D image/flow names do not match: {flow_dir}"
                    )
                for i in range(len(images) - 1):
                    if int(images[i + 1].stem) != int(images[i].stem) + 1:
                        raise ValueError(
                            f"Nonadjacent FlyingThings3D frames: {directory}"
                        )
                    j, k = (i, i + 1) if direction == "into_future" else (i + 1, i)
                    identifier = f"{rendering}/{relative}/{direction}/{images[j].stem}"
                    pairs.append(Pair(images[j], images[k], flows[j], identifier))
    elif name == "tartanair":
        if split != "training":
            raise ValueError(
                "TartanAir training uses all adjacent frame pairs in the supplied root"
            )
        for directory in sorted(root.glob("*/*/*/image_left")):
            images = sorted(directory.glob("*.png"))
            for a, b in zip(images, images[1:]):
                source, target = a.stem.split("_")[0], b.stem.split("_")[0]
                if int(target) != int(source) + 1:
                    continue
                prefix = directory.parent / "flow" / f"{source}_{target}"
                flow = prefix.with_name(prefix.name + "_flow.npy")
                mask = prefix.with_name(prefix.name + "_mask.npy")
                pairs.append(
                    Pair(a, b, flow, str(a.relative_to(root).with_suffix("")), mask)
                )
    else:
        raise ValueError(f"Unknown dataset: {name}")
    return pairs


def evaluation_dataset(name, root, split="training", rendering="clean"):
    return FlowDataset(image_pairs(name, root, split, rendering))


def training_dataset(stage, roots):
    name = stage.dataset
    ranges = {"tartanair": (-0.2, 0.2), "chairs": (-0.1, 1.0), "things": (-0.4, 0.8)}
    if name not in ranges:
        raise ValueError(
            f"Training supports TartanAir, FlyingChairs, and FlyingThings3D; got {name}"
        )
    lo, hi = ranges[name]
    augment = FlowAugmentor(list(stage.crop), min_scale=lo, max_scale=hi, do_flip=True)
    split = "TRAIN" if name == "things" else "training"
    renderings = ("clean", "final") if name == "things" else ("clean",)
    pairs = []
    for rendering in renderings:
        pairs.extend(image_pairs(name, roots[name], split, rendering))
    return FlowDataset(pairs, augment=augment)
