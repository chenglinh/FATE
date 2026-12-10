"""Native-resolution dataset evaluation and prediction export."""

import json
import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from fate.checkpoint import load_model
from fate.data.datasets import evaluation_dataset
from fate.io import save_prediction


@hydra.main(version_base="1.3", config_path="configs", config_name="evaluate")
def main(cfg: DictConfig):
    dataset = evaluation_dataset(cfg.dataset, cfg.root, cfg.split, cfg.rendering)
    total_pairs = len(dataset)
    if cfg.limit is not None:
        if cfg.limit < 1:
            raise ValueError("limit must be positive")
        dataset = Subset(dataset, range(min(cfg.limit, len(dataset))))
    model = load_model(cfg.checkpoint, device=cfg.device, **cfg.model)
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=cfg.workers,
        shuffle=False,
        pin_memory=str(cfg.device).startswith("cuda"),
    )
    image_errors, outliers, valid_count = [], 0, 0
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for batch in tqdm(loader, desc=cfg.dataset):
            flow = model(
                batch["image1"].to(cfg.device), batch["image2"].to(cfg.device)
            )["flow"]
            if not torch.isfinite(flow).all():
                raise FloatingPointError(
                    f"Non-finite prediction for {batch['name'][0]}"
                )
            if batch["labeled"].item():
                gt = batch["flow"].to(cfg.device)
                valid = batch["valid"].to(cfg.device) >= 0.5
                error = (flow - gt).square().sum(dim=1).sqrt()
                if not valid.any():
                    raise ValueError(f"No valid flow labels for {batch['name'][0]}")
                image_errors.append(error[valid].mean().item())
                outlier = (error > 3) & (
                    error / gt.square().sum(dim=1).sqrt().clamp(min=1e-8) > 0.05
                )
                outliers += (outlier & valid).sum().item()
                valid_count += valid.sum().item()
            if cfg.save_predictions or not batch["labeled"].item():
                save_prediction(
                    output_dir / "predictions" / batch["name"][0],
                    flow[0],
                    kitti=cfg.dataset == "kitti",
                )
    result = {
        "dataset": cfg.dataset,
        "split": cfg.split,
        "rendering": cfg.rendering,
        "backbone": cfg.model.backbone,
        "iterations": cfg.model.iterations,
        "pairs": len(dataset),
        "total_pairs": total_pairs,
        "complete": len(dataset) == total_pairs,
    }
    if image_errors:
        result["epe"] = float(np.mean(image_errors))
        if cfg.dataset == "kitti":
            result["fl_percent"] = 100 * outliers / valid_count
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    logging.info("%s", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
