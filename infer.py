"""Estimate flow for a pair of images or an ordered image sequence."""

import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from fate.checkpoint import load_model
from fate.io import image_tensor, save_prediction


@hydra.main(version_base="1.3", config_path="configs", config_name="infer")
def main(cfg: DictConfig):
    if cfg.input_dir:
        if cfg.image1 or cfg.image2:
            raise ValueError("Specify input_dir or image1/image2, not both")
        files = sorted(p for p in Path(cfg.input_dir).glob(cfg.pattern) if p.is_file())
        if len(files) < 2:
            raise ValueError(
                "The input directory must contain at least two matching images"
            )
        pairs = list(zip(files, files[1:]))
    else:
        if not cfg.image1 or not cfg.image2:
            raise ValueError("Specify image1 and image2, or input_dir")
        pairs = [(Path(cfg.image1), Path(cfg.image2))]
    destinations = [Path(cfg.output_dir) / f"{a.stem}_to_{b.stem}" for a, b in pairs]
    outputs = [
        p.parent / (p.name + ext) for p in destinations for ext in (".flo", ".png")
    ]
    resolved = [p.resolve() for p in outputs]
    inputs = {p.resolve() for pair in pairs for p in pair}
    if len(set(resolved)) != len(resolved) or inputs.intersection(resolved):
        raise ValueError("Output names collide with each other or with an input image")
    model = load_model(cfg.checkpoint, device=cfg.device, **cfg.model)
    with torch.inference_mode():
        for (a, b), destination in zip(pairs, destinations):
            flow = model(
                image_tensor(a).to(cfg.device), image_tensor(b).to(cfg.device)
            )["flow"][0]
            save_prediction(destination, flow)
            logging.info("Saved %s.flo and %s.png", destination, destination)


if __name__ == "__main__":
    main()
