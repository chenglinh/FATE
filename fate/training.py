"""Staged training with distributed batches and resumable checkpoints."""

import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .checkpoint import load_weights, save_weights
from .data.datasets import training_dataset
from .losses import sequence_loss
from .model import FATE

log = logging.getLogger(__name__)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def rng_state(device):
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), *state[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def save_training(
    path, model, optimizer, scheduler, cfg, stage_index, step, epoch, batch, world_size
):
    device = next(model.parameters()).device
    states = [None] * world_size
    if world_size > 1:
        dist.all_gather_object(states, rng_state(device))
    else:
        states[0] = rng_state(device)
    if not dist.is_initialized() or dist.get_rank() == 0:
        state = {
            "format_version": 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "stage_index": stage_index,
            "step": step,
            "epoch": epoch,
            "batch": batch,
            "world_size": world_size,
            "rng": states,
            "config": OmegaConf.to_container(cfg, resolve=True),
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)
    if world_size > 1:
        dist.barrier()


def train(cfg):
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(cfg.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Training supports device=cpu or device=cuda")
    if device.type == "cuda":
        if world_size > 1 and device.index is not None:
            raise ValueError(
                "Use device=cuda with torchrun; LOCAL_RANK selects the GPU"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable; select device=cpu for CPU execution"
            )
        index = device.index if device.index is not None else local_rank
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        if cfg.batch_size < world_size or cfg.batch_size % world_size:
            raise ValueError(
                "batch_size is global and must be a positive multiple of WORLD_SIZE"
            )
        if cfg.log_every < 1 or cfg.checkpoint_every < 1 or cfg.workers < 0:
            raise ValueError(
                "log_every/checkpoint_every must be positive and workers must be nonnegative"
            )
        if not cfg.recipe.stages:
            raise ValueError("The training recipe must contain at least one stage")
        for stage in cfg.recipe.stages:
            if stage.steps < 1 or len(stage.crop) != 2 or min(stage.crop) < 1:
                raise ValueError(
                    "Each stage needs positive steps and a positive [height, width] crop"
                )
        if cfg.resume and cfg.initialize:
            raise ValueError(
                "Use either resume (full training state) or initialize (model weights)"
            )
        if not cfg.resume and not cfg.initialize and not cfg.backbone_weights:
            raise ValueError("Training from initialization requires backbone_weights")
        output_dir = Path(cfg.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        latest = output_dir / "latest.pth"
        if not cfg.resume and next(output_dir.rglob("*.pth"), None) is not None:
            raise FileExistsError(
                f"Checkpoints already exist in {output_dir}; use resume or another output_dir"
            )
        seed_everything(int(cfg.seed) + rank)
        restoring = bool(cfg.resume or cfg.initialize)
        model = FATE(
            **OmegaConf.to_container(cfg.model),
            backbone_weights=None if restoring else cfg.backbone_weights,
            pretrained_refinement=not restoring,
        ).to(device)
        checkpoint = None
        if cfg.resume:
            checkpoint = torch.load(cfg.resume, map_location="cpu", weights_only=True)
            if checkpoint.get("format_version") != 1:
                raise ValueError(
                    "resume requires a training checkpoint; use initialize for weights-only files"
                )
            for key in (
                "model",
                "recipe",
                "batch_size",
                "lr",
                "weight_decay",
                "epsilon",
                "gamma",
                "clip",
                "seed",
                "workers",
                "datasets",
            ):
                current = OmegaConf.to_container(cfg, resolve=True)[key]
                if current != checkpoint["config"][key]:
                    raise ValueError(
                        f"Cannot resume with a changed {key}; use initialize to start a new schedule"
                    )
            if checkpoint["world_size"] != world_size:
                raise ValueError("Resume with the original WORLD_SIZE")
            model.load_state_dict(checkpoint["model"], strict=True)
        elif cfg.initialize:
            load_weights(model, cfg.initialize)
        parallel = (
            DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=True,
            )
            if world_size > 1
            else model
        )
        stages = cfg.recipe.stages
        start = checkpoint["stage_index"] if checkpoint else 0
        if checkpoint and (
            not 0 <= start < len(stages)
            or not 0 <= checkpoint["step"] <= stages[start].steps
            or checkpoint["epoch"] < 0
            or checkpoint["batch"] < 0
        ):
            raise ValueError("Invalid stage or data progress in resume checkpoint")
        if cfg.start_stage:
            if checkpoint:
                raise ValueError("start_stage applies to initialize, not resume")
            names = [stage.dataset for stage in stages]
            if cfg.start_stage not in names:
                raise ValueError(f"start_stage must be one of {names}")
            start = names.index(cfg.start_stage)
            if start > 0 and not cfg.initialize:
                raise ValueError("Starting at a later stage requires initialize")
        pending = stages[start:]
        if checkpoint and checkpoint["step"] >= stages[start].steps:
            pending = pending[1:]
        for stage in pending:
            root = Path(cfg.datasets[stage.dataset]).expanduser()
            if not root.is_dir():
                raise FileNotFoundError(
                    f"Dataset root for {stage.dataset} does not exist: {root}"
                )
        if rank == 0:
            OmegaConf.save(cfg, output_dir / "config.yaml")
        for stage_index in range(start, len(stages)):
            stage = stages[stage_index]
            step = checkpoint["step"] if checkpoint else 0
            if step >= stage.steps:
                if rank == 0:
                    save_weights(model, output_dir / stage.dataset / f"{step:06d}.pth")
                checkpoint = None
                continue
            seed_everything(int(cfg.seed) + rank)
            model.checkpoint_grouping = bool(stage.checkpoint_grouping)
            dataset = training_dataset(stage, cfg.datasets)
            sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                seed=int(cfg.seed),
                shuffle=True,
            )
            loader = DataLoader(
                dataset,
                batch_size=cfg.batch_size // world_size,
                sampler=sampler,
                num_workers=cfg.workers,
                pin_memory=device.type == "cuda",
                persistent_workers=cfg.workers > 0,
                drop_last=True,
                worker_init_fn=seed_worker,
            )
            if not len(loader):
                raise ValueError("Dataset is smaller than one training batch")
            optimizer = torch.optim.AdamW(
                (p for p in model.parameters() if p.requires_grad),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                eps=cfg.epsilon,
            )
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=cfg.lr,
                total_steps=stage.steps + 100,
                pct_start=0.05,
                cycle_momentum=False,
                anneal_strategy="linear",
            )
            epoch, start_batch = (
                (checkpoint["epoch"], checkpoint["batch"]) if checkpoint else (0, 0)
            )
            if start_batch > len(loader):
                raise ValueError("Resume position exceeds the current dataset; check its contents")
            if checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                restore_rng(checkpoint["rng"][rank], device)
            checkpoint = None
            model.train()
            if rank == 0:
                log.info(
                    "%s: %d pairs; step %d/%d; global batch %d",
                    stage.dataset,
                    len(dataset),
                    step,
                    stage.steps,
                    cfg.batch_size,
                )
            while step < stage.steps:
                sampler.set_epoch(epoch)
                for batch_index, batch in enumerate(loader):
                    if batch_index < start_batch:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    image1, image2, label, valid = [
                        batch[k].to(device, non_blocking=True)
                        for k in ("image1", "image2", "flow", "valid")
                    ]
                    prediction = parallel(image1, image2)
                    loss, metrics = sequence_loss(
                        prediction, label, valid, cfg.gamma, stage.assignment_only
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss at {stage.dataset} step {step + 1}"
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.clip, error_if_nonfinite=True
                    )
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    if step % cfg.log_every == 0 or step == 1 or step == stage.steps:
                        values = torch.stack(list(metrics.values()))
                        if world_size > 1:
                            dist.all_reduce(values)
                            values /= world_size
                        if rank == 0:
                            record = {
                                "stage": stage.dataset,
                                "step": step,
                                "lr": scheduler.get_last_lr()[0],
                                **dict(zip(metrics, values.tolist())),
                            }
                            log.info("%s", json.dumps(record))
                            with (output_dir / "train.jsonl").open("a") as f:
                                f.write(json.dumps(record) + "\n")
                    if step % cfg.checkpoint_every == 0 or step == stage.steps:
                        save_training(
                            latest,
                            model,
                            optimizer,
                            scheduler,
                            cfg,
                            stage_index,
                            step,
                            epoch,
                            batch_index + 1,
                            world_size,
                        )
                        if rank == 0:
                            save_weights(
                                model, output_dir / stage.dataset / f"{step:06d}.pth"
                            )
                    del prediction, loss, metrics
                    if step == stage.steps:
                        break
                start_batch = 0
                epoch += 1
            del loader, optimizer, scheduler
        if rank == 0:
            save_weights(model, output_dir / "final.pth")
            log.info("Training complete: %s", output_dir / "final.pth")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
