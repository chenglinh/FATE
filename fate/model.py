"""Adaptive correspondence units for dense optical flow."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbones.features import FeatureEncoder
from .backbones.refinement import RefinementTransformer
from .geometry import Padder, bilinear_sampler, coords_grid
from .grouping import (
    AssignmentNorm,
    cell_positions,
    gaussian_assignment,
    poolfeat,
    upfeat,
)
from .layers import LocalPoolAttention, ResNet18DeconvFull


class FATE(nn.Module):
    """Estimate source-to-target flow from RGB tensors in [0, 255].

    Inputs have shape B×3×H×W. Output ``flow`` has shape B×2×H×W and
    contains horizontal and vertical motion in pixels. Unit predictions and
    assignments are returned at their padded resolutions for supervision.
    """

    def __init__(
        self,
        backbone="dinov3",
        iterations=5,
        backbone_weights=None,
        pretrained_refinement=False,
        checkpoint_grouping=False,
    ):
        super().__init__()
        if (
            not isinstance(iterations, int)
            or isinstance(iterations, bool)
            or iterations < 1
        ):
            raise ValueError("iterations must be a positive integer")
        self.backbone = backbone
        self.iterations = iterations
        self.checkpoint_grouping = checkpoint_grouping
        self.factor = 112 if backbone == "dav2" else 16
        self.encoder = FeatureEncoder(backbone, backbone_weights)
        self.fnet = ResNet18DeconvFull(3, 64, full_res_dim=16)
        self.refine_net = RefinementTransformer(pretrained_refinement)
        self.spixel_conv = nn.Sequential(
            AssignmentNorm(),
            nn.Conv2d(18, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 5, 3, padding=1),
        )
        self.pool_attn = LocalPoolAttention(
            128, num_heads=4, window_factor=3, pool_strides=(2,)
        )
        self.hidden_conv = nn.Conv2d(256, 128, 1)
        self.warp_linear = nn.Conv2d(386, 128, 1)
        self.refine_transform = nn.Conv2d(256, 128, 1)
        self.flow_head = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 6, 1),
        )

    def _group(self, fn, *args):
        if self.training and self.checkpoint_grouping and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _encode(self, image):
        full, half = self.fnet(image)[:2]
        pretrained = self.encoder(image)
        position = cell_positions(
            *full.shape[-2:], device=full.device, dtype=full.dtype
        )
        position = position[None].expand(full.shape[0], -1, -1, -1)
        assignment = gaussian_assignment(
            self._group(self.spixel_conv, torch.cat([full, position], dim=1))
        )
        half_assignment = F.interpolate(
            assignment, scale_factor=0.5, mode="bilinear", align_corners=True
        )
        half_assignment = half_assignment / half_assignment.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-8)
        pooled_pretrained = self._group(poolfeat, pretrained, half_assignment, 2, 2)
        pooled_half = self._group(poolfeat, half, half_assignment, 2, 2)
        unit = self._group(
            self.pool_attn,
            torch.cat([pooled_pretrained, pooled_half], dim=1),
            torch.cat([pretrained, half], dim=1),
            2,
            True,
        )
        return unit, assignment

    def forward(self, image1, image2, iterations=None):
        if image1.shape != image2.shape or image1.ndim != 4 or image1.shape[1] != 3:
            raise ValueError("Both images must have the same B×3×H×W shape")
        iterations = self.iterations if iterations is None else iterations
        if (
            not isinstance(iterations, int)
            or isinstance(iterations, bool)
            or iterations < 1
        ):
            raise ValueError("iterations must be a positive integer")
        if min(image1.shape) < 1 or image1.device != image2.device:
            raise ValueError("Images must have nonempty dimensions and share a device")
        padder = Padder(image1.shape, factor=self.factor)
        mean = image1.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32)[
            None, :, None, None
        ]
        std = image1.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32)[
            None, :, None, None
        ]
        image1 = padder.pad(((image1.float() / 255 - mean) / std).contiguous())
        image2 = padder.pad(((image2.float() / 255 - mean) / std).contiguous())
        feature1, assignment1 = self._encode(image1)
        feature2, _ = self._encode(image2)
        state = self.hidden_conv(torch.cat([feature1, feature2], dim=1))
        b, _, h, w = feature1.shape
        flow = torch.zeros(b, 2, h, w, device=image1.device)
        grid = coords_grid(b, h, w, device=image1.device)
        unit_flows, unit_info = [], []
        for _ in range(iterations):
            flow = flow.detach()
            warped = bilinear_sampler(
                feature2, (grid + flow).detach().permute(0, 2, 3, 1)
            )
            update = self.warp_linear(torch.cat([feature1, warped, state, flow], dim=1))
            update = self.refine_net(update)
            state = self.refine_transform(torch.cat([update, state], dim=1))
            prediction = self.flow_head(state)
            flow = flow + prediction[:, :2]
            unit_flows.append(flow * 4)
            unit_info.append(prediction[:, 2:])
        dense = padder.unpad(upfeat(flow, assignment1, 4, 4) * 4)
        return {
            "flow": dense,
            "unit_flows": unit_flows,
            "unit_info": unit_info,
            "assignment": assignment1,
            "padder": padder,
        }
