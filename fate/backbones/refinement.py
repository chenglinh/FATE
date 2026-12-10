"""Iterative transformer refinement adapted from WAFT."""

import math

import timm
import torch
from torch import nn
from torch.nn import functional as F

from .head import DPTHead
from .patch_embed import PatchEmbed


class RefinementTransformer(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        transformer = timm.create_model(
            "vit_small_patch16_224", pretrained=pretrained, num_classes=0
        )
        self.blks = transformer.blocks
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, 384))
        self.patch_embed = PatchEmbed(
            img_size=(224, 224), patch_size=4, in_chans=128, embed_dim=384
        )
        self.dpt_head = DPTHead(
            384, features=128, out_channels=[48, 96, 192, 384], lvl=-2
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        x = self.patch_embed(x)
        if x.shape[1] == 64 and h == w:
            position = self.pos_embed
        else:
            side = math.sqrt(self.pos_embed.shape[1])
            position = (
                F.interpolate(
                    self.pos_embed.float()
                    .reshape(1, int(side), int(side), 384)
                    .permute(0, 3, 1, 2),
                    scale_factor=((h // 4) / side, (w // 4) / side),
                    mode="bicubic",
                    antialias=False,
                )
                .permute(0, 2, 3, 1)
                .reshape(1, -1, 384)
                .to(x.dtype)
            )
        x = x + position
        features = []
        for i, block in enumerate(self.blks):
            x = block(x)
            if i in (2, 5, 8, 11):
                features.append([x])
        return self.dpt_head(features, h // 4, w // 4)[0]
