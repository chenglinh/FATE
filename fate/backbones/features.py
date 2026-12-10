"""Frozen visual encoders with trainable dense feature heads."""

import torch
from torch import nn
from torch.nn import functional as F

from .head import DPTHead


class FeatureEncoder(nn.Module):
    def __init__(self, backbone, weights=None):
        super().__init__()
        if backbone == "dinov3":
            from .dinov3.models.vision_transformer import DinoVisionTransformer

            self.encoder = DinoVisionTransformer(
                img_size=224,
                patch_size=16,
                in_chans=3,
                pos_embed_rope_base=100,
                pos_embed_rope_normalize_coords="separate",
                pos_embed_rope_rescale_coords=2,
                pos_embed_rope_dtype="fp32",
                embed_dim=384,
                depth=12,
                num_heads=6,
                ffn_ratio=4,
                qkv_bias=True,
                drop_path_rate=0.0,
                layerscale_init=1e-5,
                norm_layer="layernormbf16",
                ffn_layer="mlp",
                ffn_bias=True,
                proj_bias=True,
                n_storage_tokens=4,
                mask_k_bias=True,
            )
            if not weights:
                self.encoder.init_weights()
        elif backbone == "dav2":
            from .dinov2.dinov2 import DINOv2

            self.encoder = DINOv2("vits")
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            if backbone == "dav2":
                state = {
                    k.removeprefix("pretrained."): v
                    for k, v in state.items()
                    if k.startswith("pretrained.")
                }
            self.encoder.load_state_dict(state, strict=True)
        self.encoder.requires_grad_(False).eval()
        self.dpt_head = DPTHead(
            384, features=64, out_channels=[48, 96, 192, 384], lvl=-3
        )

    def forward(self, image):
        h, w = image.shape[-2:]
        with torch.no_grad():
            features = self.encoder.get_intermediate_layers(
                image,
                n=[2, 5, 8, 11],
                return_class_token=True,
            )
        size = self.encoder.patch_size
        dense = self.dpt_head(features, h // size, w // size)[0]
        return F.interpolate(
            dense, size=(h // 2, w // 2), mode="bilinear", align_corners=True
        )
