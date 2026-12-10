"""Convolutional features and local evidence aggregation."""

import torch
from torch import nn
from torch.nn import functional as F


class resconv(nn.Module):
    def __init__(self, inp, oup, k=3, s=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.GELU(),
            nn.Conv2d(inp, oup, kernel_size=k, stride=s, padding=k // 2, bias=True),
            nn.GELU(),
            nn.Conv2d(oup, oup, kernel_size=3, stride=1, padding=1, bias=True),
        )
        if inp != oup or s != 1:
            self.skip_conv = nn.Conv2d(
                inp, oup, kernel_size=1, stride=s, padding=0, bias=True
            )
        else:
            self.skip_conv = nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.skip_conv(x)


class ResNet18DeconvFull(nn.Module):
    """Convolutional feature pyramid with a full-resolution assignment branch."""

    def __init__(self, inp, oup, full_res_dim):
        super().__init__()
        self.conv0 = resconv(inp, full_res_dim, k=3, s=1)
        self.ds1 = resconv(full_res_dim, 64, k=7, s=2)
        self.conv1 = resconv(64, 64, k=3, s=1)
        self.conv2 = resconv(64, 128, k=3, s=2)
        self.conv3 = resconv(128, 256, k=3, s=2)
        self.conv4 = resconv(256, 512, k=3, s=2)
        self.up_4 = nn.ConvTranspose2d(512, 256, 2, stride=2, bias=True)
        self.proj_3 = resconv(256, 256, k=3, s=1)
        self.up_3 = nn.ConvTranspose2d(256, 128, 2, stride=2, bias=True)
        self.proj_2 = resconv(128, 128, k=3, s=1)
        self.up_2 = nn.ConvTranspose2d(128, 64, 2, stride=2, bias=True)
        self.proj_1 = resconv(64, oup, k=3, s=1)
        self.up_1 = nn.ConvTranspose2d(oup, full_res_dim, 2, stride=2, bias=True)
        self.proj_0 = resconv(full_res_dim, full_res_dim, k=3, s=1)

    def forward(self, x):
        out_0 = self.conv0(x)
        out_1 = self.ds1(out_0)
        out_1 = self.conv1(out_1)
        out_2 = self.conv2(out_1)
        out_3 = self.conv3(out_2)
        out_4 = self.conv4(out_3)
        out_3 = self.proj_3(out_3 + self.up_4(out_4))
        out_2 = self.proj_2(out_2 + self.up_3(out_3))
        out_1 = self.proj_1(out_1 + self.up_2(out_2))
        out_0 = self.proj_0(out_0 + self.up_1(out_1))
        return [out_0, out_1, out_2, out_3, out_4]


class LocalPoolAttention(nn.Module):
    """Cross-attention from pooled tokens (Q) to raw features (K/V) in a local
    spatial window, with learned per-head position bias. Both inputs have
    ``in_dim`` channels; Q/K project to ``dim`` and V projects to ``vdim``.
    A separate residual projection is used when ``in_dim`` differs from ``vdim``.
    """

    def __init__(
        self,
        dim,
        num_heads=4,
        window_factor=3,
        ffn_expansion=4,
        pool_strides=(2,),
        vdim=None,
        in_dim=None,
    ):
        super().__init__()
        self.dim = dim
        self.in_dim = in_dim or dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.window_factor = window_factor
        vdim = vdim or dim
        assert vdim % num_heads == 0
        self.vdim = vdim
        self.v_head_dim = vdim // num_heads
        self.q_proj = nn.Linear(self.in_dim, dim)
        self.k_proj = nn.Linear(self.in_dim, dim)
        self.v_proj = nn.Linear(self.in_dim, vdim)
        self.out_proj = nn.Linear(vdim, vdim)
        if self.in_dim != vdim:
            self.skip_proj = nn.Linear(self.in_dim, vdim)
        self.ffn = nn.Sequential(
            nn.Linear(vdim, vdim * ffn_expansion),
            nn.GELU(),
            nn.Linear(vdim * ffn_expansion, vdim),
        )
        self.rel_pos_bias = nn.ParameterDict(
            {
                str(window_factor * ps): nn.Parameter(
                    torch.zeros(num_heads, (window_factor * ps) ** 2)
                )
                for ps in pool_strides
            }
        )

    def forward(self, pooled, raw, pool_stride, use_residual=True):
        B, Cin, Hp, Wp = pooled.shape
        Cr = raw.shape[1]
        Hr, Wr = (raw.shape[2], raw.shape[3])
        D = self.dim
        ws = self.window_factor * pool_stride
        pad_size = (ws - pool_stride) // 2
        N = Hp * Wp
        Ws = ws * ws
        nh, hd = (self.num_heads, self.head_dim)
        vhd = self.v_head_dim
        Cv = self.vdim
        q = pooled.reshape(B, Cin, N).permute(0, 2, 1)
        q = self.q_proj(q)
        raw_flat = raw.reshape(B, Cr, Hr * Wr).permute(0, 2, 1)
        k_spatial = self.k_proj(raw_flat).permute(0, 2, 1).reshape(B, D, Hr, Wr)
        v_spatial = self.v_proj(raw_flat).permute(0, 2, 1).reshape(B, Cv, Hr, Wr)
        k_pad = F.pad(
            k_spatial, (pad_size, pad_size, pad_size, pad_size), mode="reflect"
        )
        v_pad = F.pad(
            v_spatial, (pad_size, pad_size, pad_size, pad_size), mode="reflect"
        )
        k = F.unfold(k_pad, kernel_size=ws, stride=pool_stride)
        k = k.reshape(B, D, Ws, N).permute(0, 3, 2, 1)
        v = F.unfold(v_pad, kernel_size=ws, stride=pool_stride)
        v = v.reshape(B, Cv, Ws, N).permute(0, 3, 2, 1)
        q = q.reshape(B, N, nh, hd).permute(0, 2, 1, 3)
        k = k.reshape(B, N, Ws, nh, hd).permute(0, 3, 1, 2, 4)
        v = v.reshape(B, N, Ws, nh, vhd).permute(0, 3, 1, 2, 4)
        q = q.reshape(B * nh * N, 1, hd)
        k = k.reshape(B * nh * N, Ws, hd)
        v = v.reshape(B * nh * N, Ws, vhd)
        attn_bias = self.rel_pos_bias[str(ws)][None, :, None, :].expand(B, nh, N, Ws)
        attn_bias = attn_bias.reshape(B * nh * N, 1, Ws)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=0.0
        )
        out = out.reshape(B, nh, N, vhd).permute(0, 2, 1, 3).reshape(B, N, Cv)
        out = self.out_proj(out)
        if use_residual:
            skip = pooled.reshape(B, Cin, N).permute(0, 2, 1)
            if hasattr(self, "skip_proj"):
                skip = self.skip_proj(skip)
            out = skip + out
        out = out + self.ffn(out)
        return out.permute(0, 2, 1).reshape(B, Cv, Hp, Wp)
