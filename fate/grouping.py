"""Soft pixel-to-unit pooling and unit-to-pixel flow readout.

Pooling and broadcasting follow SpixelFCN (MIT; licenses/SpixelFCN.txt).
"""

import torch
from torch import nn
from torch.nn import functional as F


class AssignmentNorm(nn.Module):
    """Normalize image features while retaining within-cell coordinates."""

    def __init__(self):
        super().__init__()
        self.norm = nn.InstanceNorm2d(16, affine=True)

    def forward(self, x):
        return torch.cat([self.norm(x[:, :16]), x[:, 16:]], dim=1)


def cell_positions(h, w, device, dtype):
    y, x = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([(x % 4) / 3, (y % 4) / 3])


def gaussian_assignment(parameters):
    """Evaluate a learned 2D Gaussian at the nine neighboring unit centers."""
    mx, my = parameters[:, :1].tanh(), parameters[:, 1:2].tanh()
    l11 = F.softplus(parameters[:, 2:3]).clamp(0.3, 4.5)
    l21 = parameters[:, 3:4]
    l22 = F.softplus(parameters[:, 4:5]).clamp(0.3, 4.5)
    dx = parameters.new_tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1])[None, :, None, None] - mx
    dy = parameters.new_tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1])[None, :, None, None] - my
    logits = -0.5 * (
        l11 * l11 * dx * dx
        + 2 * l11 * l21 * dx * dy
        + (l21 * l21 + l22 * l22) * dy * dy
    )
    return logits.softmax(dim=1)


def poolfeat(input, prob, sp_h, sp_w):
    """Pool pixel features to superpixel grid using 9-way soft assignment. Device-agnostic."""

    def feat_prob_sum(feat_sum, prob_sum, shift_feat):
        feat_sum = feat_sum + shift_feat[:, :-1, :, :]
        prob_sum = prob_sum + shift_feat[:, -1:, :, :]
        return (feat_sum, prob_sum)

    b, _, h, w = input.shape
    device = input.device
    h_shift_unit, w_shift_unit = (1, 1)
    p2d = (w_shift_unit, w_shift_unit, h_shift_unit, h_shift_unit)
    feat_ = torch.cat(
        [input, torch.ones(b, 1, h, w, device=device, dtype=input.dtype)], dim=1
    )
    prob_feat = F.avg_pool2d(
        feat_ * prob.narrow(1, 0, 1), kernel_size=(sp_h, sp_w), stride=(sp_h, sp_w)
    )
    send_to_top_left = F.pad(prob_feat, p2d, mode="constant", value=0)[
        :, :, 2 * h_shift_unit :, 2 * w_shift_unit :
    ]
    feat_sum = send_to_top_left[:, :-1, :, :].clone()
    prob_sum = send_to_top_left[:, -1:, :, :].clone()
    for k in range(1, 9):
        prob_feat = F.avg_pool2d(
            feat_ * prob.narrow(1, k, 1), kernel_size=(sp_h, sp_w), stride=(sp_h, sp_w)
        )
        if k == 1:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, 2 * h_shift_unit :, w_shift_unit:-w_shift_unit
            ]
        elif k == 2:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, 2 * h_shift_unit :, : -2 * w_shift_unit
            ]
        elif k == 3:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, h_shift_unit:-h_shift_unit, 2 * w_shift_unit :
            ]
        elif k == 4:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, h_shift_unit:-h_shift_unit, w_shift_unit:-w_shift_unit
            ]
        elif k == 5:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, h_shift_unit:-h_shift_unit, : -2 * w_shift_unit
            ]
        elif k == 6:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, : -2 * h_shift_unit, 2 * w_shift_unit :
            ]
        elif k == 7:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, : -2 * h_shift_unit, w_shift_unit:-w_shift_unit
            ]
        else:
            shift = F.pad(prob_feat, p2d, mode="constant", value=0)[
                :, :, : -2 * h_shift_unit, : -2 * w_shift_unit
            ]
        feat_sum, prob_sum = feat_prob_sum(feat_sum, prob_sum, shift)
    return feat_sum / (prob_sum + 1e-08)


def upfeat(input, prob, up_h, up_w):
    """Unpool superpixel features back to pixel grid using 9-way soft assignment. Device-agnostic."""
    b, c, h, w = input.shape
    h_shift, w_shift = (1, 1)
    p2d = (w_shift, w_shift, h_shift, h_shift)
    feat_pd = F.pad(input, p2d, mode="constant", value=0)
    out = F.interpolate(
        feat_pd[:, :, : -2 * h_shift, : -2 * w_shift],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 0, 1)
    out = out + F.interpolate(
        feat_pd[:, :, : -2 * h_shift, w_shift:-w_shift],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 1, 1)
    out = out + F.interpolate(
        feat_pd[:, :, : -2 * h_shift, 2 * w_shift :],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 2, 1)
    out = out + F.interpolate(
        feat_pd[:, :, h_shift:-w_shift, : -2 * w_shift],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 3, 1)
    out = out + F.interpolate(
        input, (h * up_h, w * up_w), mode="nearest"
    ) * prob.narrow(1, 4, 1)
    out = out + F.interpolate(
        feat_pd[:, :, h_shift:-w_shift, 2 * w_shift :],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 5, 1)
    out = out + F.interpolate(
        feat_pd[:, :, 2 * h_shift :, : -2 * w_shift],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 6, 1)
    out = out + F.interpolate(
        feat_pd[:, :, 2 * h_shift :, w_shift:-w_shift],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 7, 1)
    out = out + F.interpolate(
        feat_pd[:, :, 2 * h_shift :, 2 * w_shift :],
        size=(h * up_h, w * up_w),
        mode="nearest",
    ) * prob.narrow(1, 8, 1)
    return out
