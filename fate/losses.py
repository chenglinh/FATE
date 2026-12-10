"""Joint supervision of unit flow, pixel assignments, and motion structure."""

import math

import torch
from torch.nn import functional as F

from .grouping import poolfeat, upfeat


def masked_mean(value, valid):
    weight = torch.where(
        torch.isfinite(value.detach()), valid.to(value.dtype), 0
    ).clamp(0, 1)
    value = torch.where(torch.isfinite(value.detach()), value, 0)
    return (value * weight).sum() / weight.sum().clamp(min=1e-8)


def unit_nll(prediction, label, info):
    weight = info[:, :2]
    log_scale = torch.stack([info[:, 2].clamp(0, 10), info[:, 3].clamp(0, 0)], dim=1)
    distance = (label - prediction).abs().unsqueeze(2) * torch.exp(
        -log_scale
    ).unsqueeze(1)
    component = weight - math.log(2) - log_scale
    return torch.logsumexp(weight, dim=1, keepdim=True) - torch.logsumexp(
        component[:, None] - distance, dim=2
    )


def selected_neighbors(value, indices):
    """Gather the selected unit predictions for every full-resolution pixel."""
    b, c, h, w = value.shape
    padded = F.pad(value, (1, 1, 1, 1))
    result = value.new_zeros(b, indices.shape[1], c, *indices.shape[-2:])
    for k in range(9):
        y, x = divmod(k, 3)
        neighbor = F.interpolate(
            padded[:, :, y : y + h, x : x + w], scale_factor=4, mode="nearest"
        )
        result = torch.where((indices == k)[:, :, None], neighbor[:, None], result)
    return result


def assignment_nll(assignment, label, prediction, info):
    probability, indices = assignment.topk(4, dim=1)
    probability = probability / probability.sum(dim=1, keepdim=True).clamp(min=1e-8)
    prediction = selected_neighbors(prediction, indices)
    info = selected_neighbors(info, indices)
    weight = info[:, :, :2]
    log_scale = torch.stack(
        [info[:, :, 2].clamp(0, 10), info[:, :, 3].clamp(0, 0)], dim=2
    )
    log_weight = weight - torch.logsumexp(weight, dim=2, keepdim=True)
    distance = (label[:, None] - prediction).abs().unsqueeze(3) * torch.exp(
        -log_scale
    ).unsqueeze(2)
    component = (
        probability.clamp(min=1e-8).log()[:, :, None, None]
        + log_weight[:, :, None]
        - math.log(2)
        - log_scale[:, :, None]
        - distance
    )
    b, n, d, m, h, w = component.shape
    return -torch.logsumexp(
        component.permute(0, 2, 4, 5, 1, 3).reshape(b, d, h, w, n * m), dim=-1
    )


def sequence_loss(output, label, valid, gamma=0.85, assignment_only=True):
    """The assignment objective treats unit predictions as given by default.

    ``assignment_only=False`` enables joint gradients for the initial Chairs
    stage of the Chairs→Things recipe. Unit labels always use fixed assignments.
    """
    padder, assignment = output["padder"], output["assignment"]
    finite = torch.isfinite(label).all(dim=1)
    valid = (valid >= 0.5) & finite & (label.square().sum(dim=1).sqrt() < 40000)
    label = torch.where(valid[:, None], label, 0)
    padded_label = padder.pad(label, mode="replicate")
    padded_valid = padder.pad(valid[:, None].float())
    fixed_assignment = assignment.detach()
    unit_valid = poolfeat(padded_valid, fixed_assignment, 4, 4)
    unit_label = poolfeat(
        padded_label * padded_valid, fixed_assignment, 4, 4
    ) / unit_valid.clamp(min=1e-6)
    unit_loss = label.sum() * 0
    assign_loss = label.sum() * 0
    count = len(output["unit_flows"])
    for i, (flow, info) in enumerate(zip(output["unit_flows"], output["unit_info"])):
        weight = gamma ** (count - i - 1)
        unit_loss = unit_loss + weight * masked_mean(
            unit_nll(flow, unit_label, info), unit_valid
        )
        if assignment_only:
            flow, info = flow.detach(), info.detach()
        pixel_nll = padder.unpad(assignment_nll(assignment, padded_label, flow, info))
        assign_loss = assign_loss + weight * masked_mean(pixel_nll, valid[:, None])
    pooled_valid = poolfeat(padded_valid, assignment, 4, 4)
    pooled_label = poolfeat(
        padded_label * padded_valid, assignment, 4, 4
    ) / pooled_valid.clamp(min=1e-6)
    reconstructed = upfeat(pooled_label, assignment, 4, 4)
    distance = torch.norm(reconstructed - padded_label, p=2, dim=1, keepdim=True)
    error = (distance * distance + 1e-6).sqrt() - 1e-3
    flow_loss = masked_mean(padder.unpad(error), valid[:, None])
    total = unit_loss + assign_loss + flow_loss
    return total, {
        "loss": total.detach(),
        "unit": unit_loss.detach(),
        "assignment": assign_loss.detach(),
        "flow": flow_loss.detach(),
    }
