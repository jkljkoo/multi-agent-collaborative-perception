"""Evaluation metrics for the synthetic cooperative-perception experiment."""

from __future__ import annotations

import torch


def mse_to_ground_truth(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
) -> float:
    """Mean squared error, consistent with NumPy's mean((pred - truth) ** 2)."""
    if prediction.shape != ground_truth.shape:
        raise ValueError("prediction and ground_truth must have the same shape.")

    return float(torch.mean((prediction - ground_truth) ** 2).item())


def communication_ratio(mask: torch.Tensor) -> float:
    """Fraction of spatial locations transmitted by selective communication."""
    if mask.numel() == 0:
        raise ValueError("mask must not be empty.")

    return float(mask.to(torch.float32).mean().item())