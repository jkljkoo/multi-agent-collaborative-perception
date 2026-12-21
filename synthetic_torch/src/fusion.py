
"""Feature-fusion methods for the synthetic cooperative-perception experiment."""

from __future__ import annotations

import torch


def single_agent(agent_a: torch.Tensor) -> torch.Tensor:
    """Baseline: use Agent A's local observation only."""
    return agent_a


def full_sharing(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
) -> torch.Tensor:
    """Full communication: average the local and remote feature maps."""

    if agent_a.shape != agent_b.shape:
        raise ValueError(
            "agent_a and agent_b must have the same shape."
        )

    if agent_a.device != agent_b.device:
        raise ValueError(
            "All tensors must be on the same device."
        )

    return 0.5 * agent_a + 0.5 * agent_b


def topk_mask(
    confidence: torch.Tensor,
    keep_ratio: float,
) -> torch.Tensor:
    """Return a boolean mask for the highest-confidence locations."""

    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError("keep_ratio must be in (0, 1].")

    n = confidence.numel()

    if n == 0:
        raise ValueError("confidence must not be empty.")

    k = max(1, min(n, int(round(n * keep_ratio))))

    flat_confidence = confidence.reshape(-1)

    topk_indices = torch.topk(
        flat_confidence,
        k=k,
        largest=True,
    ).indices

    flat_mask = torch.zeros(
        n,
        dtype=torch.bool,
        device=confidence.device,
    )

    flat_mask[topk_indices] = True

    return flat_mask.reshape(confidence.shape)


def fuse_with_mask(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Average selected locations and preserve Agent A elsewhere.

    Selected locations:
        fused = 0.5 * Agent A + 0.5 * Agent B

    Unselected locations:
        fused = Agent A
    """

    if agent_a.shape != agent_b.shape:
        raise ValueError(
            "agent_a and agent_b must have the same shape."
        )

    if mask.shape != agent_a.shape:
        raise ValueError(
            "mask must have the same shape as the feature maps."
        )

    if mask.dtype != torch.bool:
        raise ValueError(
            "mask must have boolean dtype."
        )

    if (
        mask.device != agent_a.device
        or agent_b.device != agent_a.device
    ):
        raise ValueError(
            "All tensors must be on the same device."
        )

    selective = agent_a.clone()

    selective[mask] = (
        0.5 * agent_a[mask]
        + 0.5 * agent_b[mask]
    )

    return selective


def confidence_topk(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
    keep_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Select high-confidence locations using Agent B's activation magnitude.

    The selected locations are fused with Agent A.
    """

    if agent_a.shape != agent_b.shape:
        raise ValueError(
            "agent_a and agent_b must have the same shape."
        )

    if agent_a.device != agent_b.device:
        raise ValueError(
            "All tensors must be on the same device."
        )

    # Use Agent B's activation magnitude as a simplified
    # spatial confidence proxy.
    confidence = torch.abs(agent_b)

    mask = topk_mask(confidence, keep_ratio)

    selective = fuse_with_mask(
        agent_a,
        agent_b,
        mask,
    )

    return selective, mask


def random_topk(
    agent_a: torch.Tensor,
    agent_b: torch.Tensor,
    keep_ratio: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Random-TopK selective communication.

    Randomly select spatial locations under a fixed
    communication budget, then fuse selected locations.

    Selected locations:
        0.5 * Agent A + 0.5 * Agent B

    Unselected locations:
        Agent A

    Args:
        agent_a:
            Local feature map from Agent A.

        agent_b:
            Remote feature map from Agent B.

        keep_ratio:
            Fraction of spatial locations to communicate,
            in the range (0, 1].

        generator:
            Optional PyTorch random generator for reproducibility.

    Returns:
        fused:
            Feature map after selective fusion.

        mask:
            Boolean mask indicating transmitted locations.
    """

    if agent_a.shape != agent_b.shape:
        raise ValueError(
            "agent_a and agent_b must have the same shape."
        )

    if agent_a.device != agent_b.device:
        raise ValueError(
            "All tensors must be on the same device."
        )

    if not 0.0 < keep_ratio <= 1.0:
        raise ValueError(
            "keep_ratio must be in (0, 1]."
        )

    n = agent_a.numel()

    if n == 0:
        raise ValueError(
            "agent_a and agent_b must not be empty."
        )

    # Calculate the number of locations to transmit.
    k = max(
        1,
        min(n, int(round(n * keep_ratio))),
    )

    # Randomly select k different spatial positions.
    random_indices = torch.randperm(
        n,
        generator=generator,
        device=agent_a.device,
    )[:k]

    flat_mask = torch.zeros(
        n,
        dtype=torch.bool,
        device=agent_a.device,
    )

    flat_mask[random_indices] = True

    mask = flat_mask.reshape(agent_a.shape)

    # Use exactly the same fusion operation as Confidence-TopK.
    fused = fuse_with_mask(
        agent_a,
        agent_b,
        mask,
    )

    return fused, mask
