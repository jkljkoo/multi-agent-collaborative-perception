"""Synthetic cooperative-perception data generation in PyTorch."""

from __future__ import annotations

import torch


def gaussian_map(
    size: int,
    generator: torch.Generator,
    n_objects: int = 5,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Create a normalized spatial feature map with Gaussian peaks.

    This preserves the NumPy experiment's data-generation rules:
    five objects by default, centers in [0.15*size, 0.85*size],
    sigma in [1.5, 4.0], and amplitude in [0.7, 1.5].
    """
    device = torch.device(device)

    yy, xx = torch.meshgrid(
        torch.arange(size, dtype=torch.float32, device=device),
        torch.arange(size, dtype=torch.float32, device=device),
        indexing="ij",
    )
    truth = torch.zeros((size, size), dtype=torch.float32, device=device)

    for _ in range(n_objects):
        cx = size * 0.15 + (size * 0.70) * torch.rand(
            (), generator=generator, device=device
        )
        cy = size * 0.15 + (size * 0.70) * torch.rand(
            (), generator=generator, device=device
        )
        sigma = 1.5 + 2.5 * torch.rand(
            (), generator=generator, device=device
        )
        amp = 0.7 + 0.8 * torch.rand(
            (), generator=generator, device=device
        )

        truth += amp * torch.exp(
            -((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2)
        )

    return truth / torch.clamp(truth.max(), min=1e-8)


def make_agents(
    truth: torch.Tensor,
    generator: torch.Generator,
    occlusion_ratio: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate the two noisy agent observations.

    Agent A gets Gaussian noise (std=0.12) and one square occlusion.
    Agent B gets Gaussian noise (std=0.18), with no occlusion.
    """
    if truth.ndim != 2:
        raise ValueError("truth must be a 2-D tensor of shape (height, width).")
    if not 0.0 <= occlusion_ratio <= 1.0:
        raise ValueError("occlusion_ratio must be in [0, 1].")

    h, w = truth.shape

    agent_a = truth + 0.12 * torch.randn(
        truth.shape,
        generator=generator,
        dtype=truth.dtype,
        device=truth.device,
    )
    agent_b = truth + 0.18 * torch.randn(
        truth.shape,
        generator=generator,
        dtype=truth.dtype,
        device=truth.device,
    )

    # Same rule as the NumPy version: square area ≈ H * W * occlusion_ratio.
    area = h * w * occlusion_ratio
    side = int(area ** 0.5)
    side = max(2, min(side, h - 1, w - 1))

    x0 = int(
        torch.randint(
            low=0,
            high=w - side,
            size=(1,),
            generator=generator,
            device=truth.device,
        ).item()
    )
    y0 = int(
        torch.randint(
            low=0,
            high=h - side,
            size=(1,),
            generator=generator,
            device=truth.device,
        ).item()
    )

    # Clone keeps `truth` unchanged, matching the NumPy behavior.
    agent_a = agent_a.clone()
    agent_a[y0:y0 + side, x0:x0 + side] *= 0.15

    return agent_a, agent_b