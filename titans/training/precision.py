"""Shared full-precision gradient operations."""

import math
from collections.abc import Iterable

import torch
from torch import Tensor


def clip_gradients(parameters: Iterable[Tensor], maximum: float = 1.0) -> float:
    """Clip a global gradient norm without overflowing finite FP32 gradients.

    Args:
        parameters: Parameters whose existing dense gradients are modified in place.
        maximum: Positive global norm limit.

    Returns:
        Pre-clipping norm as a Python float; zero if all gradients are absent or zero.

    Raises:
        ValueError: The clipping limit is invalid.
        FloatingPointError: A gradient contains a nonfinite value.
    """
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Gradient norm limit must be finite and positive")
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        return 0.0
    with torch.no_grad():
        if any(not bool(torch.isfinite(g).all()) for g in gradients):
            raise FloatingPointError("Nonfinite gradient; no optimizer step was applied")
        scale = torch.stack([g.abs().max() for g in gradients]).max()
        if scale.item() == 0:
            return 0.0
        normalized = torch.stack([(g / scale).norm() for g in gradients]).norm()
        coefficient = ((maximum / scale) / (normalized + 1e-6 / scale)).clamp(max=1)
        for gradient in gradients:
            gradient.mul_(coefficient)
        return float(scale.item()) * float(normalized.item())
