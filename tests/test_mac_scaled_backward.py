"""Check loss downscaling against an independent FP64 overflowing-recurrence reference."""

import pytest
import torch
from torch import Tensor

from checks.frozen_mac.scaled_backward import backward_with_downscaling, clip_loss_scaled_gradients


def unstable_fixed_point(parameters: Tensor, depth: int) -> Tensor:
    """Construct a finite forward fixed point with an exponentially large adjoint.

    Args:
        parameters: Two zero-valued trainable scalars in the requested precision.
        depth: Number of tanh(2*x) compositions, each with derivative two at zero.

    Returns:
        A loss equal to one, with gradient 2**depth times (3, 4). This models the
        distinction between bounded recurrent forward values and unstable credit.
    """
    value = 3*parameters[0]+4*parameters[1]
    for _ in range(depth):
        value = torch.tanh(2*value)
    return 1+value


def test_scaled_backward_matches_fp64_clipped_gradient_after_fp32_overflow() -> None:
    """Recover the true direction while preserving all 140 recurrent derivatives."""
    baseline = torch.zeros(2, dtype=torch.float32, requires_grad=True)
    assert float(unstable_fixed_point(baseline, 140).detach()) == 1.
    unstable_fixed_point(baseline, 140).backward()
    assert not torch.isfinite(baseline.grad).all()
    reference = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    unstable_fixed_point(reference, 140).backward()
    expected_norm = float(reference.grad.norm())
    expected_direction = reference.grad/expected_norm
    scaled = torch.zeros(2, dtype=torch.float32, requires_grad=True)
    scale = 2.**-32
    (unstable_fixed_point(scaled, 140)*scale).backward()
    assert torch.isfinite(scaled.grad).all()
    measured = clip_loss_scaled_gradients([scaled], scale)
    assert measured == pytest.approx(expected_norm, rel=1e-6)
    torch.testing.assert_close(scaled.grad.double(), expected_direction, rtol=1e-6, atol=1e-7)
    assert float(scaled.grad.norm()) == pytest.approx(1.)


def test_small_scaled_gradient_is_unscaled_without_clipping() -> None:
    """Preserve the ordinary gradient when its original norm is below the bound."""
    parameter = torch.zeros(2, requires_grad=True)
    scale = 2.**-16
    parameter.grad = torch.tensor([.3, .4])*scale
    norm = clip_loss_scaled_gradients([parameter], scale)
    assert norm == pytest.approx(.5)
    torch.testing.assert_close(parameter.grad, torch.tensor([.3, .4]), rtol=0, atol=0)


def test_nonfinite_scaled_gradient_raises_before_mutating_other_gradients() -> None:
    """Keep every input gradient intact when any gradient fails the finite check."""
    left, right = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    left.grad, right.grad = torch.tensor([2.]), torch.tensor([float('inf')])
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        clip_loss_scaled_gradients([left, right], 2.**-16)
    assert float(left.grad) == 2. and torch.isinf(right.grad).all()


def test_backward_retry_retains_the_full_objective_and_gradient_direction() -> None:
    """Exercise automatic retry on an overflowing full recurrence without an optimizer step."""
    parameter = torch.zeros(2, dtype=torch.float32, requires_grad=True)

    def loss_function() -> tuple[Tensor, dict[str, float]]:
        """Rebuild the same full 140-step graph and constant forward metrics.

        Returns:
            The unchanged fixed-point loss and its diagnostic depth.
        """
        return unstable_fixed_point(parameter, 140), {'depth': 140.}

    attempts = []
    value, metrics, norm = backward_with_downscaling(loss_function, [parameter], attempts=attempts)
    assert value == 1. and metrics == {'depth': 140.}
    assert [attempt['finite'] for attempt in attempts] == [False, True]
    assert attempts[-1]['loss_scale'] == 2.**-16
    assert norm == pytest.approx(5.*2.**140, rel=1e-6)
    torch.testing.assert_close(parameter.grad, torch.tensor([.6, .8]), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(parameter.detach(), torch.zeros(2), rtol=0, atol=0)
