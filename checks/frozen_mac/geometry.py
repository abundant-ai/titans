"""Measure constraints and update scales of the residual LayerNorm memory."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from titans.methods.titans import chunk_update, mlp


@dataclass(frozen=True)
class GeometryConfig:
    """Finite synthetic domain for scale and target-shift checks."""

    width: int = 128
    hidden: int = 512
    tokens: int = 16
    seeds: tuple[int, ...] = (7, 19, 31)
    value_scales: tuple[float, ...] = (0.1, 1., 4.)
    rates: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 0.001, 0.01)
    target_shift: float = 17.3


def objective(weights: tuple[Tensor, ...], keys: Tensor, values: Tensor) -> Tensor:
    """Evaluate the paper-form associative objective without averaging dimensions.

    Args:
        weights: One independent two-matrix fast memory.
        keys: Unit-norm keys from the fixed synthetic sample.
        values: Projected targets with the condition's prescribed scale.

    Returns:
        Sum of squared errors over the chunk and its channels.
    """
    return (mlp(weights, keys, paper=True)-values).square().sum()


def measure(config: GeometryConfig) -> dict[str, object]:
    """Check the mean constraint, target-shift invariance, and one-chunk descent.

    Each seed constructs a fresh Xavier-initialized memory and fixed keys. Values
    are rescaled without changing their directions. With forgetting and momentum
    zero, the optimized chunk must equal an independently differentiated batch
    gradient step. Constant shifts of every value channel must leave the inner
    weight update unchanged, since non-affine LayerNorm has zero output mean.

    Args:
        config: Explicit dimensions, seeds, value scales and tested step sizes.

    Returns:
        All measured losses and invariance errors. These are synthetic finite
        checks, not evidence that a particular scale repairs language generation.
    """
    torch.set_num_threads(1)
    rows: list[dict[str, object]] = []
    for seed in config.seeds:
        torch.manual_seed(seed)
        matrices = [torch.empty(config.hidden, config.width, dtype=torch.float64),
                    torch.empty(config.width, config.hidden, dtype=torch.float64)]
        for matrix in matrices:
            torch.nn.init.xavier_uniform_(matrix)
        weights = tuple(matrix[None].requires_grad_() for matrix in matrices)
        momentum = tuple(torch.zeros_like(weight) for weight in weights)
        keys = F.normalize(torch.randn(1, config.tokens, config.width, dtype=torch.float64), dim=-1)
        base_values = torch.randn_like(keys)
        zeros = torch.zeros(1, config.tokens, dtype=torch.float64)
        initial = mlp(weights, keys, paper=True)
        mean_error = float((initial.mean(-1)-keys.mean(-1)).detach().abs().max())
        torch.testing.assert_close(initial.mean(-1), keys.mean(-1), rtol=0, atol=1e-14)
        for scale in config.value_scales:
            values = scale*base_values
            loss = objective(weights, keys, values)
            gradient = torch.autograd.grad(loss, weights)
            unavoidable_mean_error = config.width*(keys.mean(-1)-values.mean(-1)).square().sum()
            assert loss >= unavoidable_mean_error
            for rate in config.rates:
                theta = torch.full_like(zeros, rate)
                actual, _ = chunk_update(weights, momentum, keys, values, zeros, zeros, theta,
                                         paper=True)
                expected = tuple(weight-rate*grad for weight, grad in zip(weights, gradient, strict=True))
                shifted, _ = chunk_update(weights, momentum, keys, values+config.target_shift,
                                          zeros, zeros, theta, paper=True)
                errors = []
                for got, wanted, changed in zip(actual, expected, shifted, strict=True):
                    torch.testing.assert_close(got, wanted, rtol=1e-10, atol=1e-10)
                    torch.testing.assert_close(got, changed, rtol=1e-10, atol=1e-10)
                    errors.append(float((got-changed).detach().abs().max()))
                after = objective(actual, keys, values)
                if rate == config.rates[0]:
                    assert after < loss, 'A sufficiently small negative-gradient step must descend'
                rows.append({'seed': seed, 'value_scale': scale, 'rate': rate,
                    'loss_before': float(loss.detach()), 'loss_after': float(after.detach()),
                    'mean_constraint_error': mean_error,
                    'target_shift_update_max_error': max(errors),
                    'mean_component_lower_bound': float(unavoidable_mean_error),
                    'memory_residual_rms': float((initial-keys).detach().square().mean().sqrt()),
                    'target_residual_rms': float((values-keys).square().mean().sqrt())})
    return {'config': asdict(config), 'rows': rows,
            'assertions': ['output_mean_equals_key_mean', 'uniform_target_shift_does_not_change_write',
                           'zero_forgetting_zero_momentum_equals_batch_gradient_step',
                           'smallest_rate_descends_for_all_tested_seeds_and_scales'],
            'non_claims': ['No real-Qwen feature distribution was used',
                           'No global convergence or language-quality conclusion']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = measure(GeometryConfig())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
