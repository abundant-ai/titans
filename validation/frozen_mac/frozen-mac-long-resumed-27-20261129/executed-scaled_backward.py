"""Recover globally clipped gradient directions after backward-only loss downscaling."""

import gc
import math
from collections.abc import Callable, Iterable, Sequence

import torch
from torch import Tensor

from titans.training.precision import clip_gradients


def clip_loss_scaled_gradients(parameters: Iterable[Tensor], loss_scale: float,
                               maximum: float = 1.) -> float:
    """Unscale and globally clip without materializing overflowing unscaled gradients.

    For g_s = s*g, clipping g to norm C gives g_s*min(1/s, C/||g_s||).
    When clipping is needed, divide by the largest scaled-gradient magnitude first,
    then multiply by C/||g_s/peak||. This avoids both unscaled-gradient overflow and
    underflow of a single tiny clipping coefficient. Forward computation and the
    differentiated objective remain unchanged apart from the declared scalar.

    Args:
        parameters: Tensors whose dense gradients came from loss_scale times the loss.
        loss_scale: Finite positive backward multiplier no larger than one, normally
            a power of two. It must remain normal in every gradient's storage dtype.
        maximum: Positive finite norm bound for the original, unscaled gradient.

    Returns:
        Original global norm computed with scaled reductions and FP64 scalar
        arithmetic. Finite gradients are replaced in place by the unscaled clipped
        values. Missing/all-zero gradients return zero. Nonfinite gradients or
        unsupported scales raise before any gradient is changed.
    """
    if not math.isfinite(loss_scale) or not 0 < loss_scale <= 1:
        raise ValueError('Backward loss scale must be finite and in (0, 1]')
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('Gradient clipping bound must be finite and positive')
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.
    with torch.no_grad():
        if any(loss_scale < torch.finfo(gradient.dtype).tiny for gradient in gradients):
            raise ValueError('Loss scale is subnormal in gradient storage dtype')
        if any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
            raise FloatingPointError('Nonfinite scaled gradient; no clipping was applied')
        peak = torch.stack([gradient.abs().max() for gradient in gradients]).max()
        if float(peak) == 0:
            return 0.
        normalized = torch.stack([(gradient/peak).double().square().sum()
                                  for gradient in gradients]).sum().sqrt()
        original_norm = float(peak)*float(normalized)/loss_scale
        if not math.isfinite(original_norm):
            raise FloatingPointError('Unscaled gradient norm exceeds FP64 scalar range')
        for gradient in gradients:
            if original_norm > maximum:
                gradient.div_(peak).mul_(maximum/float(normalized))
            else:
                gradient.div_(loss_scale)
    return original_norm


def backward_with_downscaling(loss_function: Callable[[], tuple[Tensor, dict[str, float]]],
                              parameters: Sequence[Tensor], *,
                              attempts: list[dict[str, object]], maximum: float = 1.
                              ) -> tuple[float, dict[str, float], float]:
    """Retry only overflowing backward passes while preserving the complete objective.

    Args:
        loss_function: Deterministic, fresh-graph forward calculation. It must not
            update shared parameters or sample different examples on a retry.
        parameters: Owned phi tensors whose gradients will be globally clipped.
        attempts: Caller-owned log of each scale, loss and finite-gradient outcome.
        maximum: Original global gradient norm bound.

    Returns:
        Unscaled loss, its forward metrics and original global gradient norm. The
        successful clipped gradients remain on parameters; no optimizer step is
        performed. Ordinary finite passes use the existing clipping implementation.
        Retries use scales 2^-16, 2^-32 and 2^-64, retain every recurrent derivative,
        require bit-identical forward loss, and reject an all-zero recovered gradient.
    """
    reference_loss = None
    for scale in (1., 2.**-16, 2.**-32, 2.**-64):
        for parameter in parameters:
            parameter.grad = None
        loss, metrics = loss_function()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Loss downscaling cannot repair a nonfinite forward loss')
        value = float(loss.detach())
        if reference_loss is None:
            reference_loss = value
        elif value != reference_loss:
            raise AssertionError('Backward retry changed the unscaled forward loss')
        (loss*scale).backward()
        finite = all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                     for parameter in parameters)
        item = {'loss_scale': scale, 'loss': value, 'finite': finite}
        attempts.append(item)
        del loss
        if finite:
            norm = (clip_gradients(parameters, maximum) if scale == 1.
                    else clip_loss_scaled_gradients(parameters, scale, maximum))
            if scale != 1. and norm == 0:
                raise FloatingPointError('Loss downscaling erased an overflowing gradient')
            item['unscaled_gradient_norm'] = norm
            return value, metrics, norm
        gc.collect()
    raise FloatingPointError('Nonfinite gradients at every declared backward loss scale')
