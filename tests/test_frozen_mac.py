"""End-to-end frozen-decoder checks for one and multiple MAC placements."""

from dataclasses import replace
from functools import partial

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection


def double_rms_norm(hidden: Tensor, *, weight: Tensor, epsilon: float) -> Tensor:
    """Evaluate RMS normalization without the HF implementation's forced FP32 cast.

    Args:
        hidden: FP64 audit activations, including the perturbed memory contribution.
        weight: Original frozen normalization scale in FP64.
        epsilon: Unchanged normalization stabilizer.

    Returns:
        The same mathematical RMS normalization evaluated in FP64. This is used
        only for finite differences; production execution remains unchanged.
    """
    return weight * hidden * (hidden.square().mean(-1, keepdim=True)+epsilon).rsqrt()


def memory_only_loss(model: TitansModel, *, detach_source: bool = False) -> Tensor:
    """Score a fresh question after transferring only committed document matrices.

    Args:
        model: Tiny FP64 frozen decoder with one or two MAC layers.
        detach_source: Cut document-write gradients for the causal gradient control.

    Returns:
        Cross-entropy for one answer token. Document KV, retrieval snapshots,
        convolution state, momentum and partial writes never cross the boundary.
    """
    source = model._new_state()
    model._forward_tokens([10, 11, 12, 13, 14, 15, 16, 17], source, last_only=True)
    branch = model._new_state()
    for layer, memory in source.memory.items():
        assert memory.pending.shape[1] == 0
        branch.memory[layer].weights = tuple(
            value.detach().clone() if detach_source else value.clone() for value in memory.weights)
    logits = model._forward_tokens([15, 10, 16], branch, write=False, last_only=True)
    return F.cross_entropy(logits[0, -1:], torch.tensor([13]))


@pytest.mark.parametrize('layers', [(0,), (1,), (0, 1)])
def test_frozen_mac_write_credit_and_finite_difference(
    tiny_model: TitansModel, layers: tuple[int, ...],
) -> None:
    """Check write credit, an outer directional derivative, and immutable decoder weights.

    The central difference perturbs a memory input projection and reruns both the
    source writes and answer. A detached-source control isolates the gradient
    through stored matrices from direct query-side gradients. An optimizer step
    must change phi while leaving every decoder tensor bitwise identical.

    Args:
        tiny_model: Offline Llama/Qwen fixture; no pretrained model is downloaded.
        layers: Single early, single later, or two interacting MAC placements.
    """
    config = replace(tiny_model.config, memory_layers=layers, chunk_size=2,
                     mac_segment_length=4, gate_bias=0., max_inner_learning_rate=0.001)
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer, config,
                        connection_factory=pretrained_mac_connection).double()
    # HF RMSNorm casts activations to FP32 even after model.double(). That
    # quantization masks 1e-5 finite differences; promote the same formula here.
    for module in model.backbone.modules():
        if isinstance(module, (LlamaRMSNorm, Qwen2RMSNorm)):
            module.forward = partial(double_rms_norm, weight=module.weight,
                                     epsilon=module.variance_epsilon)
    model.backbone.requires_grad_(False)
    model.persistent.requires_grad_(False)
    parameters = tuple(p for p in model.shared_parameters() if p.requires_grad)
    frozen = {name: value.detach().clone() for name, value in model.backbone.state_dict().items()}
    projection = model.memories[str(layers[0])].qkv.weight
    loss = memory_only_loss(model)
    actual = torch.autograd.grad(loss, projection)[0]
    direct = torch.autograd.grad(memory_only_loss(model, detach_source=True), projection)[0]
    assert torch.isfinite(actual).all()
    width = model.memories[str(layers[0])].config.memory_dim
    # Key/value rows never affect read-only query outputs directly. Their
    # nonzero gradient therefore requires the document write trajectory.
    torch.testing.assert_close(direct[width:], torch.zeros_like(direct[width:]), rtol=0, atol=0)
    assert actual[2*width:].norm() > 1e-10
    direction = actual.detach().clone()
    direction[:2*width] = 0
    direction /= direction.norm()
    expected = (actual*direction).sum()
    original = projection.detach().clone()
    epsilon = 1e-5
    try:
        with torch.no_grad():
            projection.copy_(original + epsilon*direction)
        plus = memory_only_loss(model).detach()
        with torch.no_grad():
            projection.copy_(original - epsilon*direction)
        minus = memory_only_loss(model).detach()
    finally:
        with torch.no_grad():
            projection.copy_(original)
    measured = (plus-minus)/(2*epsilon)
    torch.testing.assert_close(measured, expected, rtol=2e-5, atol=1e-8)
    optimizer = torch.optim.SGD(parameters, lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    memory_only_loss(model).backward()
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    optimizer.step()
    assert not torch.equal(projection, original)
    for name, value in model.backbone.state_dict().items():
        torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)


def test_two_mac_layers_preserve_stream_splits(tiny_model: TitansModel) -> None:
    """Compare tokenwise and uneven block execution across multiple MAC boundaries.

    Args:
        tiny_model: Offline decoder fixture with two independent memory modules.
    """
    config = replace(tiny_model.config, mac_segment_length=4, chunk_size=2,
                     max_inner_learning_rate=0.001, gate_bias=0.)
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer, config,
                        connection_factory=pretrained_mac_connection).double()
    ids = [10, 11, 12, 13, 14, 15, 16, 17, 10, 14, 12]
    whole, split = model._new_state(), model._new_state()
    expected = model._forward_tokens(ids, whole)
    actual = torch.cat([model._forward_tokens(ids[:3], split),
                        model._forward_tokens(ids[3:5], split),
                        model._forward_tokens(ids[5:9], split),
                        model._forward_tokens(ids[9:], split)], dim=1)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    for layer in config.memory_layers:
        for left, right in zip(whole.memory[layer].tensors(), split.memory[layer].tensors(), strict=True):
            torch.testing.assert_close(left, right, rtol=1e-9, atol=1e-10)
    changed = model._forward_tokens(ids[:5]+[5]*6, model._new_state())
    torch.testing.assert_close(changed[:, :5], expected[:, :5], rtol=0, atol=0)
