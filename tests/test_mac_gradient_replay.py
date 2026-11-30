"""Verify that the backward diagnostic observes gradients without changing them."""

from dataclasses import replace

import torch

from checks.frozen_mac.episodes import memory_question
from checks.frozen_mac.gradient_replay import gradient_summary, observe_backward
from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection
from titans.training.posttraining import forward_tokens


def test_backward_observer_preserves_all_parameter_gradients(tiny_model: TitansModel) -> None:
    """Compare every phi gradient with an independent unobserved source/question pass.

    Args:
        tiny_model: Offline Llama/Qwen fixture rebuilt as frozen final-layer MAC.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, memory_layers=(1,), mac_segment_length=8),
                        connection_factory=pretrained_mac_connection)
    model.backbone.requires_grad_(False)
    model.persistent.requires_grad_(False)
    model.train()
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]])
    question = torch.tensor([[11, 12, 13, 14]])
    source = model._new_state(prefix_hidden_only=True)
    forward_tokens(model, ids, source, last_only=True)
    hidden = forward_tokens(model, question, memory_question(model, source), write=False)
    hidden.square().mean().backward()
    expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                if parameter.grad is not None}
    model.zero_grad(set_to_none=True)
    records = []
    with observe_backward(records):
        source = model._new_state(prefix_hidden_only=True)
        forward_tokens(model, ids, source, last_only=True)
        hidden = forward_tokens(model, question, memory_question(model, source), write=False)
        hidden.square().mean().backward()
    assert records and max(row['chunk'] for row in records) == 3
    assert all(row['nonfinite'] == 0 and row['norm'] is not None for row in records)
    actual = {name: parameter.grad for name, parameter in model.named_parameters()
              if parameter.grad is not None}
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.backbone.parameters())


def test_gradient_summary_handles_large_and_nonfinite_values() -> None:
    """Ensure finite FP32 norms do not overflow and nonfinite entries remain explicit."""
    large = gradient_summary(torch.tensor([1e30, -1e30], dtype=torch.float32))
    assert large['nonfinite'] == 0 and 1e30 < large['norm'] < 2e30
    failed = gradient_summary(torch.tensor([float('nan'), float('inf'), -2.]))
    assert failed['nonfinite'] == 2 and failed['norm'] is None
    assert failed['maximum_finite_absolute'] == 2.
