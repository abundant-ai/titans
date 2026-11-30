"""Check forgetting interventions change only the declared part of the update."""

from dataclasses import replace

import pytest
import torch

from checks.frozen_mac.feedback import observe_update_dynamics
from checks.frozen_mac.forgetting import forgetting_control
from titans import TitansModel
from titans.methods import titans as memory_method
from titans.methods.titans import pretrained_mac_connection
from titans.training.posttraining import forward_tokens


@torch.no_grad()
def test_forget_bias_changes_odds_and_restores_on_error(tiny_model: TitansModel) -> None:
    """Verify the declared odds ratio and exact parameter restoration on exceptions.

    Args:
        tiny_model: Offline backbone fixture with a real neural-memory module.
    """
    memory = next(iter(tiny_model.memories.values()))
    before = {name: value.clone() for name, value in memory.state_dict().items()}
    hidden = torch.randn(1, 7, memory.gates.in_features)
    old_logits = memory.gates(hidden)
    with pytest.raises(RuntimeError, match='deliberate'):
        with forgetting_control(memory, 'forget_odds_0.01'):
            new_logits = memory.gates(hidden)
            torch.testing.assert_close(new_logits[..., 1:], old_logits[..., 1:], rtol=0, atol=0)
            torch.testing.assert_close((new_logits[..., 0]-old_logits[..., 0]).exp(),
                                       torch.full_like(old_logits[..., 0], .01))
            raise RuntimeError('deliberate')
    for name, value in memory.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


@torch.no_grad()
def test_zero_forgetting_keeps_writes_and_records_actual_gates(tiny_model: TitansModel) -> None:
    """Observe a complete source to ensure zero alpha still allows actual writes.

    Args:
        tiny_model: Offline Llama/Qwen fixture rebuilt with final-layer MAC.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, memory_layers=(1,), mac_segment_length=16),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    state = model._new_state(prefix_hidden_only=True)
    memory = model.memories['1']
    initial = tuple(value.clone() for value in state.memory[1].weights)
    original = memory_method.chunk_update
    records = []
    with observe_update_dynamics(2, 1, records), forgetting_control(memory, 'no_forgetting'):
        forward_tokens(model, torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]]), state, last_only=True)
    assert memory_method.chunk_update is original
    assert len(records) == 2
    assert all(row['mean_alpha_eta_theta'][0] == 0 for row in records)
    assert all(row['mean_alpha_eta_theta'][1] > 0 and row['mean_alpha_eta_theta'][2] > 0 for row in records)
    assert any(not torch.equal(left, right) for left, right in zip(state.memory[1].weights, initial, strict=True))
