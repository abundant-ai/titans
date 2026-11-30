"""Verify that memory controls isolate the intended information paths."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from checks.frozen_mac.controls import ReadControl, initial_context, read_intervention, swap_donors
from checks.frozen_mac.episodes import committed_document, memory_question
from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection
from titans.training.posttraining import forward_tokens


@torch.no_grad()
def test_resetting_both_reads_equals_empty_across_segments(tiny_model: TitansModel) -> None:
    """Compare empty memory with both read paths reset, across multiple MAC segments.

    Args:
        tiny_model: Offline Llama/Qwen fixture rebuilt with two MAC layers.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, gate_bias=0.),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    source = model._new_state(prefix_hidden_only=True)
    document = committed_document(model, torch.tensor([[10, 11, 12, 13, 14, 15, 16]]))
    forward_tokens(model, document, source, last_only=True)
    prompt = torch.tensor([[16, 15, 14, 13, 12, 11, 10, 16, 15, 14, 13]])
    initial = model._new_state(prefix_hidden_only=True)
    expected = forward_tokens(model, prompt, initial, write=False)
    branch = memory_question(model, source)
    originals = {layer: tuple(weight.clone() for weight in state.weights)
                 for layer, state in branch.memory.items()}
    methods = {key: (connection.prepare_block, connection.finish)
               for key, connection in model.connections.items()}
    with read_intervention(model, ReadControl('both', context_initial=True, gate_initial=True)):
        actual = forward_tokens(model, prompt, branch, write=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for layer, state in branch.memory.items():
        for value, original in zip(state.weights, originals[layer], strict=True):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
    for key, connection in model.connections.items():
        assert (connection.prepare_block, connection.finish) == methods[key]
    with read_intervention(model, ReadControl('guard', gate_initial=True)):
        with pytest.raises(ValueError, match='read-only'):
            forward_tokens(model, prompt, memory_question(model, source), write=True)


def test_swap_preserves_question_and_changes_answer() -> None:
    """Check that each counterfactual donor matches the recipient's exact prompt."""
    cases = [{'id': str(index), 'document_ids': torch.tensor([[10, index]]),
              'prompt_ids': torch.tensor([[11, index % 2]]), 'target': str(index // 2)}
             for index in range(6)]
    for index, donor in enumerate(swap_donors(cases)):
        assert torch.equal(cases[index]['prompt_ids'], cases[donor]['prompt_ids'])
        assert cases[index]['target'] != cases[donor]['target']


@torch.no_grad()
def test_source_context_reset_keeps_live_writes(tiny_model: TitansModel) -> None:
    """Reset only source context reads and verify the separate live writer still changes.

    Args:
        tiny_model: Offline Llama/Qwen fixture rebuilt with one final-layer MAC.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, memory_layers=(1,), mac_segment_length=4),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    state = model._new_state(prefix_hidden_only=True)
    initial = tuple(weight.clone() for weight in state.memory[1].weights)
    connection = model.connections['1']
    original = connection.prepare_block
    with patch.object(connection, 'prepare_block', initial_context(original, allow_source_writes=True)):
        forward_tokens(model, torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19]]), state, last_only=True)
    assert connection.prepare_block == original
    assert any(not torch.equal(value, old) for value, old in zip(state.memory[1].weights, initial, strict=True))
    for value, old in zip(state._retrieval[1].weights, initial, strict=True):
        torch.testing.assert_close(value, old, rtol=0, atol=0)
