"""Ensure the retention probe cannot carry facts through document attention caches."""

from dataclasses import replace

import torch

from checks.frozen_mac.retention import delayed_memory
from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection
from titans.training.posttraining import forward_tokens


@torch.no_grad()
def test_readonly_filler_preserves_only_matrices(tiny_model: TitansModel) -> None:
    """Match fact-only answers after read-only filler and check fresh branch buffers.

    Args:
        tiny_model: Offline decoder fixture, rebuilt with two MAC layers.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, gate_bias=0.),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    source = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    filler = torch.tensor([[18, 19, 20, 21, 18, 19, 20, 21]])
    facts = delayed_memory(model, source, filler[:, :0], write_filler=False)
    retained = delayed_memory(model, source, filler, write_filler=False)
    written = delayed_memory(model, source, filler, write_filler=True)
    assert not facts._retrieval and not retained._retrieval and not written._retrieval
    for branch in (facts, retained, written):
        assert branch._position == model.config.persistent_tokens
        for state in branch.memory.values():
            assert state.pending.shape[1] == 0
            assert all(torch.count_nonzero(momentum) == 0 for momentum in state.momentum)
            assert torch.count_nonzero(state.conv_tail) == 0
    question = torch.tensor([[15, 10, 16]])
    expected = forward_tokens(model, question, facts, write=False)
    actual = forward_tokens(model, question, retained, write=False)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert any(not torch.equal(value, reference)
               for layer, state in written.memory.items()
               for value, reference in zip(state.weights, retained.memory[layer].weights, strict=True))
