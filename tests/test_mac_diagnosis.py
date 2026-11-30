"""Check that the interface diagnostic observes MAC without changing its behavior."""

from dataclasses import replace
from pathlib import Path

import torch

from checks.frozen_mac.diagnosis import average_cosine, representation_trace, write_credit
from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection


def test_trace_is_observational(tiny_model: TitansModel, tmp_path: Path) -> None:
    """Trace both memory layers and verify parameters and bound methods are unchanged.

    Args:
        tiny_model: Offline Llama/Qwen fixture, rebuilt with two MAC connections.
        tmp_path: Isolated destination for the diagnostic's raw feature tensors.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, gate_bias=0., max_inner_learning_rate=0.001),
                        connection_factory=pretrained_mac_connection)
    model.persistent.requires_grad_(False)
    parameters = {name: value.detach().clone() for name, value in model.state_dict().items()}
    methods = {key: connection.finish for key, connection in model.connections.items()}
    source = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    prompt = torch.tensor([[15, 10, 16]])
    row = {'id': 'diagnostic', 'document_ids': source, 'prompt_ids': prompt}
    trace = representation_trace(model, [row], tmp_path)
    assert set(trace) == {'0', '1'}
    for layer, values in trace.items():
        assert len(values) == 1
        assert values[0]['relative_fast_weight_change'] > 0
        assert values[0]['context_read_relative_change'] > 0
        assert -1 <= values[0]['key_pair_cosine'] <= 1
        assert model.connections[layer].finish == methods[layer]
    teacher = {'id': 'diagnostic', 'document_ids': source, 'qa_input_ids': prompt,
               'qa_labels': torch.tensor([[-100, -100, 13]])}
    gradients = write_credit(model, teacher)
    assert all(item['write_only_norm'] > 0 for item in gradients.values())
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)
    raw = torch.load(tmp_path/'feature-traces.pt', weights_only=True)
    for layer in (0, 1):
        assert raw[0]['write_inputs'][layer].shape == (1, 8, 16)
        assert raw[0]['question_inputs'][layer].shape == (1, 3, 16)


def test_pair_cosine_with_zero_vectors() -> None:
    """Compare the scalar reduction with an explicit off-diagonal cosine matrix."""
    vectors = torch.tensor([[1., 0.], [0., 1.], [0., 0.], [-1., 0.]])
    unit = torch.nn.functional.normalize(vectors.double(), dim=-1)
    matrix = unit @ unit.T
    expected = matrix[~torch.eye(4, dtype=torch.bool)].mean().item()
    assert abs(average_cosine(vectors)-expected) < 1e-14
