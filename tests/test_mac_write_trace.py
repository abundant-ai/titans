"""Verify write snapshots preserve complete trajectories and capture the intended prefix."""

from dataclasses import replace
from unittest.mock import patch

import torch

from checks.frozen_mac.alignment import capture_finish, capture_queries
from checks.frozen_mac.episodes import memory_question
from checks.frozen_mac.feedback import observe_update_dynamics
from checks.frozen_mac.write_trace import observe_write_chunk, read_fit
from titans import AnswerConfig, Question, TitansModel
from titans.methods import titans as memory_method
from titans.methods.titans import pretrained_mac_connection, project_tokens
from titans.training.posttraining import forward_tokens


@torch.no_grad()
def test_observer_preserves_trajectory_and_matches_prefix(tiny_model: TitansModel) -> None:
    """Compare the observed full source with independent full and causal-prefix executions.

    Args:
        tiny_model: Offline Llama/Qwen fixture with real attention and memory updates.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, memory_layers=(1,), mac_segment_length=16),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]])
    original_kernel = memory_method.chunk_update
    observed = model._new_state(prefix_hidden_only=True)
    records = []
    with observe_write_chunk(model, 1) as snapshot, observe_update_dynamics(3, 1, records):
        forward_tokens(model, ids, observed, last_only=True)
    assert memory_method.chunk_update is original_kernel
    assert snapshot.updates_seen == 3 and snapshot.weights is not None
    assert [record['chunk'] for record in records] == [1, 3]
    assert [record['window_tokens'] for record in records] == [4, 8]
    reference = model._new_state(prefix_hidden_only=True)
    forward_tokens(model, ids, reference, last_only=True)
    prefix = model._new_state(prefix_hidden_only=True)
    forward_tokens(model, ids[:, :4], prefix, last_only=True)
    for actual, expected in zip(observed.memory[1].tensors(), reference.memory[1].tensors(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for captured, expected in zip(snapshot.weights, prefix.memory[1].weights, strict=True):
        torch.testing.assert_close(captured, expected, rtol=1e-6, atol=1e-7)


@torch.no_grad()
def test_writer_value_observation_matches_prefixes_and_preserves_answer(tiny_model: TitansModel) -> None:
    """Check actual token operands, independent write boundaries and native-answer parity.

    Args:
        tiny_model: Offline Llama/Qwen fixture rebuilt with one final-layer MAC.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, memory_layers=(1,), mac_segment_length=16),
                        connection_factory=pretrained_mac_connection)
    model.eval()
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]])
    state = model._new_state(prefix_hidden_only=True)
    tail = state.memory[1].conv_tail.clone()
    memory = model.memories['1']
    connection = model.connections['1']
    writes = []
    with observe_write_chunk(model, 3, token=5) as snapshot:
        with patch.object(connection, 'finish', capture_finish(connection.finish, [], writes)):
            forward_tokens(model, ids, state, last_only=True)
    arguments = (memory.qkv.weight, memory.conv.weight, memory.conv.bias,
                 memory.gates.weight, memory.gates.bias, memory.config.max_inner_learning_rate)
    _, keys, values, _, _ = project_tokens(torch.cat(writes, 1), tail, *arguments)
    torch.testing.assert_close(snapshot.key, keys[:, 5:6], rtol=0, atol=0)
    torch.testing.assert_close(snapshot.value, values[:, 5:6], rtol=0, atol=0)
    for length, captured in ((4, snapshot.key_before), (8, snapshot.key_after), (12, snapshot.weights)):
        prefix = model._new_state(prefix_hidden_only=True)
        forward_tokens(model, ids[:, :length], prefix, last_only=True)
        for left, right in zip(captured, prefix.memory[1].weights, strict=True):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)
    branch = memory_question(model, state)
    question = Question('q', 'Where is Alice?')
    config = AnswerConfig(max_new_tokens=2, memory_policy='read_only')
    reference = model.answer(question, branch, config).text
    queries = []
    original_prepare = connection.prepare_block
    with patch.object(connection, 'prepare_block', capture_queries(original_prepare, queries)):
        observed = model.answer(question, branch, config).text
    assert observed == reference and connection.prepare_block == original_prepare
    position = len(model._question_tokens(question))-1
    query = torch.cat(queries, 1)[:, position:position+1]
    metrics = read_fit(snapshot, branch.memory[1].weights, query)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics['key_mean_constraint_error'] < 1e-6
    assert metrics['query_mean_constraint_error'] < 1e-6
    assert metrics['key_mse_at_question']+1e-6 >= metrics['key_mean_mse_floor']
    assert metrics['query_mse_at_question']+1e-6 >= metrics['query_mean_mse_floor']
