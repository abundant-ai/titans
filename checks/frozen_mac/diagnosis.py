"""Trace MAC representation geometry and separate source-write from query gradients."""

from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import torch
from torch import Tensor

from checks.frozen_mac.episodes import committed_document, memory_question
from titans import AnswerTokens, ConnectionContext, ConnectionPlan, TitansModel
from titans.core.protocols import MemoryModule, MemoryState
from titans.methods.titans import combine_read, mlp, project_tokens
from titans.training.posttraining import answer_loss, forward_tokens


class SourceRecord(TypedDict):
    """Source tokens whose document identity is metadata only."""

    id: str
    document_ids: Tensor


class QuestionRecord(SourceRecord):
    """A target-free inference prompt paired with one source document."""

    prompt_ids: Tensor


class TeacherRecord(SourceRecord):
    """Training-only input tokens and shifted answer labels."""

    qa_input_ids: Tensor
    qa_labels: Tensor


def recording_finish(
    original: Callable[..., Tensor], inputs: list[Tensor], writes: list[Tensor],
) -> Callable[..., Tensor]:
    """Wrap one owned MAC connection while preserving its actual write operation.

    Args:
        original: Bound MAC finish method that receives the real attention output.
        inputs: Destination for normalized residual inputs preceding attention.
        writes: Destination for the attention outputs actually sent to memory.

    Returns:
        A wrapper that records detached CPU copies and executes the original
        connection unchanged. The caller restores the method with a patch context.
    """
    def finish(context: ConnectionContext, attention: Tensor, plan: ConnectionPlan,
               memory: MemoryModule, state: MemoryState, *, write: bool) -> Tensor:
        """Record this real-token block, then perform the original MAC transition.

        Args:
            context: Real-token input supplied by the decoder runtime.
            attention: Actual frozen-attention output used by MAC's writer.
            plan: Segment-start read plan, passed through unchanged.
            memory: Current layer's neural memory module.
            state: Owned live memory receiving the original update.
            write: Original policy; false during the isolated question.

        Returns:
            Original MAC fused output, without any diagnostic intervention.
        """
        inputs.append(context.normalized.detach().cpu())
        writes.append(attention.detach().cpu())
        return original(context, attention, plan, memory, state, write=write)
    return finish


def average_cosine(vectors: Tensor) -> float:
    """Compute mean cosine over all distinct row pairs without an N-by-N matrix.

    Args:
        vectors: At least two feature vectors; leading batch/token axes are flattened.

    Returns:
        Off-diagonal pairwise cosine, or zero for an empty/singleton sample.
    """
    rows = torch.nn.functional.normalize(vectors.flatten(0, -2).double(), dim=-1)
    count = rows.shape[0]
    if count < 2:
        return 0.
    return float((rows.sum(0).square().sum()-rows.square().sum())/(count*(count-1)))


@torch.no_grad()
def representation_trace(model: TitansModel, rows: list[QuestionRecord],
                         out: Path) -> dict[str, object]:
    """Trace real source/query features and sensitivity to the stored fast matrices.

    Each source is executed once with normal MAC, then a fresh question inherits
    only its committed weights. Diagnostic projections reuse the recorded inputs
    and original parameters. They do not alter generation or change the writer.

    Args:
        model: Loaded frozen-Qwen MAC condition, in evaluation mode.
        rows: Prepared development records; labels are unused in this trace.
        out: Existing directory receiving raw CPU feature traces for reproduction.

    Returns:
        Per-layer input/key geometry, projected value scale, stored-weight changes
        and the change in context reads caused only by swapping the fast matrices.
    """
    layers = model.config.memory_layers
    collected = {layer: [] for layer in layers}
    raw = []
    for row in rows:
        inputs = {layer: [] for layer in layers}
        writes = {layer: [] for layer in layers}
        with ExitStack() as stack:
            for layer in layers:
                connection = model.connections[str(layer)]
                stack.enter_context(patch.object(connection, 'finish', recording_finish(
                    connection.finish, inputs[layer], writes[layer])))
            source = model._new_state(prefix_hidden_only=True)
            forward_tokens(model, committed_document(model, row['document_ids']), source, last_only=True)
            source_inputs = {layer: torch.cat(inputs[layer], dim=1) for layer in layers}
            source_writes = {layer: torch.cat(writes[layer], dim=1) for layer in layers}
            for layer in layers:
                inputs[layer].clear()
                writes[layer].clear()
            branch = memory_question(model, source)
            forward_tokens(model, row['prompt_ids'], branch, write=False, last_only=True)
        raw.append({'id': row['id'], 'context_inputs': source_inputs, 'write_inputs': source_writes,
                    'question_inputs': {layer: torch.cat(inputs[layer], dim=1) for layer in layers}})
        for layer in layers:
            memory = model.memories[str(layer)]
            initial = memory.initial_state()
            hidden = source_writes[layer].to(model.backbone.device)
            arguments = (memory.qkv.weight, memory.conv.weight, memory.conv.bias,
                         memory.gates.weight, memory.gates.bias, memory.config.max_inner_learning_rate)
            _, keys, values, gates, _ = project_tokens(hidden, initial.conv_tail, *arguments)
            query_input = torch.cat(inputs[layer], dim=1).to(model.backbone.device)
            query, _, _, _, _ = project_tokens(query_input, initial.conv_tail, *arguments)
            live = mlp(source.memory[layer].weights, query, paper=True)
            empty = mlp(initial.weights, query, paper=True)
            combine_args = (query_input, memory.read_norm.weight, memory.read_norm.bias,
                            memory.output.weight, memory.mix_gate.weight, memory.mix_gate.bias,
                            memory.read_norm.eps)
            actual_read = combine_read(live, *combine_args)
            empty_read = combine_read(empty, *combine_args)
            weight_delta = sum((a-b).square().sum() for a, b in zip(
                source.memory[layer].weights, initial.weights, strict=True))
            weight_norm = sum(b.square().sum() for b in initial.weights)
            initial_values = mlp(initial.weights, keys, paper=True)
            collected[layer].append({'id': row['id'],
                'context_input_rms': float(source_inputs[layer].square().mean().sqrt()),
                'write_input_rms': float(hidden.square().mean().sqrt()),
                'write_input_pair_cosine': average_cosine(hidden),
                'key_pair_cosine': average_cosine(keys),
                'projected_value_rms': float(values.square().mean().sqrt()),
                'initial_memory_output_rms': float(initial_values.square().mean().sqrt()),
                'initial_association_mse': float((initial_values-values).square().mean()),
                'relative_fast_weight_change': float((weight_delta/weight_norm).sqrt()),
                'context_read_rms': float(actual_read.square().mean().sqrt()),
                'context_read_relative_change': float((actual_read-empty_read).norm()
                                                       /actual_read.norm().clamp_min(1e-20)),
                'mean_gates': gates.mean((0, 1)).tolist()})
    torch.save(raw, out/'feature-traces.pt')
    return {str(layer): records for layer, records in collected.items()}


def write_credit(model: TitansModel, row: TeacherRecord) -> dict[str, object]:
    """Separate total phi gradients from the gradient through document fast weights.

    Args:
        model: Frozen decoder and trainable MAC phi, with no optimizer invoked.
        row: One training record with a source and a separately supervised answer.

    Returns:
        Per-layer norms of total, query-only, and their difference. The difference
        includes the learned initial-memory path. A separate write-only norm
        covers update gates and key/value projections, which read-only queries
        cannot use directly. Nonzero credit does not prove useful retrieval.
    """
    named = [(name, value) for name, value in model.named_parameters()
             if value.requires_grad and name.startswith('memories.')]
    gradients = []
    for detach in (False, True):
        source = model._new_state(prefix_hidden_only=True)
        forward_tokens(model, committed_document(model, row['document_ids']), source, last_only=True)
        branch = memory_question(model, source)
        if detach:
            for memory in branch.memory.values():
                memory.weights = tuple(value.detach() for value in memory.weights)
        value = answer_loss(model, AnswerTokens(row['qa_input_ids'], row['qa_labels']),
                            branch, write=False)
        gradients.append(torch.autograd.grad(value.value/value.weight,
                                             [value for _, value in named], allow_unused=True))
    result = {str(layer): {'total_squared': 0., 'query_squared': 0.,
                          'source_state_squared': 0., 'write_only_squared': 0.}
              for layer in model.config.memory_layers}
    for (name, parameter), full, query in zip(named, *gradients, strict=True):
        full = torch.zeros_like(parameter) if full is None else full
        query = torch.zeros_like(parameter) if query is None else query
        item = result[name.split('.')[1]]
        item['total_squared'] += float(full.square().sum())
        item['query_squared'] += float(query.square().sum())
        item['source_state_squared'] += float((full-query).square().sum())
        group = name.split('.')[2]
        width = model.memories[name.split('.')[1]].config.memory_dim
        if group == 'gates':
            selected, direct = full, query
        elif group in ('qkv', 'conv'):
            selected, direct = full[width:], query[width:]
        else:
            continue
        torch.testing.assert_close(direct, torch.zeros_like(direct), rtol=0, atol=0)
        item['write_only_squared'] += float(selected.square().sum())
    return {layer: {key.removesuffix('_squared')+'_norm': value**0.5
                    for key, value in item.items()} for layer, item in result.items()}
