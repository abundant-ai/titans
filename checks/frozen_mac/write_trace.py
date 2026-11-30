"""Observe committed memory after a fact without changing the source's write trajectory."""

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from torch import Tensor
from torch.nn import functional as F

from checks.frozen_mac.scaled_development import FACT_PATTERN
from titans import TitansModel
from titans.methods import titans as memory_method


@dataclass
class WriteSnapshot:
    """One detached fast-memory observation and the number of original updates seen."""

    chunk: int
    updates_seen: int = 0
    weights: tuple[Tensor, ...] | None = None
    token: int | None = None
    key: Tensor | None = None
    value: Tensor | None = None
    key_before: tuple[Tensor, ...] | None = None
    key_after: tuple[Tensor, ...] | None = None


def requested_fact_boundary(model: TitansModel, ids: Tensor, question: str) -> dict[str, int]:
    """Locate the first complete write chunk containing the requested person's last fact.

    Args:
        model: Candidate supplying the unchanged tokenizer and chunk size.
        ids: Exact book-interleaved source tokens, ending in a document separator.
        question: Canonical QA1 question identifying a person, without any answer.

    Returns:
        Final room-token position, fact-ending token, one-based write chunk and
        remaining source distance.
        This oracle timing metadata is used only for diagnosis, never generation
        or ordinary inference. Unsupported questions or token round trips raise.
    """
    if len(model.config.memory_layers) != 1:
        raise ValueError('This write observer is defined for a single MAC memory layer')
    requested = re.fullmatch(r'Where is (Mary|John|Sandra|Daniel)\?', question.strip())
    if requested is None:
        raise ValueError('Write timing requires the canonical development question')
    text = model.tokenizer.decode(ids[0, :-1], skip_special_tokens=False)
    facts = [match for match in re.finditer(FACT_PATTERN, text)
             if match.group().startswith(requested[1]+' ')]
    if not facts:
        raise ValueError('Requested person has no verified source fact')
    encoded = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != ids[0, :-1].tolist():
        raise ValueError('Write timing must address the actual input token sequence')
    character = facts[-1].end()-1
    tokens = [index for index, (start, end) in enumerate(encoded['offset_mapping'])
              if start <= character < end]
    if len(tokens) != 1:
        raise ValueError('Fact ending does not identify one writer token')
    room_tokens = [index for index, (start, end) in enumerate(encoded['offset_mapping'])
                   if start <= facts[-1].end()-2 < end]
    if len(room_tokens) != 1:
        raise ValueError('Final room character does not identify one writer token')
    layer = str(model.config.memory_layers[0])
    size = model.memories[layer].config.chunk_size
    return {'room_token': room_tokens[0], 'fact_end_token': tokens[0],
            'capture_chunk': math.ceil((tokens[0]+1)/size),
            'tokens_after_fact': ids.shape[1]-1-tokens[0], 'source_tokens': ids.shape[1]}


@contextmanager
def observe_write_chunk(model: TitansModel, chunk: int, *,
                        token: int | None = None) -> Iterator[WriteSnapshot]:
    """Copy a completed update while returning every original kernel result unchanged.

    Args:
        model: Exclusively owned single-layer candidate with eager memory kernels.
        chunk: Positive one-based source write chunk to observe. The caller must
            include final-chunk commitment inside this scope if it is needed.
        token: Optional zero-based source token whose actual key, value and
            before/after-chunk matrices are copied for value-fit diagnosis.

    Yields:
        An owned observation populated after the selected original write. No state,
        input, momentum or returned weight is replaced. The original kernel is
        restored on success or failure; absent chunks raise after the scope exits.
    """
    if len(model.config.memory_layers) != 1 or chunk < 1 or (token is not None and token < 0):
        raise ValueError('Write observation requires one layer and a positive chunk index')
    memory = model.memories[str(model.config.memory_layers[0])]
    if memory.config.compile_kernels:
        raise ValueError('Write observation requires the explicitly eager experiment configuration')
    original = memory_method.chunk_update
    snapshot = WriteSnapshot(chunk, token=token)

    def update(weights: tuple[Tensor, ...], momentum: tuple[Tensor, ...], keys: Tensor,
               values: Tensor, alpha: Tensor, eta: Tensor, theta: Tensor, *,
               paper: bool = False, anchor: tuple[Tensor, ...] | None = None,
               ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Run the original update, then detach a copy at the requested observation point.

        Args:
            weights: Original chunk-start matrices, never mutated by this wrapper.
            momentum: Original momentum state.
            keys: Actual projected source keys.
            values: Actual writer targets.
            alpha: Actual forgetting gates.
            eta: Actual momentum gates.
            theta: Actual inner learning rates.
            paper: Original neural-memory equation choice.
            anchor: Optional matrices that forgetting decays toward, passed through unchanged.

        Returns:
            The exact tuple returned by the original kernel, without replacement.
        """
        if keys.shape[1] != memory.config.chunk_size:
            raise AssertionError('Observed write is not one complete source chunk')
        result = original(weights, momentum, keys, values, alpha, eta, theta, paper=paper,
                          anchor=anchor)
        start = snapshot.updates_seen*memory.config.chunk_size
        if token is not None and start <= token < start+keys.shape[1]:
            offset = token-start
            snapshot.key = keys[:, offset:offset+1].detach().clone()
            snapshot.value = values[:, offset:offset+1].detach().clone()
            snapshot.key_before = tuple(value.detach().clone() for value in weights)
            snapshot.key_after = tuple(value.detach().clone() for value in result[0])
        snapshot.updates_seen += 1
        if snapshot.updates_seen == chunk:
            snapshot.weights = tuple(value.detach().clone() for value in result[0])
        return result

    with patch.object(memory_method, 'chunk_update', update):
        yield snapshot
    if snapshot.weights is None:
        raise AssertionError('Requested source write chunk was never committed')
    if token is not None and snapshot.key is None:
        raise AssertionError('Requested source token was never committed')


def read_fit(snapshot: WriteSnapshot, weights: tuple[Tensor, ...], query: Tensor, *, paper: bool = True
             ) -> dict[str, float]:
    """Measure the actual stored target and query read without affecting generation.

    Args:
        snapshot: Passive observation of the final room token's actual writer key,
            projected target, and matrices around its complete write chunk.
        weights: Matrices used by the fresh question being measured.
        query: Actual context-read query at the final prompt token, before answers.
        paper: Actual memory-network variant used by the observed model.

    Returns:
        Query/key cosine and per-feature squared errors against the writer's own
        learned target before/after its write and at question time. These are
        representation diagnostics, not answer-label losses or correctness scores.
        Paper memory additionally reports the unavoidable mean-error floors and
        checks its mean-preserving LayerNorm identity on the actual observed reads.
    """
    if (snapshot.key is None or snapshot.value is None or snapshot.key_before is None
            or snapshot.key_after is None):
        raise ValueError('Read-fit diagnosis requires an observed writer token')
    before = memory_method.mlp(snapshot.key_before, snapshot.key, paper=paper)
    after = memory_method.mlp(snapshot.key_after, snapshot.key, paper=paper)
    key_read = memory_method.mlp(weights, snapshot.key, paper=paper)
    query_read = memory_method.mlp(weights, query, paper=paper)
    result = {'query_key_cosine': float(F.cosine_similarity(query, snapshot.key, dim=-1).mean()),
              'key_mse_before_write': float((before-snapshot.value).square().mean()),
              'key_mse_after_write': float((after-snapshot.value).square().mean()),
              'key_mse_at_question': float((key_read-snapshot.value).square().mean()),
              'query_mse_at_question': float((query_read-snapshot.value).square().mean()),
              'query_key_read_mse': float((query_read-key_read).square().mean()),
              'target_norm': float(snapshot.value.norm())}
    if paper:
        result.update({
            'key_mean_mse_floor': float((snapshot.key.mean(-1)-snapshot.value.mean(-1)).square().mean()),
            'query_mean_mse_floor': float((query.mean(-1)-snapshot.value.mean(-1)).square().mean()),
            'key_mean_constraint_error': float((key_read.mean(-1)-snapshot.key.mean(-1)).abs().max()),
            'query_mean_constraint_error': float((query_read.mean(-1)-query.mean(-1)).abs().max())})
    if not all(math.isfinite(value) for value in result.values()):
        raise FloatingPointError('Nonfinite observed memory-value fit')
    return result
