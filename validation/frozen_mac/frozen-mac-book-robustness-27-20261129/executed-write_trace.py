"""Observe committed memory after a fact without changing the source's write trajectory."""

import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from torch import Tensor

from checks.frozen_mac.scaled_development import FACT_PATTERN
from titans import TitansModel
from titans.methods import titans as memory_method


@dataclass
class WriteSnapshot:
    """One detached fast-memory observation and the number of original updates seen."""

    chunk: int
    updates_seen: int = 0
    weights: tuple[Tensor, ...] | None = None


def requested_fact_boundary(model: TitansModel, ids: Tensor, question: str) -> dict[str, int]:
    """Locate the first complete write chunk containing the requested person's last fact.

    Args:
        model: Candidate supplying the unchanged tokenizer and chunk size.
        ids: Exact book-interleaved source tokens, ending in a document separator.
        question: Canonical QA1 question identifying a person, without any answer.

    Returns:
        Fact-ending token, one-based write chunk and remaining source distance.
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
    layer = str(model.config.memory_layers[0])
    size = model.memories[layer].config.chunk_size
    return {'fact_end_token': tokens[0], 'capture_chunk': math.ceil((tokens[0]+1)/size),
            'tokens_after_fact': ids.shape[1]-1-tokens[0], 'source_tokens': ids.shape[1]}


@contextmanager
def observe_write_chunk(model: TitansModel, chunk: int) -> Iterator[WriteSnapshot]:
    """Copy a completed update while returning every original kernel result unchanged.

    Args:
        model: Exclusively owned single-layer candidate with eager memory kernels.
        chunk: Positive one-based source write chunk to observe. The caller must
            include final-chunk commitment inside this scope if it is needed.

    Yields:
        An owned observation populated after the selected original write. No state,
        input, momentum or returned weight is replaced. The original kernel is
        restored on success or failure; absent chunks raise after the scope exits.
    """
    if len(model.config.memory_layers) != 1 or chunk < 1:
        raise ValueError('Write observation requires one layer and a positive chunk index')
    memory = model.memories[str(model.config.memory_layers[0])]
    if memory.config.compile_kernels:
        raise ValueError('Write observation requires the explicitly eager experiment configuration')
    original = memory_method.chunk_update
    snapshot = WriteSnapshot(chunk)

    def update(weights: tuple[Tensor, ...], momentum: tuple[Tensor, ...], keys: Tensor,
               values: Tensor, alpha: Tensor, eta: Tensor, theta: Tensor, *,
               paper: bool = False) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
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

        Returns:
            The exact tuple returned by the original kernel, without replacement.
        """
        if keys.shape[1] != memory.config.chunk_size:
            raise AssertionError('Observed write is not one complete source chunk')
        result = original(weights, momentum, keys, values, alpha, eta, theta, paper=paper)
        snapshot.updates_seen += 1
        if snapshot.updates_seen == chunk:
            snapshot.weights = tuple(value.detach().clone() for value in result[0])
        return result

    with patch.object(memory_method, 'chunk_update', update):
        yield snapshot
    if snapshot.weights is None:
        raise AssertionError('Requested source write chunk was never committed')
