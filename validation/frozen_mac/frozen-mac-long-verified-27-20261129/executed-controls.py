"""Causal memory interventions for a fixed frozen-Qwen MAC checkpoint."""

import json
import re
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import torch
from torch import Tensor

from checks.frozen_mac.episodes import committed_document
from titans import ConnectionContext, ConnectionPlan, TitansModel
from titans.core.protocols import MemoryModule, MemoryState
from titans.methods.titans import MemoryState as FastState
from titans.runtime.state import StreamState
from titans.training.posttraining import forward_tokens


class RecallCase(TypedDict):
    """A source and target-free question, with the target used only after generation."""

    id: str
    document_ids: Tensor
    prompt_ids: Tensor
    target: str


@dataclass(frozen=True)
class ReadControl:
    """Interventions applied only after document ingestion has completed."""

    name: str
    reset_layers: tuple[int, ...] = ()
    context_initial: bool = False
    gate_initial: bool = False
    swap: bool = False


def initial_context(original: Callable[..., ConnectionPlan], *,
                    allow_source_writes: bool = False) -> Callable[..., ConnectionPlan]:
    """Wrap context retrieval so its fast matrices are the learned initial matrices.

    Args:
        original: Bound MAC prepare method; its causal read history is preserved.
        allow_source_writes: Explicit diagnostic override allowing source ingestion.
            Only retrieved matrices are reset; finish still performs normal writes.
            False retains the existing read-only-question guard.

    Returns:
        A wrapper changing the retrieval snapshot, without altering the live
        matrices used by MAC's post-attention gate or the original write policy.
    """
    def prepare(context: ConnectionContext, memory: MemoryModule, state: MemoryState,
                *, retrieval: MemoryState | None, write: bool) -> ConnectionPlan:
        """Reset this retrieval cursor's matrices and execute ordinary MAC preparation.

        Args:
            context: Current real-token decoder activations.
            memory: Memory supplying its learned initial matrices.
            state: Live state, left unchanged by this intervention.
            retrieval: Snapshot with the original question-side convolution history.
            write: Original policy; true requires the explicit source-diagnostic override.

        Returns:
            Original paired MAC layout with initial-memory context reads.
        """
        if (write and not allow_source_writes) or retrieval is None:
            raise ValueError('Context intervention requires a read-only question snapshot')
        retrieval.replace(memory.initial_state().adaptable())
        return original(context, memory, state, retrieval=retrieval, write=write)
    return prepare


def initial_gate(original: Callable[..., Tensor]) -> Callable[..., Tensor]:
    """Wrap MAC fusion so only its post-attention read uses initial fast matrices.

    Args:
        original: Bound MAC finish method, retaining its original multiplicative gate.

    Returns:
        A wrapper preserving live source matrices for future context snapshots.
        Question-side convolution history advances exactly as in the original call.
    """
    def finish(context: ConnectionContext, attention: Tensor, plan: ConnectionPlan,
               memory: MemoryModule, state: MemoryState, *, write: bool) -> Tensor:
        """Read an initial-matrix copy while retaining the live source memory.

        Args:
            context: Original decoder residual and normalized input.
            attention: Actual frozen-attention output, unchanged by this wrapper.
            plan: Ordinary context-read plan.
            memory: Memory supplying learned initial matrices.
            state: Live memory whose question-side convolution history advances.
            write: Must be false; the wrapper never changes source writes.

        Returns:
            Original MAC fusion evaluated using the substituted gate read.
        """
        if write or not isinstance(state, FastState):
            raise ValueError('Gate intervention requires a read-only Titans state')
        cursor = state.copy()
        cursor.replace(memory.initial_state().adaptable())
        result = original(context, attention, plan, memory, cursor, write=False)
        state.conv_tail = cursor.conv_tail
        return result
    return finish


@contextmanager
def read_intervention(model: TitansModel, control: ReadControl) -> Iterator[None]:
    """Temporarily replace selected read paths and restore their methods on exit.

    Args:
        model: Exclusively owned model; source ingestion must happen outside this scope.
        control: Selection of context and post-attention paths to reset.

    Yields:
        A scope in which only read-only question calls are allowed.
    """
    with ExitStack() as stack:
        for connection in model.connections.values():
            if control.context_initial:
                stack.enter_context(patch.object(connection, 'prepare_block',
                                                initial_context(connection.prepare_block)))
            if control.gate_initial:
                stack.enter_context(patch.object(connection, 'finish',
                                                initial_gate(connection.finish)))
        yield


def swap_donors(cases: list[RecallCase]) -> list[int]:
    """Choose another source with the same question but a different correct answer.

    Args:
        cases: Controlled association cases with repeated target-free prompts.

    Returns:
        One deterministic donor per case. Targets select a counterfactual pair but
        never enter model input. Raises if a matched differing-answer donor is absent.
    """
    donors = []
    for index, case in enumerate(cases):
        candidates = [other for other, candidate in enumerate(cases)
                      if other != index and candidate['target'] != case['target']
                      and torch.equal(candidate['prompt_ids'], case['prompt_ids'])]
        if not candidates:
            raise ValueError(f'No matched differing-answer donor for {case["id"]}')
        donors.append(candidates[index % len(candidates)])
    return donors


def decode_readonly(model: TitansModel, prompt: Tensor,
                    state: StreamState, max_tokens: int) -> str:
    """Generate greedily from one isolated branch without any fast-weight writes.

    Args:
        model: Frozen checkpoint with the selected temporary read interventions.
        prompt: Answer-free inference tokens.
        state: Fresh question branch carrying only selected source fast matrices.
        max_tokens: Maximum generated token count, including an end-of-turn token.

    Returns:
        Decoded answer, stopping at the tokenizer's EOS or padding token.
    """
    hidden = forward_tokens(model, prompt, state, write=False, last_only=True)
    tokens = []
    stops = {model.tokenizer.eos_token_id, model.tokenizer.pad_token_id}
    for _ in range(max_tokens):
        logits = model.backbone.lm_head(hidden[:, -1]).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite controlled-generation logits')
        token = int(logits.argmax(-1))
        tokens.append(token)
        if token in stops:
            break
        hidden = forward_tokens(model, torch.tensor([[token]]), state, write=False, last_only=True)
    return model.tokenizer.decode(tokens, skip_special_tokens=True).strip()


@torch.no_grad()
def evaluate_controls(model: TitansModel, cases: list[RecallCase],
                      controls: list[ReadControl], out: Path) -> dict[str, object]:
    """Ingest each source once and compare read interventions using only its matrices.

    Source attention and every other state buffer are discarded after ingestion.
    Fast matrices are cached on CPU, restored without a dtype change into fresh
    question branches, and never updated during generation. Each control writes
    complete decoded answers to its own JSONL file. Normalized whole-answer exact
    match is the only score; swapped cases also report agreement with the donor.

    Args:
        model: Fixed frozen-Qwen MAC checkpoint, used sequentially on one device.
        cases: Prepared sources, prompts and scoring targets.
        controls: Named layer resets and read-path substitutions.
        out: Existing output directory; prediction files must not already exist.

    Returns:
        Exact counts, donor-following counts and the number of branches actually
        assigned another source's matrices for every control.
    """
    stored = []
    encoded: dict[tuple[int, ...], dict[int, tuple[Tensor, ...]]] = {}
    for case in cases:
        key = tuple(case['document_ids'][0].tolist())
        if key not in encoded:
            source = model._new_state(prefix_hidden_only=True)
            forward_tokens(model, committed_document(model, case['document_ids']), source, last_only=True)
            encoded[key] = {layer: tuple(value.detach().cpu() for value in state.weights)
                            for layer, state in source.memory.items()}
        stored.append(encoded[key])
    donors = swap_donors(cases) if any(control.swap for control in controls) else []
    results = {}
    for control in controls:
        correct, followed = 0, 0
        with (out/f'{control.name}.jsonl').open('x') as handle:
            for index, case in enumerate(cases):
                donor = donors[index] if control.swap else index
                branch = model._new_state(prefix_hidden_only=True)
                for layer, weights in stored[donor].items():
                    if layer not in control.reset_layers:
                        branch.memory[layer].weights = tuple(value.to(model.backbone.device).clone()
                                                             for value in weights)
                with read_intervention(model, control):
                    text = decode_readonly(model, case['prompt_ids'], branch, max_tokens=24)
                answer = ' '.join(re.findall(r'\w+', text.casefold()))
                hit = answer == case['target'].casefold()
                donor_hit = answer == cases[donor]['target'].casefold()
                correct += int(hit)
                followed += int(donor_hit)
                handle.write(json.dumps({'id': case['id'], 'generated': text, 'target': case['target'],
                                         'correct': hit, 'donor_id': cases[donor]['id'],
                                         'donor_target': cases[donor]['target'],
                                         'follows_donor': donor_hit})+'\n')
        results[control.name] = {'correct': correct, 'n': len(cases), 'follows_donor': followed,
                                 'swapped_sources': sum(donor != index for index, donor in enumerate(donors))
                                 if control.swap else 0}
        print('control', control.name, results[control.name], flush=True)
    return results
