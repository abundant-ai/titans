"""Separate source-read feedback from direct write interference on long development text."""

import gc
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from checks.frozen_mac.checkpoint import load_adapter
from checks.frozen_mac.controls import initial_context
from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.study import tensor_digest
from checks.frozen_mac.verification import exact_answer
from checks.frozen_mac.write_trace import observe_write_chunk, requested_fact_boundary
from titans import AnswerConfig, Question
from titans.methods import titans as memory_method
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution


@contextmanager
def observe_update_dynamics(total_chunks: int, fact_chunk: int,
                            records: list[dict[str, object]]) -> Iterator[None]:
    """Record norms and gate averages while returning all original write results.

    Args:
        total_chunks: Expected complete source chunks including final commitment.
        fact_chunk: Chunk immediately after the requested fact used by the snapshot.
        records: Destination for observations every 32 chunks, at the fact, and at end.

    Yields:
        A passive eager-kernel observation scope. Gate accumulators belong only to
        this observer. Model weights, momentum, inputs and outputs are never changed.
    """
    original = memory_method.chunk_update
    count = 0
    window_tokens = 0
    totals: Tensor | None = None

    def update(weights: tuple[Tensor, ...], momentum: tuple[Tensor, ...], keys: Tensor,
               values: Tensor, alpha: Tensor, eta: Tensor, theta: Tensor, *,
               paper: bool = False, anchor: tuple[Tensor, ...] | None = None,
               ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Run one original update and occasionally summarize its unchanged tensors.

        Args:
            weights: Original fast matrices at chunk start.
            momentum: Original momentum matrices.
            keys: Projected source keys.
            values: Actual writer targets.
            alpha: Forgetting gates for this chunk.
            eta: Momentum gates for this chunk.
            theta: Inner learning rates for this chunk.
            paper: Original memory-network equation choice.
            anchor: Optional matrices that forgetting decays toward, passed through unchanged.

        Returns:
            The exact original kernel result; diagnostics retain only Python scalars.
        """
        nonlocal count, window_tokens, totals
        result = original(weights, momentum, keys, values, alpha, eta, theta, paper=paper,
                          anchor=anchor)
        count += 1
        values_sum = torch.stack((alpha.sum(), eta.sum(), theta.sum()))
        totals = values_sum if totals is None else totals+values_sum
        window_tokens += alpha.numel()
        if count % 32 == 0 or count in (fact_chunk, total_chunks):
            records.append({'chunk': count, 'tokens_written': count*keys.shape[1],
                            'window_tokens': window_tokens,
                            'mean_alpha_eta_theta': (totals/window_tokens).tolist(),
                            'weight_norms': [float(value.norm()) for value in result[0]],
                            'momentum_norms': [float(value.norm()) for value in result[1]]})
            totals = None
            window_tokens = 0
        return result

    with patch.object(memory_method, 'chunk_update', update):
        yield
    if count != total_chunks:
        raise AssertionError('Observed write count differs from the exact committed source length')


@torch.no_grad()
def run_feedback(name: str, source: str, reference: str) -> dict[str, object]:
    """Compare the original trajectory with initial-memory context reads during ingestion.

    Load the fixed candidate and all predeclared scaled development cases. In the
    baseline, source execution is unchanged and must reproduce both saved answers.
    In the diagnostic condition, only source context retrieval uses initial memory;
    normal writes, post-write fusion and the complete source input remain enabled.
    Both conditions answer from actual stored matrices with normal MAC reads.
    This ablation is not an inference fix and is not used for reserved evaluation.

    Args:
        name: New /runs-relative directory for raw predictions and write diagnostics.
        source: Completed frozen-Qwen single-final-layer MAC candidate.
        reference: Completed robustness run with matching source adapter and the
            original full-memory and after-fact answers for these exact cases.

    Returns:
        Original/ablation scores, paired early/full answers, write norms and gate
        trajectories, baseline reproduction and unchanged decoder/phi hashes.
    """
    root = Path('/runs')/name
    root.mkdir()
    model, previous = load_adapter(Path('/runs')/source)
    if tuple(model.config.memory_layers) != (len(model.backbone.model.layers)-1,):
        raise ValueError('This feedback isolation requires one MAC at the final decoder layer')
    reference_root = Path('/runs')/reference
    expected_report = json.loads((reference_root/'result.json').read_text())
    adapter_sha = hashlib.sha256((Path('/runs')/source/'adapter.pt').read_bytes()).hexdigest()
    if expected_report['source_adapter_sha256'] != adapter_sha:
        raise ValueError('Reference uses a different phi checkpoint')
    expected = {(row['id'], row['mode']): row['generated'] for row in
                (json.loads(line) for line in (reference_root/'predictions.jsonl').read_text().splitlines())
                if row['variant'] == 'canonical' and row['split'].startswith('scaled')}
    cases = [row for factor in (8, 32) for row in
             torch.load(f'/data/development-qa1-scaled{factor}.pt', weights_only=True)]
    phi_before = tensor_digest(model.memories)
    layer = model.config.memory_layers[0]
    connection = model.connections[str(layer)]
    initial_norms = [float(value.norm()) for value in model.memories[str(layer)].initial_state().weights]
    config = AnswerConfig(max_new_tokens=24, memory_policy='read_only')
    counts = {}
    reproduced = 0
    with fp32_execution(model.backbone.device), (root/'predictions.jsonl').open('x') as handle:
        for index, row in enumerate(cases):
            boundary = requested_fact_boundary(model, row['document_ids'], row['question'])
            padded = committed_document(model, row['document_ids'])
            chunks = padded.shape[1]//model.memories[str(layer)].config.chunk_size
            for condition in ('original', 'source_context_initial'):
                intervention = (patch.object(connection, 'prepare_block', initial_context(
                    connection.prepare_block, allow_source_writes=True))
                    if condition == 'source_context_initial' else nullcontext())
                dynamics = []
                with intervention, observe_write_chunk(model, boundary['capture_chunk']) as snapshot:
                    with observe_update_dynamics(chunks, boundary['capture_chunk'], dynamics):
                        state = model._new_state(prefix_hidden_only=True)
                        forward_tokens(model, row['document_ids'], state, last_only=True)
                        committed = model.clone_state(state)
                        if padded.shape[1] != row['document_ids'].shape[1]:
                            forward_tokens(model, padded[:, row['document_ids'].shape[1]:],
                                           committed, last_only=True)
                if snapshot.weights is None:
                    raise AssertionError('Missing observed fact write')
                early = model._new_state(prefix_hidden_only=True)
                early.memory[layer].weights = tuple(value.clone() for value in snapshot.weights)
                states = {'after_requested_fact': early, 'matrices_only': memory_question(model, committed)}
                answers = {}
                for mode, branch in states.items():
                    answer = model.answer(Question(row['id'], row['question']), branch, config).text
                    if condition == 'original':
                        if answer != expected[row['id'], mode]:
                            raise AssertionError('Passive dynamics observation changed a reference answer')
                        reproduced += 1
                    hit = exact_answer(answer, row['target'])
                    entry = counts.setdefault(row['length'], {}).setdefault(condition, {}).setdefault(
                        mode, {'correct': 0, 'n': 0})
                    entry['correct'] += int(hit)
                    entry['n'] += 1
                    answers[mode] = {'generated': answer, 'correct': hit}
                handle.write(json.dumps({'id': row['id'], 'length': row['length'], 'condition': condition,
                                         'target': row['target'], 'answers': answers, 'boundary': boundary,
                                         'initial_weight_norms': initial_norms, 'dynamics': dynamics})+'\n')
                handle.flush()
                del states, early, state, committed, snapshot
            print('source feedback', index+1, len(cases), row['length'], counts[row['length']], flush=True)
            (root/'progress.json').write_text(json.dumps(counts, indent=2)+'\n')
    after = tensor_digest(model.backbone)
    phi_after = tensor_digest(model.memories)
    if after != previous['decoder_sha256_before'] or phi_after != phi_before:
        raise AssertionError('Feedback diagnostic changed shared parameters')
    report = {'source': source, 'reference': reference, 'source_adapter_sha256': adapter_sha,
              'development_only': True, 'ablation_not_a_fix': True, 'scores': counts,
              'baseline_answers_reproduced': reproduced, 'decoder_sha256': after,
              'phi_sha256_before': phi_before, 'phi_sha256_after': phi_after,
              'parameters_unchanged': True}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    gc.collect()
    return report
