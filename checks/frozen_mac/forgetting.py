"""Isolate learned forgetting from write interference on fixed long development cases."""

import gc
import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from checks.frozen_mac.checkpoint import load_adapter
from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.feedback import observe_update_dynamics
from checks.frozen_mac.study import tensor_digest
from checks.frozen_mac.verification import exact_answer
from checks.frozen_mac.write_trace import observe_write_chunk, requested_fact_boundary
from titans import AnswerConfig, Question
from titans.methods import titans as memory_method
from titans.methods.titans import NeuralMemory
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution


@contextmanager
def forgetting_control(memory: NeuralMemory, condition: str) -> Iterator[None]:
    """Temporarily change only forgetting, restoring the exact shared parameters.

    Args:
        memory: Exclusively owned eager neural memory used by one MAC layer.
        condition: Original; reduce forgetting odds 100-fold by shifting the
            learned scalar bias; or zero forgetting for a diagnostic ablation.

    Yields:
        A scope with normal context reads, writes, momentum and fusion. The bias
        condition uses the unchanged MAC equations. The zero condition changes
        only alpha passed into the update and is not proposed as a final fix.
    """
    if condition == 'original':
        yield
    elif condition == 'forget_odds_0.01':
        before = memory.gates.bias.detach().clone()
        try:
            with torch.no_grad():
                memory.gates.bias[0].sub_(math.log(100.))
            yield
        finally:
            with torch.no_grad():
                memory.gates.bias.copy_(before)
    elif condition == 'no_forgetting':
        original = memory_method.chunk_update

        def update(weights: tuple[Tensor, ...], momentum: tuple[Tensor, ...],
                   keys: Tensor, values: Tensor, alpha: Tensor, eta: Tensor,
                   theta: Tensor, *, paper: bool = False,
                   anchor: tuple[Tensor, ...] | None = None,
                   ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
            """Execute the original update with only its forgetting input zeroed.

            Args:
                weights: Unmodified current fast weights.
                momentum: Unmodified current momentum.
                keys: Actual source keys.
                values: Actual source targets.
                alpha: Original forgetting values, replaced with zeros.
                eta: Original momentum coefficients.
                theta: Original learning rates.
                paper: Original memory-network equation selection.
                anchor: Optional matrices that forgetting decays toward, passed through unchanged.

            Returns:
                The ordinary update result with alpha zero. All other operands
                and all read paths retain their original execution.
            """
            return original(weights, momentum, keys, values, torch.zeros_like(alpha),
                            eta, theta, paper=paper, anchor=anchor)

        with patch.object(memory_method, 'chunk_update', update):
            yield
    else:
        raise ValueError('Unknown forgetting control')


@torch.no_grad()
def run_forgetting(name: str, source: str, reference: str) -> dict[str, object]:
    """Measure one declared bias change and an alpha-zero control without training.

    Args:
        name: New /runs directory for every raw answer and dynamics trajectory.
        source: Verified frozen-Qwen single-final-layer MAC checkpoint.
        reference: Completed robustness evaluation of the same exact adapter.

    Returns:
        Fixed development scores, exact original-answer reproduction, declared
        interventions and shared-parameter hashes after all scopes are restored.
        This diagnosis neither evaluates reserved cases nor chooses a final model.
    """
    root = Path('/runs')/name
    root.mkdir()
    model, previous = load_adapter(Path('/runs')/source)
    if tuple(model.config.memory_layers) != (len(model.backbone.model.layers)-1,):
        raise ValueError('Forgetting diagnosis requires one final-layer MAC')
    reference_root = Path('/runs')/reference
    expected_report = json.loads((reference_root/'result.json').read_text())
    adapter_sha = hashlib.sha256((Path('/runs')/source/'adapter.pt').read_bytes()).hexdigest()
    if expected_report['source_adapter_sha256'] != adapter_sha:
        raise ValueError('Reference uses a different checkpoint')
    expected = {(row['id'], row['mode']): row['generated'] for row in
                (json.loads(line) for line in (reference_root/'predictions.jsonl').read_text().splitlines())
                if row['variant'] == 'canonical' and row['split'].startswith('scaled')}
    cases = [row for factor in (8, 32) for row in
             torch.load(f'/data/development-qa1-scaled{factor}.pt', weights_only=True)]
    phi_before = tensor_digest(model.memories)
    layer = model.config.memory_layers[0]
    memory = model.memories[str(layer)]
    if memory.config.compile_kernels:
        raise ValueError('Forgetting diagnosis requires eager updates')
    config = AnswerConfig(max_new_tokens=24, memory_policy='read_only')
    counts = {}
    reproduced = 0
    with fp32_execution(model.backbone.device), (root/'predictions.jsonl').open('x') as handle:
        for index, row in enumerate(cases):
            boundary = requested_fact_boundary(model, row['document_ids'], row['question'])
            padded = committed_document(model, row['document_ids'])
            chunks = padded.shape[1]//memory.config.chunk_size
            for condition in ('original', 'forget_odds_0.01', 'no_forgetting'):
                dynamics = []
                with observe_write_chunk(model, boundary['capture_chunk']) as snapshot:
                    # Put the control inside the passive observers: the zero-alpha
                    # variant then records the alpha that the kernel actually uses.
                    with observe_update_dynamics(chunks, boundary['capture_chunk'], dynamics):
                        with forgetting_control(memory, condition):
                            state = model._new_state(prefix_hidden_only=True)
                            forward_tokens(model, row['document_ids'], state, last_only=True)
                            committed = model.clone_state(state)
                            if padded.shape[1] != row['document_ids'].shape[1]:
                                forward_tokens(model, padded[:, row['document_ids'].shape[1]:],
                                               committed, last_only=True)
                    if snapshot.weights is None:
                        raise AssertionError('Missing fact snapshot')
                    early = model._new_state(prefix_hidden_only=True)
                    early.memory[layer].weights = tuple(value.clone() for value in snapshot.weights)
                    states = {'after_requested_fact': early,
                              'matrices_only': memory_question(model, committed)}
                    answers = {}
                    for mode, branch in states.items():
                        answer = model.answer(Question(row['id'], row['question']), branch, config).text
                        if condition == 'original':
                            if answer != expected[row['id'], mode]:
                                raise AssertionError('Original condition failed exact reference reproduction')
                            reproduced += 1
                        hit = exact_answer(answer, row['target'])
                        entry = counts.setdefault(row['length'], {}).setdefault(condition, {}).setdefault(
                            mode, {'correct': 0, 'n': 0})
                        entry['correct'] += int(hit)
                        entry['n'] += 1
                        answers[mode] = {'generated': answer, 'correct': hit}
                    handle.write(json.dumps({'id': row['id'], 'length': row['length'],
                                             'condition': condition, 'target': row['target'],
                                             'answers': answers, 'boundary': boundary,
                                             'dynamics': dynamics})+'\n')
                    handle.flush()
                    del states, early, state, committed, snapshot
            print('forgetting', index+1, len(cases), row['length'], counts[row['length']], flush=True)
            (root/'progress.json').write_text(json.dumps(counts, indent=2)+'\n')
    after = tensor_digest(model.backbone)
    phi_after = tensor_digest(model.memories)
    if after != previous['decoder_sha256_before'] or phi_after != phi_before:
        raise AssertionError('Forgetting diagnosis failed to restore shared parameters')
    report = {'source': source, 'reference': reference, 'source_adapter_sha256': adapter_sha,
              'development_only': True, 'training': False, 'scores': counts,
              'conditions': {'original': 'unchanged', 'forget_odds_0.01': 'alpha bias -= log(100)',
                             'no_forgetting': 'diagnostic only: kernel alpha=0'},
              'baseline_answers_reproduced': reproduced, 'decoder_sha256': after,
              'phi_sha256_before': phi_before, 'phi_sha256_after': phi_after,
              'parameters_restored': True}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    gc.collect()
    return report
