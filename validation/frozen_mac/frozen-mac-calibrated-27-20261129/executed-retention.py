"""Test later writes when only fast matrices cross both source boundaries."""

import json
import re
from pathlib import Path

import torch
from torch import Tensor

from checks.frozen_mac.controls import RecallCase, decode_readonly
from checks.frozen_mac.episodes import committed_document, memory_question
from titans import TitansModel
from titans.runtime.state import StreamState
from titans.training.posttraining import forward_tokens


@torch.no_grad()
def delayed_memory(model: TitansModel, document: Tensor, filler: Tensor, *,
                   write_filler: bool, retain_facts: bool = True) -> StreamState:
    """Carry only fast matrices from facts into filler and then into a fresh question.

    Args:
        model: Frozen checkpoint in evaluation mode.
        document: Target-free fact tokens with a document separator.
        filler: Identical distractor tokens for every source; length must align
            with every layer's write chunk so no pending update is discarded.
        write_filler: Whether distractor tokens may update the fast matrices.
        retain_facts: False starts filler from initial matrices as a no-facts control.

    Returns:
        A fresh question branch containing only final committed matrices. Attention,
        convolution, retrieval history, momentum and pending writes are reset at
        both boundaries. MAC can reread source facts from the matrices while
        processing filler; it cannot carry them through source attention caches.
    """
    if any(filler.shape[1] % memory.config.chunk_size for memory in model.memories.values()):
        raise ValueError('Filler length must align with every memory write chunk')
    source = model._new_state(prefix_hidden_only=True)
    if retain_facts:
        forward_tokens(model, committed_document(model, document), source, last_only=True)
    middle = memory_question(model, source)
    if filler.shape[1]:
        forward_tokens(model, filler, middle, write=write_filler, last_only=True)
    if not write_filler:
        for layer, state in middle.memory.items():
            for value, original in zip(state.weights, source.memory[layer].weights, strict=True):
                torch.testing.assert_close(value, original, rtol=0, atol=0)
    return memory_question(model, middle)


@torch.no_grad()
def evaluate_retention(model: TitansModel, cases: list[RecallCase], filler: Tensor,
                       out: Path) -> dict[str, object]:
    """Compare facts, later writes, later reads and filler without any source facts.

    Repeated sources share encoded states but receive independent read-only answer
    branches. All source states are matrix-only branches returned by delayed_memory.
    Four prediction files retain every answer. The read-only-filler predictions
    must match the facts-only predictions exactly, exposing accidental cache leakage.

    Args:
        model: One exclusively owned frozen-Qwen MAC checkpoint.
        cases: Association sources and target-free prompts; targets are scoring only.
        filler: A fixed, answer-independent distractor tensor.
        out: Existing directory without the four prediction files.

    Returns:
        Exact accuracy, unchanged answers, and retention among initially correct
        answers. The number of source documents is reported separately from questions.
    """
    conditions = {'facts': (filler[:, :0], False, True),
                  'filler-written': (filler, True, True),
                  'filler-read-only': (filler, False, True),
                  'filler-without-facts': (filler, True, False)}
    encoded: dict[tuple[int, ...], dict[str, StreamState]] = {}
    predictions: dict[str, list[dict[str, object]]] = {name: [] for name in conditions}
    for case in cases:
        key = tuple(case['document_ids'][0].tolist())
        if key not in encoded:
            encoded[key] = {name: delayed_memory(model, case['document_ids'], tokens,
                                                 write_filler=write, retain_facts=facts)
                            for name, (tokens, write, facts) in conditions.items()}
        for name, source in encoded[key].items():
            branch = memory_question(model, source)
            answer = decode_readonly(model, case['prompt_ids'], branch, max_tokens=24)
            normalized = ' '.join(re.findall(r'\w+', answer.casefold()))
            predictions[name].append({'id': case['id'], 'generated': answer,
                                      'target': case['target'], 'correct': normalized == case['target'].casefold()})
    baseline = predictions['facts']
    if [row['generated'] for row in baseline] != [row['generated'] for row in predictions['filler-read-only']]:
        raise AssertionError('Read-only filler changed a matrix-only answer')
    results = {}
    for name, rows in predictions.items():
        with (out/f'{name}.jsonl').open('x') as handle:
            for row in rows:
                handle.write(json.dumps(row)+'\n')
        results[name] = {'correct': sum(row['correct'] for row in rows), 'n': len(rows),
                         'initially_correct_retained': sum(first['correct'] and second['correct']
                                                           for first, second in zip(baseline, rows, strict=True)),
                         'answers_unchanged': sum(first['generated'] == second['generated']
                                                  for first, second in zip(baseline, rows, strict=True))}
    return {'conditions': results, 'unique_sources': len(encoded), 'filler_tokens': filler.shape[1],
            'only_matrices_cross_both_boundaries': True}
