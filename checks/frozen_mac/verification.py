"""Verify a fixed frozen-Qwen MAC checkpoint through reload, public inference and reserved cases."""

import gc
import hashlib
import json
import re
import time
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor

from checks.frozen_mac.controls import ReadControl, decode_readonly, evaluate_controls
from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.study import StudyConfig, make_model, tensor_digest
from titans import AnswerConfig, Document, Question, TitansModel
from titans.data.chat import document_separator, tokenizer_fingerprint
from titans.methods.titans import PretrainedMACConnection
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution


class EvaluationCase(TypedDict):
    """Prepared source and target-free question; target is used only for scoring."""

    id: str
    group: str
    length: str
    question: str
    target: str
    document_ids: Tensor
    prompt_ids: Tensor


def exact_answer(generated: str, target: str) -> bool:
    """Compare the complete answer after the investigation's fixed word normalization.

    Args:
        generated: Fully decoded model answer.
        target: Scoring-only reference answer.

    Returns:
        Whether all normalized answer words equal the reference, without substring credit.
    """
    return ' '.join(re.findall(r'\w+', generated.casefold())) == target.casefold()


@torch.no_grad()
def public_case(model: TitansModel, row: EvaluationCase, *, parity: bool = False,
                max_tokens: int = 24) -> dict[str, str]:
    """Compare public memory policies, matrix-only recall and source-write controls.

    Args:
        model: Reloaded fixed candidate in evaluation mode.
        row: Source tokens and target-free question. The scoring target is not read.
        parity: Also compare public matrix-only decoding with the experiment decoder.
        max_tokens: Shared greedy generation limit for every condition.

    Returns:
        Six full decoded answers. Ordinary public ingestion preserves its natural
        partial write chunk and source KV. The matrix-only condition additionally
        commits that final chunk with the same separator padding used in training,
        then resets every source buffer except fast matrices. The ordinary and
        matrix-only states are each answered with read-only questions and with the
        API's default temporary writes. Public answer() is used throughout, and
        both policies must preserve every source memory tensor. The generation
        limit is the same for all conditions; only memory policy changes.
    """
    ids = row['document_ids']
    if int(ids[0, -1]) != document_separator(model.tokenizer):
        raise ValueError('Prepared public-inference source requires its final separator')
    text = model.tokenizer.decode(ids[0, :-1], skip_special_tokens=False)
    document = Document(row['id'], text)
    question = Question(row['id'], row['question'])
    if model._document_tokens(document) != ids[0].tolist():
        raise ValueError('Source text failed public-ingest token round trip')
    if model._question_tokens(question) != row['prompt_ids'][0].tolist():
        raise ValueError('Public question differs from the prepared answer-free prompt')
    config = AnswerConfig(max_new_tokens=max_tokens, memory_policy='read_only')
    default_config = AnswerConfig(max_new_tokens=max_tokens)
    if default_config.memory_policy != 'temporary':
        raise AssertionError('The default-policy diagnostic expects temporary question writes')
    source = model.ingest(document)
    source_memory = {layer: tuple(value.clone() for value in state.tensors())
                     for layer, state in source.memory.items()}
    ordinary = model.answer(question, source, config).text
    ordinary_temporary = model.answer(question, source, default_config).text
    for layer, state in source.memory.items():
        for value, expected in zip(state.tensors(), source_memory[layer], strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    committed = model.clone_state(source)
    padded = committed_document(model, ids)
    if padded.shape[1] != ids.shape[1]:
        forward_tokens(model, padded[:, ids.shape[1]:], committed, last_only=True)
    branch = memory_question(model, committed)
    stored = model.answer(question, branch, config).text
    stored_temporary = model.answer(question, branch, default_config).text
    for layer, state in branch.memory.items():
        for value, expected in zip(state.weights, committed.memory[layer].weights, strict=True):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)
    if parity:
        reference = decode_readonly(model, row['prompt_ids'], model.clone_state(branch), max_tokens=max_tokens)
        if reference != stored:
            raise AssertionError('Public answer and the experiment decoder disagree on identical memory')
        # This independent ingestion uses the training scheduler and complete padded
        # source, so parity also checks the public scheduler and split final commit.
        reference_source = model._new_state(prefix_hidden_only=True)
        forward_tokens(model, padded, reference_source, last_only=True)
        reference = decode_readonly(model, row['prompt_ids'], memory_question(model, reference_source),
                                    max_tokens=max_tokens)
        if reference != stored:
            raise AssertionError('Public source ingestion disagrees with the training source schedule')
    empty = model.answer(question, model._new_state(prefix_hidden_only=True), config).text
    no_writes = model._new_state(prefix_hidden_only=True)
    forward_tokens(model, ids, no_writes, write=False, last_only=True)
    disabled = model.answer(question, no_writes, config).text
    return {'ordinary': ordinary, 'ordinary_temporary': ordinary_temporary,
            'matrices_only': stored, 'matrices_only_temporary': stored_temporary,
            'empty': empty, 'source_writes_disabled': disabled}


def reserved_cases(model: TitansModel) -> tuple[list[EvaluationCase], dict[str, object]]:
    """Validate the predeclared reservation and select its manifest's fixed allocation.

    Args:
        model: Candidate tokenizer used to check the prepared input identity.

    Returns:
        Exactly the previously declared per-length allocation and its manifest.
        Training/development story-group overlap raises before any test generation.
    """
    source = Path('/data/frozen-mac-reserved.pt')
    manifest = json.loads(Path('/data/frozen-mac-reserved-manifest.json').read_text())
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest['output_sha256']:
        raise ValueError('Reserved cases differ from the predeclared artifact')
    if tokenizer_fingerprint(model.tokenizer) != manifest['tokenizer_sha256']:
        raise ValueError('Reserved tokenizer does not match the checkpoint')
    rows = torch.load(source, weights_only=True)
    excluded = set()
    for filename in ('train-qa1-expanded.pt', 'development-qa1-expanded.pt',
                     'train-qa1-far.pt', 'development-qa1-far.pt'):
        excluded.update(row['group'] for row in torch.load(Path('/data')/filename, weights_only=True))
    if excluded & {row['group'] for row in rows}:
        raise ValueError('Reserved source group occurs in training or development')
    selected = []
    for length, count in manifest['evaluation_counts'].items():
        candidates = [row for row in rows if row['length'] == length]
        if len(candidates) < count:
            raise ValueError('Reserved allocation is incomplete')
        selected.extend(candidates[:count])
    return selected, manifest


def run_verification(name: str, source: str, *, interleaved_controls: bool = False) -> dict[str, object]:
    """Save/reload one fixed candidate, verify controls, then evaluate the reserved slice.

    Args:
        name: New directory under /runs for the native checkpoint and all predictions.
        source: Completed frozen-Qwen MAC candidate, chosen before reserved evaluation.
        interleaved_controls: Also compare stored, empty and swapped memories on
            all existing official 2K interleaved development sources before the
            reserved evaluation. Their source attention is removed in every case.

    Returns:
        Complete tensor hashes, exact reload/public-decoder parity, causal controls
        and reserved accuracy by length. No training, checkpoint selection or
        generation-time label access occurs in this worker.
    """
    from titans_task.memory_association_cases import association_cases
    from titans_task.memory_dependency_training import memory_score

    root = Path('/runs')/name
    root.mkdir()
    origin = Path('/runs')/source
    previous = json.loads((origin/'result.json').read_text())
    if (previous['connection'] != 'PretrainedMACConnection' or not previous['decoder_unchanged']
            or previous['decoder_trainable_parameters'] != 0):
        raise ValueError('Verification requires a completed frozen-Qwen MAC candidate')
    model = make_model(tuple(previous['layers']), StudyConfig(**previous['settings']))
    adapter = torch.load(origin/'adapter.pt', weights_only=True)
    if any(key.startswith('backbone.') for key in adapter):
        raise ValueError('Phi adapter contains decoder tensors')
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Candidate did not restore every phi tensor')
    model.eval()
    before = tensor_digest(model.backbone)
    phi_before = tensor_digest(model.memories)
    persistent = model.persistent.detach().cpu().clone()
    if before != previous['decoder_sha256_before']:
        raise ValueError('Candidate is not based on the original frozen decoder')
    started = time.monotonic()
    checkpoint = model.save_pretrained(root/'checkpoint')
    expected_config = model.config
    del model, adapter
    gc.collect()
    torch.cuda.empty_cache()
    model = TitansModel.load_pretrained(checkpoint, device='cuda', dtype=torch.float32)
    model.eval()
    model.persistent.requires_grad_(False)
    if (model.config != expected_config or any(parameter.requires_grad for parameter in model.backbone.parameters())
            or any(type(connection) is not PretrainedMACConnection for connection in model.connections.values())):
        raise AssertionError('Native reload changed the configuration, frozen policy or MAC connection')
    if tensor_digest(model.backbone) != before or tensor_digest(model.memories) != phi_before:
        raise AssertionError('Native reload changed decoder or phi tensors')
    torch.testing.assert_close(model.persistent.cpu(), persistent, rtol=0, atol=0)
    print('native checkpoint reload verified', str(checkpoint), flush=True)
    development = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    with fp32_execution(model.backbone.device):
        reloaded = memory_score(model, development, root/'reloaded-development.jsonl')
        original = [json.loads(line)['generated'] for line in (origin/'final.jsonl').read_text().splitlines()]
        restored = [json.loads(line)['generated'] for line in (root/'reloaded-development.jsonl').read_text().splitlines()]
        if original != restored:
            raise AssertionError('Reloaded candidate does not reproduce every development answer')
        print('reloaded development', reloaded, flush=True)
        parity = []
        for row in development[:12]:
            outputs = public_case(model, row, parity=True)
            parity.append({'id': row['id'], 'answers': outputs})
        (root/'public-parity.json').write_text(json.dumps(parity, indent=2)+'\n')
        print('public inference parity verified', len(parity), flush=True)
        controls_dir = root/'controls'
        controls_dir.mkdir()
        controls = evaluate_controls(model, association_cases(model), [
            ReadControl('stored'), ReadControl('empty', reset_layers=tuple(model.config.memory_layers)),
            ReadControl('initial-context', context_initial=True), ReadControl('initial-gate', gate_initial=True),
            ReadControl('both-initial', context_initial=True, gate_initial=True), ReadControl('swapped', swap=True)
        ], controls_dir)
        if controls['stored']['correct'] != previous['associations']['strict_correct']:
            raise AssertionError('Native checkpoint failed to reproduce source association score')
        book_controls = None
        if interleaved_controls:
            book_cases = torch.load('/data/development-qa1-interleaved.pt', weights_only=True)
            book_dir = root/'interleaved-controls'
            book_dir.mkdir()
            book_controls = evaluate_controls(model, book_cases, [
                ReadControl('stored'), ReadControl('empty', reset_layers=tuple(model.config.memory_layers)),
                ReadControl('swapped', swap=True)
            ], book_dir)
        cases, manifest = reserved_cases(model)
        counts: dict[str, dict[str, dict[str, int]]] = {}
        with (root/'reserved-predictions.jsonl').open('x') as handle:
            for index, row in enumerate(cases):
                outputs = public_case(model, row)
                scores = {condition: exact_answer(answer, row['target']) for condition, answer in outputs.items()}
                for condition, hit in scores.items():
                    entry = counts.setdefault(row['length'], {}).setdefault(condition, {'correct': 0, 'n': 0})
                    entry['n'] += 1
                    entry['correct'] += int(hit)
                handle.write(json.dumps({'id': row['id'], 'length': row['length'],
                                         'document_tokens': row['document_ids'].shape[1], 'target': row['target'],
                                         'answers': outputs, 'correct': scores})+'\n')
                handle.flush()
                (root/'reserved-progress.json').write_text(json.dumps(counts, indent=2)+'\n')
                if (index+1) % 5 == 0:
                    print('reserved progress', index+1, len(cases), row['length'], counts[row['length']], flush=True)
    after = tensor_digest(model.backbone)
    phi_after = tensor_digest(model.memories)
    if before != after or phi_before != phi_after:
        raise AssertionError('Verification changed shared parameters')
    report = {'source': source, 'checkpoint': str(checkpoint), 'connection': 'PretrainedMACConnection',
              'source_adapter_sha256': hashlib.sha256((origin/'adapter.pt').read_bytes()).hexdigest(),
              'source_report_sha256': hashlib.sha256((origin/'result.json').read_bytes()).hexdigest(),
              'layers': list(model.config.memory_layers), 'decoder_trainable_parameters': 0,
              'decoder_sha256_before': before, 'decoder_sha256_after': after,
              'phi_sha256_before': phi_before, 'phi_sha256_after': phi_after,
              'native_reload_exact': True, 'development_generations_reproduced': len(original),
              'public_parity_cases': len(parity), 'development': reloaded, 'controls': controls,
              'interleaved_controls': book_controls, 'reserved': counts, 'reserved_manifest': manifest,
              'seconds': time.monotonic()-started, 'gpu_count': torch.cuda.device_count()}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
