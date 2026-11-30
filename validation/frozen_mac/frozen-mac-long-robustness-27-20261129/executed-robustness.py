"""Diagnose question formatting and book-text retention on development sources only."""

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from checks.frozen_mac.alignment import capture_queries
from checks.frozen_mac.checkpoint import load_adapter
from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.study import tensor_digest
from checks.frozen_mac.verification import exact_answer
from checks.frozen_mac.write_trace import observe_write_chunk, read_fit, requested_fact_boundary
from titans import AnswerConfig, Document, Question
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution


@torch.no_grad()
def run_robustness(name: str, source: str, *, include_interleaved: bool = False,
                   include_scaled: bool = False, trace_writes: bool = False) -> dict[str, object]:
    """Hold each source fixed while changing only query formatting or context policy.

    Args:
        name: New /runs-relative output directory.
        source: Completed candidate selected before these development diagnostics.
        include_interleaved: Also measure original/trailing-space questions on the
            official 2K book presentations of the 60 pre-existing development sources.
        include_scaled: Also measure fixed 8x/32x distractor expansions of existing
            development sources. These are constructed length checks, not official
            longer benchmark splits, and preserve each fact exactly once.
        trace_writes: On interleaved/scaled sources, also answer from matrices copied
            immediately after the chunk containing the requested person's last fact.
            Also observe the actual room-token key/value and pre-answer query for
            value-fit measurements. This diagnostic timing oracle never changes
            the source trajectory, model inputs or generated answers.

    Returns:
        Exact generation scores for canonical, trailing-space, leading-space and
        paraphrased questions, on short and pre-existing distant development data.
        Ordinary, final-chunk-committed, matrix-only and empty states are compared
        using exact prepared tokens and read-only questions. Ordinary and matrix-
        only states also receive the API's default temporary question writes,
        reported separately. Where concatenated token fragments do not
        round-trip through text, public text ingestion is measured separately.
        No reserved test case is read and no shared parameter is updated.
    """
    root = Path('/runs')/name
    root.mkdir()
    model, previous = load_adapter(Path('/runs')/source)
    reference = {row['id']: row['generated'] for row in
                 (json.loads(line) for line in (Path('/runs')/source/'final.jsonl').read_text().splitlines())}
    phi_before = tensor_digest(model.memories)
    counts = {}
    tokenization = []
    write_observations = []
    config = AnswerConfig(max_new_tokens=24, memory_policy='read_only')
    default_config = AnswerConfig(max_new_tokens=24)
    if default_config.memory_policy != 'temporary':
        raise AssertionError('The default-policy diagnostic expects temporary question writes')
    splits = [('short', 'development-qa1-expanded.pt'), ('far', 'development-qa1-far.pt')]
    if include_interleaved:
        splits.append(('interleaved', 'development-qa1-interleaved.pt'))
    if include_scaled:
        splits.extend((f'scaled{factor}', f'development-qa1-scaled{factor}.pt') for factor in (8, 32))
    with fp32_execution(model.backbone.device), (root/'predictions.jsonl').open('x') as handle:
        for split, filename in splits:
            rows = torch.load(Path('/data')/filename, weights_only=True)
            for index, row in enumerate(rows):
                ids = row['document_ids']
                canonical = row['question'].strip()
                text = model.tokenizer.decode(ids[0, :-1], skip_special_tokens=False)
                document = Document(row['id'], text)
                public_ids = model._document_tokens(document)
                round_trip = public_ids == ids[0].tolist()
                tokenization.append({'id': row['id'], 'split': split, 'exact_round_trip': round_trip,
                                     'prepared_tokens': ids.shape[1], 'public_tokens': len(public_ids)})
                boundary = (requested_fact_boundary(model, ids, canonical)
                            if trace_writes and (split == 'interleaved' or split.startswith('scaled')) else None)
                observer = (observe_write_chunk(model, boundary['capture_chunk'], token=boundary['room_token'])
                            if boundary else nullcontext(None))
                with observer as snapshot:
                    original = model._new_state(prefix_hidden_only=True)
                    forward_tokens(model, ids, original, last_only=True)
                    committed = model.clone_state(original)
                    padded = committed_document(model, ids)
                    if padded.shape[1] != ids.shape[1]:
                        forward_tokens(model, padded[:, ids.shape[1]:], committed, last_only=True)
                states = {'ordinary': original, 'committed_ordinary': committed,
                          'matrices_only': memory_question(model, committed),
                          'empty': model._new_state(prefix_hidden_only=True)}
                states['ordinary_temporary'] = states['ordinary']
                states['matrices_only_temporary'] = states['matrices_only']
                if snapshot is not None:
                    early = model._new_state(prefix_hidden_only=True)
                    early.memory[model.config.memory_layers[0]].weights = tuple(value.clone() for value in snapshot.weights)
                    states['after_requested_fact'] = early
                    write_observations.append({'id': row['id'], 'split': split, **boundary,
                                               'source_write_chunks': snapshot.updates_seen})
                if not round_trip:
                    public_state = model.ingest(document)
                    states['public_ordinary'] = public_state
                    public_committed = model.clone_state(public_state)
                    public_padded = committed_document(model, torch.tensor([public_ids]))
                    if public_padded.shape[1] != len(public_ids):
                        forward_tokens(model, public_padded[:, len(public_ids):], public_committed,
                                       last_only=True)
                    states['public_matrices_only'] = memory_question(model, public_committed)
                    states['public_ordinary_temporary'] = states['public_ordinary']
                    states['public_matrices_only_temporary'] = states['public_matrices_only']
                if not canonical.endswith('?'):
                    raise ValueError('QA1 diagnostic expects the existing question-mark form')
                variants = {'canonical': canonical, 'trailing_space': canonical+' ',
                            'leading_space': ' '+canonical, 'paraphrase': canonical[:-1]+' now?'}
                if split == 'interleaved' or split.startswith('scaled'):
                    variants = {key: value for key, value in variants.items()
                                if key in ('canonical', 'trailing_space')}
                for variant, question in variants.items():
                    for mode, state in states.items():
                        measured = snapshot is not None and variant == 'canonical' and mode in (
                            'matrices_only', 'after_requested_fact')
                        queries = []
                        layer = model.config.memory_layers[0]
                        connection = model.connections[str(layer)]
                        query_observer = (patch.object(connection, 'prepare_block', capture_queries(
                            connection.prepare_block, queries)) if measured else nullcontext())
                        with query_observer:
                            policy = default_config if mode.endswith('_temporary') else config
                            answer = model.answer(Question(row['id'], question), state, policy).text
                        value_fit = None
                        if measured:
                            position = len(model._question_tokens(Question(row['id'], question)))-1
                            query = torch.cat(queries, 1)[:, position:position+1]
                            value_fit = read_fit(snapshot, state.memory[layer].weights, query,
                                                 paper=model.config.memory_variant == 'paper')
                        if split == 'short' and variant == 'canonical' and mode == 'matrices_only':
                            if answer != reference[row['id']]:
                                raise AssertionError('Lightweight adapter loader changed a development answer')
                        hit = exact_answer(answer, row['target'])
                        result = counts.setdefault(split, {}).setdefault(variant, {}).setdefault(
                            mode, {'correct': 0, 'n': 0})
                        result['n'] += 1
                        result['correct'] += int(hit)
                        handle.write(json.dumps({'id': row['id'], 'split': split, 'variant': variant,
                                                 'mode': mode, 'generated': answer, 'target': row['target'],
                                                 'memory_policy': policy.memory_policy,
                                                 'correct': hit, 'value_fit': value_fit})+'\n')
                handle.flush()
                if (index+1) % 10 == 0 or index+1 == len(rows):
                    print('development robustness', split, index+1, len(rows), flush=True)
                    (root/'progress.json').write_text(json.dumps(counts, indent=2)+'\n')
    decoder_after = tensor_digest(model.backbone)
    phi_after = tensor_digest(model.memories)
    if decoder_after != previous['decoder_sha256_before'] or phi_after != phi_before:
        raise AssertionError('Observational robustness probe changed shared parameters')
    report = {'source': source, 'development_only': True, 'scores': counts,
              'tokenization': tokenization,
              'write_observations': write_observations,
              'source_adapter_sha256': hashlib.sha256((Path('/runs')/source/'adapter.pt').read_bytes()).hexdigest(),
              'decoder_sha256': decoder_after, 'phi_sha256_before': phi_before,
              'phi_sha256_after': phi_after, 'parameters_unchanged': True}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
