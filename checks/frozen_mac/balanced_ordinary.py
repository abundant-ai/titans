"""Evaluate ordinary MAC inference on the same reserved stories at every length."""

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from checks.frozen_mac.study import tensor_digest
from checks.frozen_mac.verification import EvaluationCase, exact_answer, reserved_cases
from titans import Answer, AnswerConfig, Document, Question, TitansModel
from titans.data.chat import document_separator
from titans.methods.titans import PretrainedMACConnection
from titans.training.pretraining import fp32_execution


def paired_groups(cases: list[EvaluationCase], counts: dict[str, int]) -> list[str]:
    """Reject unequal allocations or changed story/question pairs before inference.

    Args:
        cases: Prepared presentations selected by the reservation manifest.
        counts: Declared number of presentations at each context length.

    Returns:
        The common ordered list of distinct story groups at every length.

    Raises:
        ValueError: Counts, identifiers, group order, questions or targets disagree.
    """
    if not counts or len(set(counts.values())) != 1 or min(counts.values()) <= 0:
        raise ValueError('Every length must have the same positive denominator')
    if {row['length'] for row in cases} != set(counts):
        raise ValueError('Case lengths differ from the declared allocation')
    if len({row['id'] for row in cases}) != len(cases):
        raise ValueError('Presentation identifiers must be unique')
    reference = [row for row in cases if row['length'] == next(iter(counts))]
    groups = [row['group'] for row in reference]
    if len(set(groups)) != len(groups):
        raise ValueError('Each story must occur only once per length')
    for length, count in counts.items():
        rows = [row for row in cases if row['length'] == length]
        if len(rows) != count or [row['group'] for row in rows] != groups:
            raise ValueError('Every length must contain the same ordered story groups')
        for row, base in zip(rows, reference, strict=True):
            if (row['question'] != base['question'] or row['target'] != base['target']
                    or not torch.equal(row['prompt_ids'], base['prompt_ids'])):
                raise ValueError('Paired story questions and scoring targets must agree')
    return groups


@torch.no_grad()
def ordinary_answer(model: TitansModel, row: EvaluationCase, *, max_tokens: int = 24) -> Answer:
    """Ingest a document and answer with its complete running state and enabled writes.

    Args:
        model: Fixed native checkpoint in evaluation mode.
        row: Source and question tokens. The scoring target is never accessed.
        max_tokens: Greedy generation limit, shared across all lengths.

    Returns:
        The public API answer. No extra padding, memory-only reset or write flush
        is inserted before the question. Temporary question writes occur on the
        API's copy of the complete source state.
    """
    ids = row['document_ids']
    if int(ids[0, -1]) != document_separator(model.tokenizer):
        raise ValueError('Prepared source requires its final separator')
    document = Document(row['id'], model.tokenizer.decode(ids[0, :-1], skip_special_tokens=False))
    question = Question(row['id'], row['question'])
    if model._document_tokens(document) != ids[0].tolist():
        raise ValueError('Source failed public-ingest token round trip')
    if model._question_tokens(question) != row['prompt_ids'][0].tolist():
        raise ValueError('Question differs from its prepared answer-free prompt')
    return model.answer(question, model.ingest(document),
                        AnswerConfig(max_new_tokens=max_tokens, memory_policy='temporary'))


@torch.no_grad()
def run_balanced_ordinary(name: str, source: str) -> dict[str, object]:
    """Run the full paired allocation and verify exact overlap with the prior answers.

    Args:
        name: New result directory under the mounted /runs volume.
        source: Completed native-checkpoint verification run, fixed before launch.

    Returns:
        Per-length accuracy, paired allocation, reproduction counts and parameter
        hashes. The workload has no training, checkpoint selection or early stop.
    """
    root, origin = Path('/runs')/name, Path('/runs')/source
    root.mkdir()
    source_bytes = (origin/'result.json').read_bytes()
    if source_bytes != Path('/data/ordinary-prior-result.json').read_bytes():
        raise ValueError('Remote checkpoint report differs from the pinned local report')
    prior_bytes = Path('/data/ordinary-prior-predictions.jsonl').read_bytes()
    if prior_bytes != (origin/'reserved-predictions.jsonl').read_bytes():
        raise ValueError('Remote reference answers differ from the pinned local answers')
    previous = json.loads(source_bytes)
    if not previous['native_reload_exact'] or previous['decoder_trainable_parameters'] != 0:
        raise ValueError('Expected a verified frozen-Qwen native checkpoint')
    prior = [json.loads(line) for line in prior_bytes.splitlines()]
    references = {row['id']: row for row in prior}
    if len(references) != len(prior):
        raise ValueError('Prior prediction identifiers are not unique')
    torch.manual_seed(0)
    model = TitansModel.load_pretrained(origin/'checkpoint', device='cuda', dtype=torch.float32)
    model.eval()
    model.persistent.requires_grad_(False)
    if (list(model.config.memory_layers) != previous['layers']
            or any(parameter.requires_grad for parameter in model.backbone.parameters())
            or any(type(connection) is not PretrainedMACConnection for connection in model.connections.values())):
        raise ValueError('Checkpoint does not preserve the frozen-Qwen MAC configuration')
    before, phi_before = tensor_digest(model.backbone), tensor_digest(model.memories)
    persistent = model.persistent.detach().cpu().clone()
    if before != previous['decoder_sha256_after'] or phi_before != previous['phi_sha256_after']:
        raise ValueError('Native checkpoint tensors differ from the verified candidate')
    cases, manifest = reserved_cases(model)
    groups = paired_groups(cases, manifest['evaluation_counts'])
    if not set(references).issubset({row['id'] for row in cases}):
        raise ValueError('Balanced rerun must include every previously measured presentation')
    counts = {length: {'correct': 0, 'n': 0} for length in manifest['evaluation_counts']}
    reproduced = 0
    started = time.monotonic()
    print('validated paired allocation', manifest['evaluation_counts'], flush=True)
    with fp32_execution(model.backbone.device), (root/'predictions.jsonl').open('x') as handle:
        for index, row in enumerate(cases):
            case_started = time.monotonic()
            answer = ordinary_answer(model, row)
            correct = exact_answer(answer.text, row['target'])
            matched = None
            if row['id'] in references:
                reference = references[row['id']]
                if row['target'] != reference['target'] or row['length'] != reference['length']:
                    raise ValueError('Prior scoring metadata differs from the paired reservation')
                matched = answer.text == reference['answers']['ordinary_temporary']
                reproduced += int(matched)
            counts[row['length']]['n'] += 1
            counts[row['length']]['correct'] += int(correct)
            prediction = {'id': row['id'], 'group': row['group'], 'length': row['length'],
                          'document_tokens': row['document_ids'].shape[1], 'target': row['target'],
                          'generated': answer.text, 'correct': correct, 'prior_exact_match': matched,
                          'seconds': time.monotonic()-case_started}
            handle.write(json.dumps(prediction)+'\n')
            handle.flush()
            (root/'progress.json').write_text(json.dumps(counts, indent=2)+'\n')
            print('ordinary progress', index+1, len(cases), row['id'], counts[row['length']], flush=True)
    after, phi_after = tensor_digest(model.backbone), tensor_digest(model.memories)
    torch.testing.assert_close(model.persistent.cpu(), persistent, rtol=0, atol=0)
    if before != after or phi_before != phi_after:
        raise AssertionError('Evaluation changed shared checkpoint parameters')
    if reproduced != len(references):
        raise AssertionError(f'Only {reproduced}/{len(references)} prior ordinary answers reproduced')
    if {length: item['n'] for length, item in counts.items()} != manifest['evaluation_counts']:
        raise AssertionError('Completed allocation differs from the declared denominator')
    report = {'source': source, 'checkpoint': str(origin/'checkpoint'),
              'source_report_sha256': hashlib.sha256(source_bytes).hexdigest(),
              'prior_predictions_sha256': hashlib.sha256(prior_bytes).hexdigest(),
              'source_adapter_sha256': previous['source_adapter_sha256'],
              'connection': 'PretrainedMACConnection', 'config': asdict(model.config),
              'decoder_trainable_parameters': 0, 'decoder_sha256_before': before,
              'decoder_sha256_after': after, 'phi_sha256_before': phi_before,
              'phi_sha256_after': phi_after, 'persistent_unchanged': True,
              'ordinary': counts, 'groups': groups, 'manifest': manifest,
              'previous_answers_reproduced': reproduced, 'previous_answers_total': len(references),
              'presentations': len(cases), 'distinct_story_groups': len(groups),
              'memory_policy': 'temporary', 'extra_prequestion_reset': False,
              'max_new_tokens': 24, 'seed': 0, 'outer_training_updates': 0,
              'seconds': time.monotonic()-started, 'gpu_count': torch.cuda.device_count(),
              'gpu_name': torch.cuda.get_device_name()}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
