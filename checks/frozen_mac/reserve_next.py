"""Reserve new source groups before query/context robustness training."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from checks.frozen_mac.reserve import story_group
from titans.data.chat import (
    default_format,
    document_separator,
    question_tokens,
    tokenizer_fingerprint,
)


def main() -> None:
    """Choose the first eligible distinct groups without loading any model predictions.

    Exclude every existing short/distant train/development group and the previous
    evaluated reservation. Starting at the declared source index, take a fixed
    number of distinct remaining story groups in input order. Preserve each
    length's original question, target and document. Save all presentations and
    declare smaller long-context evaluation counts before any further training.
    Existing outputs are refused; the old failed reservation is never overwritten.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-index', type=int, default=80)
    parser.add_argument('--count', type=int, default=18)
    args = parser.parse_args()
    if args.start_index < 0 or args.count < 10:
        raise ValueError('Reservation needs a nonnegative start and at least ten distinct groups')
    prepared = args.task/'experiment/babilong/prepared'
    source = args.task/'experiment/babilong/source/test'
    tokenizer = AutoTokenizer.from_pretrained(args.task/'experiment/data-qwen/tokenizer', local_files_only=True)
    excluded = set()
    inputs = [args.previous]
    for name in ('train-qa1-expanded.pt', 'development-qa1-expanded.pt',
                 'train-qa1-far.pt', 'development-qa1-far.pt'):
        path = prepared/name
        excluded.update(row['group'] for row in torch.load(path, weights_only=True))
        inputs.append(path)
    excluded.update(row['group'] for row in torch.load(args.previous, weights_only=True))
    original = json.loads((source/'qa1-0k.json').read_text())
    selected: dict[int, str] = {}
    for index in range(args.start_index, len(original)):
        group = story_group(original[index]['input'])
        if group not in excluded and group not in selected.values():
            selected[index] = group
        if len(selected) == args.count:
            break
    if len(selected) != args.count:
        raise ValueError('Insufficient independent groups for the declared reservation')
    args.output.mkdir(parents=True)
    rows = []
    prompt_format = default_format(tokenizer)
    for length in ('0k', '2k', '4k', '16k', '64k'):
        path = source/f'qa1-{length}.json'
        records = json.loads(path.read_text())
        inputs.append(path)
        for index, group in selected.items():
            record = records[index]
            ids = tokenizer.encode(record['input'], add_special_tokens=False)+[document_separator(tokenizer)]
            rows.append({'id': f'test/qa1/{length}/{index}', 'task': 1, 'length': length,
                         'source_index': index, 'group': group, 'document_ids': torch.tensor([ids]),
                         'prompt_ids': torch.tensor([question_tokens(tokenizer, record['question'], prompt_format)]),
                         'question': record['question'], 'target': record['target']})
    output = args.output/'cases.pt'
    torch.save(rows, output)
    reloaded = torch.load(output, weights_only=True)
    for row, restored in zip(rows, reloaded, strict=True):
        for key in ('document_ids', 'prompt_ids'):
            torch.testing.assert_close(row[key], restored[key], rtol=0, atol=0)
        if (row['id'], row['question'], row['target']) != (restored['id'], restored['question'], restored['target']):
            raise AssertionError('Reservation metadata changed on reload')
    inputs.append(Path(__file__))
    manifest = {'source_indices': list(selected), 'distinct_story_groups': len(selected),
                'prepared_presentations': len(rows), 'overlap_with_excluded_groups': 0,
                'evaluation_counts': {'0k': args.count, '2k': args.count, '4k': args.count, '16k': 10, '64k': 5},
                'selection': f'First {args.count} eligible distinct groups at indices >= {args.start_index}',
                'reservation_status': 'Prepared before query/context augmentation training; no model evaluated.',
                'prior_history_limit': 'Excluded known train/development and previous reservation; remote history not exhaustively audited.',
                'source_revision': 'ee0d588794c7ac098062ee0d247c733d62e94fe2',
                'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
                'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
                'output_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (args.output/'executed-reserve-next.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({key: manifest[key] for key in ('source_indices', 'distinct_story_groups',
                                                   'prepared_presentations', 'evaluation_counts')}))


if __name__ == '__main__':
    main()
