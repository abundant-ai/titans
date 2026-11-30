"""Reserve a fixed QA1 source-index slice before the remaining training experiments."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from titans.data.chat import (
    default_format,
    document_separator,
    question_tokens,
    tokenizer_fingerprint,
)


def story_group(text: str) -> str:
    """Reproduce the existing split's conservative first-two-sentences group key.

    Args:
        text: Undistracted 0K story for the same benchmark source index.

    Returns:
        SHA-256 of its lowercased first two sentences, exactly as in the original
        training preparation. Distractor-bearing presentations reuse this key.
    """
    sentences = re.split(r'(?<=\.)\s+', text.strip())
    return hashlib.sha256(' '.join(sentences[:2]).lower().encode()).hexdigest()


def main() -> None:
    """Prepare source indices 60–79 and verify their exclusion from train/development.

    Every length retains its own official question and target. The output contains
    all twenty sources at every length; the final evaluation budget is declared
    separately as 20/20/20/10/5 cases at 0K/2K/4K/16K/64K. No model is loaded or
    evaluated. Hashes and tokenizer identity make the reservation reproducible.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    prepared = args.task/'experiment/babilong/prepared'
    source = args.task/'experiment/babilong/source/test'
    tokenizer = AutoTokenizer.from_pretrained(args.task/'experiment/data-qwen/tokenizer', local_files_only=True)
    excluded = set()
    paths = []
    for name in ('train-qa1-expanded.pt', 'development-qa1-expanded.pt',
                 'train-qa1-far.pt', 'development-qa1-far.pt'):
        path = prepared/name
        excluded.update(row['group'] for row in torch.load(path, weights_only=True))
        paths.append(path)
    original = json.loads((source/'qa1-0k.json').read_text())
    indices = list(range(60, 80))
    group_by_index = {index: story_group(original[index]['input']) for index in indices}
    if excluded.intersection(group_by_index.values()):
        raise ValueError('Reserved source group overlaps training or development')
    rows = []
    prompt_format = default_format(tokenizer)
    for length in ('0k', '2k', '4k', '16k', '64k'):
        path = source/f'qa1-{length}.json'
        records = json.loads(path.read_text())
        paths.append(path)
        for index in indices:
            record = records[index]
            document = tokenizer.encode(record['input'], add_special_tokens=False)+[document_separator(tokenizer)]
            prompt = question_tokens(tokenizer, record['question'], prompt_format)
            rows.append({'id': f'test/qa1/{length}/{index}', 'task': 1, 'length': length,
                         'source_index': index, 'group': group_by_index[index],
                         'document_ids': torch.tensor([document]), 'prompt_ids': torch.tensor([prompt]),
                         'question': record['question'], 'target': record['target']})
    output = args.output/'cases.pt'
    torch.save(rows, output)
    restored = torch.load(output, weights_only=True)
    for first, second in zip(rows, restored, strict=True):
        torch.testing.assert_close(first['document_ids'], second['document_ids'], rtol=0, atol=0)
        torch.testing.assert_close(first['prompt_ids'], second['prompt_ids'], rtol=0, atol=0)
        if (first['id'], first['question'], first['target']) != (second['id'], second['question'], second['target']):
            raise AssertionError('Reserved metadata changed during serialization')
    paths.append(Path(__file__))
    report = {'source_indices': indices, 'prepared_presentations': len(rows),
              'distinct_story_groups': len(set(group_by_index.values())),
              'overlap_with_train_or_development_groups': 0,
              'evaluation_counts': {'0k': 20, '2k': 20, '4k': 20, '16k': 10, '64k': 5},
              'source_revision': 'ee0d588794c7ac098062ee0d247c733d62e94fe2',
              'reservation_status': 'Prepared before remaining initialization/paired-training stages; no model evaluation.',
              'prior_history_limit': 'No matching IDs in inspected local prediction logs; remote history was not exhaustively audited.',
              'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
              'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
              'output_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    (args.output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('prepared_presentations', 'distinct_story_groups',
                                                  'overlap_with_train_or_development_groups')}))


if __name__ == '__main__':
    main()
