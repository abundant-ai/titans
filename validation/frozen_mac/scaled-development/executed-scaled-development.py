"""Construct longer development contexts by expanding book text between unchanged facts."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from titans.data.chat import document_separator, tokenizer_fingerprint

FACT_PATTERN = (r'\b(?:Mary|John|Sandra|Daniel) (?:travelled|journeyed|went back|went|moved) '
                r'to the (?:bathroom|bedroom|garden|hallway|kitchen|office)\.')


def expand_book_text(text: str, factor: int) -> str:
    """Repeat only non-fact spans while preserving each QA1 movement exactly once.

    Args:
        text: An official development book presentation with verified QA1 facts.
        factor: Positive repetition count for every intervening book-text span.

    Returns:
        A longer controlled development source. Fact order, count and wording are
        identical; newline-separated repetitions increase distractor distance. This
        is a constructed length-generalization check, not an official longer split.
    """
    if factor < 1:
        raise ValueError('Book expansion factor must be positive')
    facts = list(re.finditer(FACT_PATTERN, text))
    if not facts:
        raise ValueError('Development source contains no recognized QA1 facts')
    result = []
    start = 0
    for fact in facts:
        noise = text[start:fact.start()]
        result.append('\n'.join([noise]*factor) if noise else '')
        result.append(fact.group())
        start = fact.end()
    tail = text[start:]
    result.append('\n'.join([tail]*factor) if tail else '')
    expanded = ''.join(result)
    if re.findall(FACT_PATTERN, expanded) != [fact.group() for fact in facts]:
        raise AssertionError('Expanding book text changed the facts')
    return expanded


def main() -> None:
    """Save fixed 8x/32x development expansions before further model evaluation.

    Use the first twenty pre-existing development sources at 8x and the first five
    at 32x. Verify their official 2K facts, question and answer against their clean
    source, expand only the distractors, and retain canonical questions for paired
    formatting diagnostics. All labels are for scoring; no training data is written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base = args.task/'experiment/babilong'
    prepared = base/'prepared/development-qa1-expanded.pt'
    official = base/'source/train/qa1-2k.json'
    tokenizer = AutoTokenizer.from_pretrained(args.task/'experiment/data-qwen/tokenizer', local_files_only=True)
    development = torch.load(prepared, weights_only=True)
    source = json.loads(official.read_text())
    separator = document_separator(tokenizer)
    args.output.mkdir(parents=True)
    outputs = {}
    for factor, count in ((8, 20), (32, 5)):
        rows = []
        for row in development[:count]:
            record = source[int(row['id'].rsplit('/', 1)[1])]
            clean = tokenizer.decode(row['document_ids'][0], skip_special_tokens=True)
            if (re.findall(FACT_PATTERN, clean) != re.findall(FACT_PATTERN, record['input'])
                    or row['question'] != record['question'].strip() or row['target'] != record['target']):
                raise ValueError('Official development source differs from its clean counterpart')
            expanded = expand_book_text(record['input'], factor)
            ids = tokenizer.encode(expanded, add_special_tokens=False)+[separator]
            rows.append({**row, 'id': row['id'].replace('/0k/', f'/scaled{factor}/'),
                         'length': f'scaled{factor}', 'document_ids': torch.tensor([ids])})
        destination = args.output/f'development-qa1-scaled{factor}.pt'
        torch.save(rows, destination)
        lengths = [row['document_ids'].shape[1] for row in rows]
        outputs[destination.name] = {'n': count, 'factor': factor, 'minimum_tokens': min(lengths),
                                     'maximum_tokens': max(lengths),
                                     'sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    manifest = {'development_only': True, 'official_longer_split': False,
                'construction': 'Repeat only non-fact book spans; keep all original movement facts once, in order.',
                'tokenizer_sha256': tokenizer_fingerprint(tokenizer), 'outputs': outputs,
                'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (prepared, official, Path(__file__))}}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (args.output/'executed-scaled-development.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(outputs))


if __name__ == '__main__':
    main()
