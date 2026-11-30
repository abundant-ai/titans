"""Prepare actual book-interleaved training sources with verified writer addresses."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from checks.frozen_mac.alignment import AddressRecord, FactAddress
from checks.frozen_mac.person_questions import (
    PersonGroup,
    TrainingCase,
    augment_questions,
    final_locations,
)
from checks.frozen_mac.scaled_development import expand_book_text
from titans.data.chat import document_separator, tokenizer_fingerprint


class InterleavedGroup(PersonGroup):
    """Ordinary paired training queries with their actual book-context fact addresses."""

    addresses: dict[str, AddressRecord]


def prepare_groups(rows: list[TrainingCase], records: list[dict[str, str]],
                   tokenizer: PreTrainedTokenizerBase, excluded: set[str], *,
                   expansion_factor: int = 1
                   ) -> tuple[list[InterleavedGroup], dict[str, int]]:
    """Replace short sources with their official 2K presentations and verify every fact.

    First validate all original short answers and construct paired-person questions.
    For every original record, require that its official book presentation contains
    exactly the same ordered QA1 movement sentences, question and target. Locate
    the last room token for each person using offsets in the complete book text.
    Return only eligible paired groups, preserving the full official source text.

    Args:
        rows: Existing short training examples selected before model evaluation.
        records: Official 2K training records indexed by the source suffix in row IDs.
        tokenizer: Original Qwen tokenizer with character-offset support.
        excluded: Development/reserved story groups prohibited from training.
        expansion_factor: Repeat each non-fact book span this many times. One
            retains the exact official source. Larger values keep every fact once
            and in order, providing training-only length augmentation.

    Returns:
        Paired questions over official book-interleaved documents, training-only
        writer addresses and verification counts. Unknown grammar, extra/missing
        movement facts, changed labels, or ambiguous token offsets raise.
    """
    if expansion_factor < 1:
        raise ValueError('Training expansion factor must be positive')
    groups, counts = augment_questions(rows, tokenizer, excluded)
    family = 'interleaved2k' if expansion_factor == 1 else f'interleaved2k-expanded{expansion_factor}'
    pattern = (r'\b(Mary|John|Sandra|Daniel) (?:travelled|journeyed|went back|went|moved) '
               r'to the (bathroom|bedroom|garden|hallway|kitchen|office)\.')
    sources = {}
    separator = document_separator(tokenizer)
    for row in rows:
        clean = tokenizer.decode(row['document_ids'][0], skip_special_tokens=True)
        record = records[int(row['id'].rsplit('/', 1)[1])]
        matches = list(re.finditer(pattern, record['input']))
        if [match.group() for match in re.finditer(pattern, clean)] != [match.group() for match in matches]:
            raise ValueError(f'Official interleaved facts changed order/content: {row["id"]}')
        if record['question'].strip() != row['question'] or record['target'] != row['target']:
            raise ValueError('Official presentation does not match its original training question/target')
        text = record['input'] if expansion_factor == 1 else expand_book_text(record['input'], expansion_factor)
        matches = list(re.finditer(pattern, text))
        people = tuple(final_locations(clean))
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        endpoints = {}
        for match in matches:
            final_room_character = match.end()-2
            positions = [index for index, (start, end) in enumerate(encoded['offset_mapping'])
                         if start <= final_room_character < end]
            if len(positions) != 1:
                raise ValueError('Last room character must identify exactly one actual writer token')
            endpoints[match[1]] = positions[0]
        ids = encoded['input_ids']+[separator]
        if tokenizer.encode(tokenizer.decode(ids[:-1], skip_special_tokens=False), add_special_tokens=False) != ids[:-1]:
            raise ValueError('Official book text failed public-ingestion token round trip')
        sources[row['id']] = (torch.tensor([ids]), people, tuple(endpoints[person] for person in people))
    output = []
    for group in groups:
        ids, people, positions = sources[group['source_id']]
        queries = []
        addresses = {}
        for row in group['queries']:
            person = row['question'][len('Where is '):-1]
            identifier = row['id'].replace('/0k/', f'/{family}/')
            queries.append({**row, 'id': identifier, 'length': family, 'document_ids': ids})
            addresses[identifier] = asdict(FactAddress(positions, people.index(person), row['prompt_ids'].shape[1]-1))
        output.append({**group, 'source_id': group['source_id'].replace('/0k/', f'/{family}/'),
                       'queries': queries, 'addresses': addresses})
    return output, {**counts, 'official_fact_sequences_verified': len(rows)}


def main() -> None:
    """Save actual interleaved training groups and hashes, without evaluating a model.

    Use the same first 600 short training records as the existing distant split.
    Exclude development and both reservations. Verify every original label and
    official source's ordered facts, then round-trip the paired tensors and their
    addresses. Record counts and hashes in a new, non-overwriting artifact directory.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reserved', type=Path, nargs='+', required=True)
    parser.add_argument('--expansion-factor', type=int, default=1)
    args = parser.parse_args()
    base = args.task/'experiment/babilong'
    training = base/'prepared/train-qa1-expanded.pt'
    official = base/'source/train/qa1-2k.json'
    exclusions = [base/'prepared/development-qa1-expanded.pt', base/'prepared/development-qa1-far.pt', *args.reserved]
    excluded = {row['group'] for path in exclusions for row in torch.load(path, weights_only=True)}
    tokenizer = AutoTokenizer.from_pretrained(args.task/'experiment/data-qwen/tokenizer', local_files_only=True)
    groups, counts = prepare_groups(torch.load(training, weights_only=True)[:600],
                                   json.loads(official.read_text()), tokenizer, excluded,
                                   expansion_factor=args.expansion_factor)
    args.output.mkdir(parents=True)
    suffix = '' if args.expansion_factor == 1 else f'-expanded{args.expansion_factor}'
    target = args.output/f'train-qa1-interleaved{suffix}-person-groups.pt'
    torch.save(groups, target)
    restored = torch.load(target, weights_only=True)
    for original, reloaded in zip(groups, restored, strict=True):
        if original['addresses'] != reloaded['addresses']:
            raise AssertionError('Writer address metadata changed on reload')
        for left, right in zip(original['queries'], reloaded['queries'], strict=True):
            torch.testing.assert_close(left['document_ids'], right['document_ids'], rtol=0, atol=0)
    manifest = {'counts': counts, 'training_only': True, 'source_limit': 600,
                'expansion_factor': args.expansion_factor,
                'minimum_tokens': min(group['queries'][0]['document_ids'].shape[1] for group in groups),
                'maximum_tokens': max(group['queries'][0]['document_ids'].shape[1] for group in groups),
                'overlap_with_excluded_groups': 0, 'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
                'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (training, official, *exclusions, Path(__file__))},
                'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
