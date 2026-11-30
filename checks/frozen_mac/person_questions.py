"""Prepare training-only questions that require selecting a person's stored fact."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from titans import prepare_answer
from titans.data.chat import default_format, question_tokens, tokenizer_fingerprint


class TrainingCase(TypedDict):
    """Prepared QA1 example with separate document, inference and teacher inputs."""

    id: str
    task: int
    length: str
    group: str
    document_ids: Tensor
    qa_input_ids: Tensor
    qa_labels: Tensor
    prompt_ids: Tensor
    question: str
    target: str


class PersonGroup(TypedDict):
    """All final-person-location questions for one unique training document."""

    source_id: str
    group: str
    queries: list[TrainingCase]


def final_locations(document: str) -> dict[str, str]:
    """Parse the five positive movement constructions present in QA1 training data.

    Args:
        document: Decoded short training story, with special tokens removed.

    Returns:
        Each named person's final location, in order of first mention. Every
        nonempty sentence must match the supported grammar; unknown constructions
        raise instead of silently generating potentially incorrect supervision.
    """
    state = {}
    pattern = (r'(Mary|John|Sandra|Daniel) '
               r'(?:travelled|journeyed|went|went back|moved) to the '
               r'(bathroom|bedroom|garden|hallway|kitchen|office)')
    for sentence in document.split('.'):
        if not sentence.strip():
            continue
        match = re.fullmatch(pattern, sentence.strip())
        if match is None:
            raise ValueError(f'Unsupported QA1 training sentence: {sentence!r}')
        person, room = match.groups()
        state[person] = room
    if not state:
        raise ValueError('QA1 training source has no parsed facts')
    return state


def augment_questions(rows: list[TrainingCase], tokenizer: PreTrainedTokenizerBase,
                      excluded_groups: set[str]) -> tuple[list[PersonGroup], dict[str, int]]:
    """Verify original training labels and ask about every person in each source.

    Development groups are rejected. Every original label must match the complete
    parsed story before any generated question is retained. Identical document
    token sequences are deduplicated; at least two distinct final locations are
    required so a paired update can penalize giving everyone the same answer.
    The parser is used only to prepare supervised training labels, never at inference.

    Args:
        rows: Existing QA1 training records only.
        tokenizer: Original Qwen tokenizer and chat template.
        excluded_groups: Development story groups that must not enter training.

    Returns:
        Unique eligible source groups and counts describing all verified/excluded
        records. Source tokens are unchanged and generated inference prompts contain
        only the question; teacher answer tokens remain in separate fields.
    """
    groups = []
    seen: dict[tuple[int, ...], str] = {}
    counts = {'original_records_verified': 0, 'duplicate_documents': 0,
              'single_location_documents': 0, 'eligible_documents': 0, 'questions': 0}
    prompt_format = default_format(tokenizer)
    for row in rows:
        if row['task'] != 1 or not row['id'].startswith('train/') or row['group'] in excluded_groups:
            raise ValueError('Augmentation requires an eligible training-only QA1 record')
        text = tokenizer.decode(row['document_ids'][0], skip_special_tokens=True)
        locations = final_locations(text)
        question = re.fullmatch(r'Where is (Mary|John|Sandra|Daniel)\?', row['question'])
        if question is None or locations.get(question[1]) != row['target']:
            raise ValueError(f'Original gold disagrees with parsed training story: {row["id"]}')
        counts['original_records_verified'] += 1
        key = tuple(row['document_ids'][0].tolist())
        if key in seen:
            if seen[key] != row['group']:
                raise ValueError('Identical source tokens have inconsistent story groups')
            counts['duplicate_documents'] += 1
            continue
        seen[key] = row['group']
        if len(set(locations.values())) < 2:
            counts['single_location_documents'] += 1
            continue
        queries = []
        for person, room in locations.items():
            prompt = f'Where is {person}?'
            teacher = prepare_answer(tokenizer, prompt, room, prompt_format=prompt_format)
            queries.append({'id': f'{row["id"]}/all-people/{person}', 'task': 1,
                            'length': row['length'], 'group': row['group'],
                            'document_ids': row['document_ids'],
                            'qa_input_ids': teacher.input_ids, 'qa_labels': teacher.next_token_labels,
                            'prompt_ids': torch.tensor([question_tokens(tokenizer, prompt, prompt_format)]),
                            'question': prompt, 'target': room})
        groups.append({'source_id': row['id'], 'group': row['group'], 'queries': queries})
        counts['eligible_documents'] += 1
        counts['questions'] += len(queries)
    return groups, counts


def main() -> None:
    """Prepare and round-trip training groups with input hashes and tokenizer identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    train = torch.load(args.train, weights_only=True)
    development = torch.load(args.development, weights_only=True)
    groups, counts = augment_questions(train, tokenizer, {row['group'] for row in development})
    target = args.output/'train-qa1-person-groups.pt'
    torch.save(groups, target)
    restored = torch.load(target, weights_only=True)
    if len(restored) != len(groups):
        raise AssertionError('Serialized group count changed')
    for first, second in zip(groups, restored, strict=True):
        for original, reloaded in zip(first['queries'], second['queries'], strict=True):
            for key in ('document_ids', 'qa_input_ids', 'qa_labels', 'prompt_ids'):
                torch.testing.assert_close(original[key], reloaded[key], rtol=0, atol=0)
    report = {'counts': counts, 'training_only': True, 'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
              'source_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in (args.train, args.development, Path(__file__))},
              'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    (args.output/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
