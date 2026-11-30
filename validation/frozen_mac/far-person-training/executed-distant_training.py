"""Prepare paired-person distant training data without parsing book distractors as facts."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from checks.frozen_mac.alignment import fact_address
from checks.frozen_mac.person_questions import PersonGroup, TrainingCase, augment_questions
from titans.data.chat import document_separator, tokenizer_fingerprint


class DistantCase(TrainingCase):
    """Existing training example with the precise fact prefix and curriculum boundary."""

    fact_tokens: int
    fact_boundary: int
    maximum_filler_tokens: int
    distractor_cycle_tokens: int


class DistantGroup(PersonGroup):
    """Paired queries over unchanged book-token suffixes with training-only addresses."""

    fact_boundary: int
    fact_tokens: int
    addresses: dict[str, dict[str, tuple[int, ...] | int]]


def crop_document(ids: Tensor, fact_boundary: int, gap: int) -> Tensor:
    """Take a causal distant-context prefix with its explicit final separator.

    Args:
        ids: Complete prepared source including one final document separator.
        fact_boundary: First complete 16-token chunk after all fact tokens; the
            intervening positions contain genuine book text, not padding.
        gap: Positive number of later positions retained after that boundary.

    Returns:
        Exactly fact_boundary + gap tokens. Every retained content token is
        unchanged; the last token is the original source separator. Full-length
        cropping reproduces the prepared source exactly. Invalid lengths raise.
    """
    length = fact_boundary+gap
    if gap <= 0 or fact_boundary <= 0 or not fact_boundary < length <= ids.shape[1]:
        raise ValueError('Distant crop must retain facts and fit within the prepared source')
    return torch.cat((ids[:, :length-1], ids[:, -1:]), dim=1)


def prepare_groups(rows: list[DistantCase], tokenizer: PreTrainedTokenizerBase,
                   excluded_groups: set[str]) -> tuple[list[DistantGroup], dict[str, int]]:
    """Verify original training answers on exact fact prefixes, then restore all book tokens.

    The existing fact_tokens metadata identifies the end of the clean story.
    fact_boundary includes some book text and is used only for distance cropping.
    Augmentation checks every original gold and groups two or more distinct final
    locations. It never derives labels from distractors or development sources.

    Args:
        rows: Existing distant training split; every source must begin with its
            complete clean facts and end with the tokenizer's document separator.
        tokenizer: Original tokenizer used by the prepared dataset.
        excluded_groups: All development/reserved group keys to reject.

    Returns:
        Eligible paired groups with unchanged full documents and precomputed fact
        addresses, plus original-record verification and exclusion counts. Address
        metadata is for training only; inference consumes the ordinary document.
    """
    prefixes = []
    sources = {}
    for row in rows:
        if not 0 < row['fact_tokens'] <= row['fact_boundary'] < row['document_ids'].shape[1]:
            raise ValueError('Invalid distant fact boundary')
        if int(row['document_ids'][0, -1]) != document_separator(tokenizer):
            raise ValueError('Distant training source lacks its separator')
        prefixes.append({**row, 'document_ids': torch.cat(
            (row['document_ids'][:, :row['fact_tokens']], row['document_ids'][:, -1:]), dim=1)})
        sources[row['id']] = row
    groups, counts = augment_questions(prefixes, tokenizer, excluded_groups)
    output = []
    for group in groups:
        source = sources[group['source_id']]
        addresses = {row['id']: asdict(fact_address(row, tokenizer)) for row in group['queries']}
        queries = [{**row, 'document_ids': source['document_ids']} for row in group['queries']]
        output.append({**group, 'queries': queries, 'addresses': addresses,
                       'fact_boundary': source['fact_boundary'], 'fact_tokens': source['fact_tokens']})
    return output, counts


def main() -> None:
    """Save verified paired distant sources and declared causal curriculum crops.

    Load the existing training split and all excluded group keys, parse only its
    clean fact prefixes, verify all original answers, and produce paired questions.
    Check every intended crop preserves its prefix and the final separator, then
    save tensor data and hashes. No model or reserved outcome is evaluated.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reserved', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    prepared = args.task/'experiment/babilong/prepared'
    training = prepared/'train-qa1-far.pt'
    exclusions = [prepared/'development-qa1-expanded.pt', prepared/'development-qa1-far.pt', *args.reserved]
    excluded = {row['group'] for path in exclusions for row in torch.load(path, weights_only=True)}
    tokenizer = AutoTokenizer.from_pretrained(args.task/'experiment/data-qwen/tokenizer', local_files_only=True)
    groups, counts = prepare_groups(torch.load(training, weights_only=True), tokenizer, excluded)
    for group in groups:
        for row in group['queries']:
            for gap in (256, 512, 1024, 2048):
                cropped = crop_document(row['document_ids'], group['fact_boundary'], gap)
                torch.testing.assert_close(cropped[:, :-1], row['document_ids'][:, :cropped.shape[1]-1], rtol=0, atol=0)
                if gap == 2048:
                    torch.testing.assert_close(cropped, row['document_ids'], rtol=0, atol=0)
                if any(position >= group['fact_tokens'] for position in group['addresses'][row['id']]['positions']):
                    raise AssertionError('Training address entered the book distractor')
    args.output.mkdir(parents=True)
    target = args.output/'train-qa1-far-person-groups.pt'
    torch.save(groups, target)
    restored = torch.load(target, weights_only=True)
    if len(restored) != len(groups):
        raise AssertionError('Distant paired groups changed on reload')
    manifest = {'counts': counts, 'gaps': [256, 512, 1024, 2048], 'training_only': True,
                'overlap_with_excluded_groups': 0, 'tokenizer_sha256': tokenizer_fingerprint(tokenizer),
                'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in (training, *exclusions, Path(__file__))},
                'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
