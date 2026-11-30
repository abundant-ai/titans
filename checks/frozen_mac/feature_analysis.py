"""Check whether memory-room signals need weaker regularization or person conditioning."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from checks.frozen_mac.features import fit_ridge, score_ridge


def analyze_features(source: Path) -> dict[str, object]:
    """Compare fixed linear probes with and without the known question's person.

    Args:
        source: Completed feature export with separate training/development tensors.

    Returns:
        Every score for penalties 0.01, 0.1 and 1, both pooled and conditioned on
        person. Conditioning uses the question's person, not its room answer.
        Development labels only score predictions; no penalty or head is selected
        for model use. These diagnostics cannot establish absence of information.
    """
    torch.set_num_threads(4)
    features = torch.load(source, weights_only=True)
    train, dev = features['train'], features['development']
    results = {}
    for point in train:
        if not any(point.endswith(suffix) for suffix in
                   ('query-stored-read', 'query-memory-delta', 'query-host-read',
                    'query-empty-read', 'source-projected-value')):
            continue
        results[point] = {}
        for penalty in (0.01, 0.1, 1.):
            head = fit_ridge(train[point]['features'], train[point]['room'], 6, penalty)
            pooled = {split: score_ridge(head, data[point]['features'], data[point]['room'])
                      for split, data in (('train', train), ('development', dev))}
            conditional = {'train': {'correct': 0, 'n': 0}, 'development': {'correct': 0, 'n': 0}}
            people = {}
            for person in range(4):
                mask = train[point]['person'] == person
                person_head = fit_ridge(train[point]['features'][mask], train[point]['room'][mask], 6, penalty)
                people[str(person)] = {}
                for split, data in (('train', train), ('development', dev)):
                    mask = data[point]['person'] == person
                    score = score_ridge(person_head, data[point]['features'][mask], data[point]['room'][mask])
                    people[str(person)][split] = score
                    for key in ('correct', 'n'):
                        conditional[split][key] += score[key]
            results[point][str(penalty)] = {'pooled': pooled, 'conditioned': conditional, 'per_person': people}
    return {'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'results': results,
            'fixed_penalties': [0.01, 0.1, 1.], 'no_development_selection': True}


def main() -> None:
    """Save all prespecified probe variants and print compact development comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = analyze_features(args.source)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    for point, variants in report['results'].items():
        print(point, {key: {'pooled': value['pooled']['development']['correct'],
                           'conditioned': value['conditioned']['development']['correct'],
                           'n': value['pooled']['development']['n']} for key, value in variants.items()})


if __name__ == '__main__':
    main()
