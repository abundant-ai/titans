"""Independently audit the complete balanced ordinary-inference result locally."""

import hashlib
import json
import re
from pathlib import Path

import torch

root = Path(__file__).resolve().parent
base = root.parent
report = json.loads((root/'result.json').read_text())
protocol = json.loads((root/'protocol.json').read_text())
provenance = json.loads((root/'provenance.json').read_text())
reservation = base/protocol['reservation']
assert hashlib.sha256((reservation/'cases.pt').read_bytes()).hexdigest() == protocol['cases_sha256']
assert hashlib.sha256((reservation/'manifest.json').read_bytes()).hexdigest() == protocol['manifest_sha256']
cases = torch.load(reservation/'cases.pt', weights_only=True)
rows = [json.loads(line) for line in (root/'predictions.jsonl').read_text().splitlines()]
prior = {row['id']: row for row in map(json.loads, (base/protocol['source']/'reserved-predictions.jsonl').read_text().splitlines())}
assert len(rows) == len(cases) == protocol['presentations'] == 90
assert len({row['id'] for row in rows}) == len(rows)
assert [row['id'] for row in rows] == [case['id'] for case in cases]
counts = {length: {'correct': 0, 'n': 0} for length in protocol['evaluation_counts']}
groups_by_length = {length: [] for length in counts}
failures = []
reproduced = 0
for row, case in zip(rows, cases, strict=True):
    assert all(row[key] == case[key] for key in ('id', 'group', 'length', 'target'))
    assert row['document_tokens'] == case['document_ids'].shape[1]
    hit = ' '.join(re.findall(r'\w+', row['generated'].casefold())) == case['target'].casefold()
    assert hit == row['correct']
    counts[row['length']]['n'] += 1
    counts[row['length']]['correct'] += int(hit)
    groups_by_length[row['length']].append(row['group'])
    if not hit:
        failures.append({'id': row['id'], 'expected': row['target'], 'generated': row['generated']})
    if row['id'] in prior:
        assert row['generated'] == prior[row['id']]['answers']['ordinary_temporary']
        assert row['prior_exact_match'] is True
        reproduced += 1
    else:
        assert row['prior_exact_match'] is None
assert reproduced == len(prior) == report['previous_answers_reproduced'] == 69
assert counts == report['ordinary']
assert {length: entry['n'] for length, entry in counts.items()} == protocol['evaluation_counts']
assert all(groups == protocol['groups'] for groups in groups_by_length.values())
assert len(set(protocol['groups'])) == 18
assert report['decoder_sha256_before'] == report['decoder_sha256_after']
assert report['phi_sha256_before'] == report['phi_sha256_after']
assert report['persistent_unchanged'] and report['decoder_trainable_parameters'] == 0
assert report['outer_training_updates'] == 0 and report['gpu_count'] == 1
assert not report['extra_prequestion_reset'] and report['memory_policy'] == 'temporary'
for filename in ('balanced_ordinary.py', 'verification.py', 'sandbox_worker.py', 'run_frozen_mac_sandbox.py'):
    matches = [digest for path, digest in provenance['input_sha256'].items() if Path(path).name == filename]
    assert len(matches) == 1
    assert hashlib.sha256((root/('executed-'+filename)).read_bytes()).hexdigest() == matches[0]
assert json.loads((root/'exit.json').read_text())['exit_code'] == 0
audit = {'ordinary': counts, 'presentations': len(rows), 'distinct_story_groups': 18,
         'identical_ordered_groups_at_every_length': True, 'prior_exact_reproductions': reproduced,
         'additional_presentations': len(rows)-reproduced, 'source_archives_match_launch': True,
         'parameter_hashes_unchanged': True, 'failures': failures,
         'actual_source_tokens': {length: {'min': min(row['document_tokens'] for row in rows if row['length'] == length),
                                          'max': max(row['document_tokens'] for row in rows if row['length'] == length)}
                                  for length in counts},
         'artifact_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                             for name in ('result.json', 'predictions.jsonl', 'protocol.json', 'provenance.json', 'audit-results.py')}}
(root/'independent-prediction-audit.json').write_text(json.dumps(audit, indent=2)+'\n')
print(json.dumps({key: value for key, value in audit.items() if key not in ('failures', 'artifact_sha256')}, indent=2))
