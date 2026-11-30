"""Verify paired inference rejects unequal or mismatched story allocations."""

import pytest
import torch

from checks.frozen_mac.balanced_ordinary import paired_groups
from checks.frozen_mac.verification import EvaluationCase


@pytest.mark.parametrize('change', ['none', 'denominator', 'missing', 'group', 'order', 'question', 'target', 'prompt', 'duplicate'])
def test_balanced_allocation_requires_identical_story_questions(change: str) -> None:
    """Accept matched pairs and reject denominator or identity changes before decoding.

    Args:
        change: Independent allocation defect, or none for the valid control.
    """
    cases: list[EvaluationCase] = [
        {'id': f'{length}/{group}', 'group': group, 'length': length,
         'question': f'Where is {group}?', 'target': 'garden',
         'document_ids': torch.tensor([[1, 2]]), 'prompt_ids': torch.tensor([[3, 4]])}
        for length in ('0k', '64k') for group in ('alice', 'bob')
    ]
    counts = {'0k': 2, '64k': 2}
    if change == 'denominator':
        counts['64k'] = 1
    elif change == 'missing':
        cases.pop()
    elif change == 'group':
        cases[-1]['group'] = 'charlie'
    elif change == 'order':
        cases[-2:] = reversed(cases[-2:])
    elif change == 'question':
        cases[-1]['question'] = 'Where is Charlie?'
    elif change == 'target':
        cases[-1]['target'] = 'office'
    elif change == 'prompt':
        cases[-1]['prompt_ids'] = torch.tensor([[9]])
    elif change == 'duplicate':
        cases[-1]['id'] = cases[0]['id']
    if change == 'none':
        assert paired_groups(cases, counts) == ['alice', 'bob']
    else:
        with pytest.raises(ValueError):
            paired_groups(cases, counts)
