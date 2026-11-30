"""Check that paired updates require different answers from identical stored sources."""

import random

import pytest
import torch

from checks.frozen_mac.continuation import sample_training_rows
from checks.frozen_mac.person_questions import TrainingCase


def case(person: str, target: str) -> TrainingCase:
    """Build a complete sampling fixture; token values are not used for model training.

    Args:
        person: Identifier distinguishing questions about the same document.
        target: Final location used to construct an incompatible-answer pair.

    Returns:
        A typed record with shared source tokens and separate prompt/teacher fields.
    """
    return {'id': person, 'task': 1, 'length': '0k', 'group': 'g',
            'document_ids': torch.tensor([[10, 11]]), 'qa_input_ids': torch.tensor([[12, 13]]),
            'qa_labels': torch.tensor([[-100, 14]]), 'prompt_ids': torch.tensor([[12]]),
            'question': f'Where is {person}?', 'target': target}


def test_paired_sampling_rejects_one_answer_for_everyone() -> None:
    """Require different gold answers and identical documents within each sampled pair."""
    rows = [case('Mary', 'kitchen'), case('John', 'kitchen'), case('Sandra', 'garden')]
    groups = [{'source_id': 'source', 'group': 'g', 'queries': rows}]
    selected = sample_training_rows(rows, groups, random.Random(7))
    assert len(selected) == 4
    for first, second in (selected[:2], selected[2:]):
        assert first['id'] != second['id']
        assert first['target'] != second['target']
        assert torch.equal(first['document_ids'], second['document_ids'])
    assert [row['id'] for row in selected] == [row['id'] for row in sample_training_rows(rows, groups, random.Random(7))]
    with pytest.raises(ValueError, match='distinct final locations'):
        sample_training_rows(rows, [{'source_id': 'source', 'group': 'g', 'queries': rows[:2]}], random.Random(7))
