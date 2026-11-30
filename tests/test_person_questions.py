"""Keep training-label augmentation strict about unsupported story semantics."""

import pytest

from checks.frozen_mac.person_questions import final_locations


def test_final_locations_respects_later_moves() -> None:
    """Retain every person's last location when the same person appears again."""
    assert final_locations('Mary went to the kitchen. John moved to the garden. '
                           'Mary went back to the office.') == {'Mary': 'office', 'John': 'garden'}


@pytest.mark.parametrize('story', ['', 'Mary did not go to the kitchen.',
                                 'Mary moved to the garden. John picked up the apple.'])
def test_unknown_semantics_are_rejected(story: str) -> None:
    """Reject unsupported sentences instead of silently generating training labels.

    Args:
        story: An empty source or a source containing facts outside positive QA1.
    """
    with pytest.raises(ValueError):
        final_locations(story)
