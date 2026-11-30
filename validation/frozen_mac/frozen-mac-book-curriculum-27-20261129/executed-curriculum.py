"""Sample short, distant and book-interleaved training pairs with verified addresses."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

from checks.frozen_mac.alignment import FactAddress
from checks.frozen_mac.distant_training import DistantGroup, crop_document
from checks.frozen_mac.interleaved_training import InterleavedGroup
from checks.frozen_mac.person_questions import PersonGroup, TrainingCase

Group = TypeVar('Group', bound=PersonGroup)


@dataclass(frozen=True)
class BookCurriculum:
    """Fixed prefix-distance stages; full interleaved sources are never truncated."""

    gaps: tuple[int, ...] = (256, 512, 1024, 2048)


def choose_pair(groups: Sequence[Group], rng: random.Random) -> tuple[Group, list[TrainingCase]]:
    """Choose one source and two questions with different final room targets.

    Args:
        groups: Nonempty verified training groups with at least two distinct rooms.
        rng: Experiment-owned sampler whose state is included in checkpoints.

    Returns:
        The selected source group and two original, unmodified question records.
        Invalid groups raise instead of silently weakening the selection task.
    """
    group = groups[rng.randrange(len(groups))]
    queries = group['queries']
    pairs = [(left, right) for index, left in enumerate(queries)
             for right in queries[index+1:] if left['target'] != right['target']]
    if not pairs:
        raise ValueError('Book curriculum requires paired people with distinct final rooms')
    return group, list(pairs[rng.randrange(len(pairs))])


def sample_book_rows(short: Sequence[PersonGroup], distant: Sequence[DistantGroup],
                     interleaved: Sequence[InterleavedGroup], rng: random.Random,
                     addresses: dict[str, FactAddress], *, step: int, steps: int,
                     config: BookCurriculum) -> tuple[list[TrainingCase], dict[str, float]]:
    """Combine one short pair with one distant or official interleaved book pair.

    Each update always includes a short source to preserve established retrieval.
    A fair random draw chooses the long source family independently of the outer
    ordinary-context schedule. Distant sources grow through the declared gap
    stages; interleaved sources keep every official token. Verified long-source
    addresses enter the caller's cache before any question wording augmentation.

    Args:
        short: Existing unique short training sources.
        distant: Facts-first sources followed by training-only book distractors.
        interleaved: Official book presentations with facts spread through the text.
        rng: Owned record sampler; no global random state is read.
        addresses: Training-only metadata cache keyed by unique question/crop IDs.
        step: One-based current optimizer update.
        steps: Fixed total budget, defining equal-duration distance stages.
        config: Explicit ordered gap sizes, bounded by the prepared source length.

    Returns:
        Four prepared questions and numerical sampling metrics. All source targets
        and fact positions remain fixed; gap-specific IDs prevent stale metadata.
    """
    if not 1 <= step <= steps or not config.gaps or any(gap <= 0 for gap in config.gaps):
        raise ValueError('Invalid book-curriculum stage or gap configuration')
    _, selected = choose_pair(short, rng)
    use_distant = rng.randrange(2) == 0
    pool = distant if use_distant else interleaved
    group, queries = choose_pair(pool, rng)
    gap = config.gaps[min(len(config.gaps)-1, (step-1)*len(config.gaps)//steps)]
    for row in queries:
        metadata = group['addresses'][row['id']]
        address = FactAddress(tuple(metadata['positions']), metadata['target'], metadata['query_position'])
        if use_distant:
            if 'fact_boundary' not in group:
                raise ValueError('Distant curriculum source lacks its declared fact boundary')
            identifier = row['id']+f'/gap/{gap}'
            row = {**row, 'id': identifier,
                   'document_ids': crop_document(row['document_ids'], group['fact_boundary'], gap)}
        addresses[row['id']] = address
        selected.append(row)
    return selected, {'distant_examples': float(2*use_distant),
                       'interleaved_examples': float(2*(not use_distant)),
                       'distant_gap': float(gap) if use_distant else 0.}
