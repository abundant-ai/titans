"""Validate the diagnostic ridge solve independently of its primal/dual shortcut."""

import pytest
import torch
from torch.nn import functional as F

from checks.frozen_mac.features import fit_ridge, score_ridge


@pytest.mark.parametrize(('rows', 'columns'), [(8, 24), (24, 8)])
def test_ridge_matches_augmented_least_squares(rows: int, columns: int) -> None:
    """Check both branches against an independent augmented QR least-squares solve.

    Args:
        rows: Training observations, below or above feature dimensionality.
        columns: Diagnostic feature width.
    """
    generator = torch.Generator().manual_seed(29)
    features = torch.randn(rows, columns, generator=generator, dtype=torch.float64)
    labels = torch.arange(rows) % 4
    penalty = 1.
    head = fit_ridge(features, labels, 4, penalty)
    values = (features-head['mean'])/head['scale']
    target = F.one_hot(labels, 4).double()-head['prior']
    augmented = torch.cat((values, (penalty*rows)**0.5*torch.eye(columns, dtype=torch.float64)))
    targets = torch.cat((target, torch.zeros(columns, 4, dtype=torch.float64)))
    reference = torch.linalg.lstsq(augmented, targets, driver='gels').solution
    torch.testing.assert_close(head['weight'], reference, rtol=1e-11, atol=1e-12)
    before = {key: value.clone() for key, value in head.items()}
    score_ridge(head, features, labels.roll(1))
    for key, value in head.items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
