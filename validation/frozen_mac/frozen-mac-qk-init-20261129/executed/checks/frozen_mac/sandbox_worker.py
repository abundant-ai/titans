"""Run the frozen-MAC initialization experiment inside an isolated GPU sandbox."""

import argparse
from pathlib import Path

import torch

from checks.frozen_mac.initialization import run_initializations
from checks.frozen_mac.study import StudyConfig


def main() -> None:
    """Check the one-H100 invariant and execute the two sequential conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name():
        raise RuntimeError('This experiment requires exactly one visible H100')
    print('device', torch.cuda.get_device_name(), flush=True)
    run_initializations(Path('/runs')/args.name, StudyConfig())
    print('experiment complete', args.name, flush=True)


if __name__ == '__main__':
    main()
