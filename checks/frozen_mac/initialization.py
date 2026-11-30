"""Controlled changes to phi initialization, preserving the MAC architecture."""

import gc
import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import torch

from checks.frozen_mac.study import StudyConfig, make_model, run_condition
from titans import TitansModel

Initialization = Literal['default', 'zero_qk_bias', 'identity_qk_conv']


@torch.no_grad()
def initialize_query_keys(model: TitansModel, mode: Initialization) -> None:
    """Change only fresh query/key convolution parameters before training begins.

    Args:
        model: Newly constructed frozen decoder with fresh memory parameters.
        mode: Default leaves every parameter unchanged; zero_qk_bias removes the
            shared random query/key offset; identity_qk_conv additionally starts
            their causal filters as identity filters. Value filters, fast matrices,
            output projections and all decoder tensors remain unchanged. Modified
            parameters stay trainable throughout the experiment.
    """
    if mode not in ('default', 'zero_qk_bias', 'identity_qk_conv'):
        raise ValueError(f'Unknown initialization: {mode}')
    if mode == 'default':
        return
    for memory in model.memories.values():
        channels = 2*memory.config.memory_dim
        memory.conv.bias[:channels].zero_()
        if mode == 'identity_qk_conv':
            memory.conv.weight[:channels].zero_()
            memory.conv.weight[:channels, 0, -1] = 1.


def initialized_factory(mode: Initialization) -> Callable[[tuple[int, ...], StudyConfig], TitansModel]:
    """Capture one initialization rule while retaining the original model constructor.

    Args:
        mode: Initialization applied only to the newly constructed Q/K convolution.

    Returns:
        A factory with the study constructor's contract. Its decoder, value
        projections and all other fresh parameters match the ordinary seed.
    """
    def construct(layers: tuple[int, ...], config: StudyConfig) -> TitansModel:
        """Construct frozen-Qwen MAC and adjust only the declared fresh Q/K rows.

        Args:
            layers: Fixed placement condition.
            config: Shared seed, budget and inner write-rate limit.

        Returns:
            Fresh model with all original Qwen tensors frozen.
        """
        model = make_model(layers, config)
        initialize_query_keys(model, mode)
        return model
    return construct


def run_initializations(out: Path, config: StudyConfig,
                        checkpoint_callback: Callable[[], None] | None = None) -> dict[str, object]:
    """Run both initialization conditions sequentially using the original study loop.

    Args:
        out: New output directory for predictions, phi-only adapters and reports.
        config: Shared optimization budget and seed, matching the baseline condition.
        checkpoint_callback: Optional durable-storage commit after a completed condition.
            Sandbox volume mounts also commit automatically in the background and on exit.

    Returns:
        Two reports with unchanged decoder hashes and explicit initialization names.
        The original study constructor is restored even if training raises.
    """
    out.mkdir()
    result = {'baseline': 'frozen-mac-layers-20261128/21', 'conditions': {},
              'concurrent_h100_limit': 1}
    for mode in ('zero_qk_bias', 'identity_qk_conv'):
        with patch('checks.frozen_mac.study.make_model', initialized_factory(mode)):
            report = run_condition((21,), config, out/mode)
        report['initialization'] = mode
        (out/mode/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        result['conditions'][mode] = report
        (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        if checkpoint_callback is not None:
            checkpoint_callback()
        gc.collect()
        torch.cuda.empty_cache()
    return result
