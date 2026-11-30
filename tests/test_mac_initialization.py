"""Verify that the initialization comparison changes exactly its declared tensors."""

import pytest
import torch

from checks.frozen_mac.initialization import Initialization, initialize_query_keys
from titans import TitansModel


@pytest.mark.parametrize('mode', ['default', 'zero_qk_bias', 'identity_qk_conv'])
def test_initialization_scope(tiny_model: TitansModel, mode: Initialization) -> None:
    """Keep Qwen and value channels bitwise fixed while changing the declared Q/K rows.

    Args:
        tiny_model: Offline frozen decoder with two fresh neural memories.
        mode: Experimental initialization condition.
    """
    before = {name: value.detach().clone() for name, value in tiny_model.state_dict().items()}
    initialize_query_keys(tiny_model, mode)
    for name, value in tiny_model.state_dict().items():
        if name.startswith('memories.') and mode != 'default':
            memory = tiny_model.memories[name.split('.')[1]]
            channels = 2*memory.config.memory_dim
            if name.endswith('conv.bias'):
                torch.testing.assert_close(value[:channels], torch.zeros_like(value[:channels]), rtol=0, atol=0)
                torch.testing.assert_close(value[channels:], before[name][channels:], rtol=0, atol=0)
                continue
            if mode == 'identity_qk_conv' and name.endswith('conv.weight'):
                expected = torch.zeros_like(value[:channels])
                expected[:, 0, -1] = 1.
                torch.testing.assert_close(value[:channels], expected, rtol=0, atol=0)
                torch.testing.assert_close(value[channels:], before[name][channels:], rtol=0, atol=0)
                continue
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    for memory in tiny_model.memories.values():
        inner = {id(parameter) for parameter in memory.inner_parameters()}
        assert all(parameter.requires_grad != (id(parameter) in inner)
                   for parameter in memory.parameters())
