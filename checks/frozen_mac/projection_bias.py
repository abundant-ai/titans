"""Measure convolution-bias effects on recorded frozen-Qwen attention outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from checks.frozen_mac.diagnosis import average_cosine
from titans import TitansConfig
from titans.methods.titans import NeuralMemory, project_tokens


@torch.no_grad()
def compare_projections(traces: Path, source_report: Path) -> dict[str, object]:
    """Reproduce fresh geometry, then zero only query/key convolution biases.

    Fresh layer parameters are recreated with the exact study seed. Recorded
    attention outputs are replayed without loading Qwen. The unmodified result
    must reproduce every original per-document key-cosine measurement. Bias is
    then zeroed for queries and keys without changing any weight, input, value
    projection or write/read rule.

    Args:
        traces: Serialized target-free source activations from the GPU diagnostic.
        source_report: Completed diagnostic JSON containing the reference geometry.

    Returns:
        Per-document preactivation power and pairwise key cosines for both settings,
        together with exact input hashes. This measures geometry, not QA accuracy.
    """
    raw = torch.load(traces, weights_only=True)
    reference = json.loads(source_report.read_text())['conditions']['7-14-21-27']['fresh']['geometry']
    options = TitansConfig(memory_layers=(7, 14, 21, 27), compile_kernels=False,
                           gate_bias=0., max_inner_learning_rate=0.001,
                           initial_forget_half_life=65536)
    rows = []
    for layer in options.memory_layers:
        torch.manual_seed(28112026+layer)
        memory = NeuralMemory(1536, options)
        width = options.memory_dim
        for index, record in enumerate(raw):
            hidden = record['write_inputs'][layer]
            state = memory.initial_state()
            original = project_tokens(hidden, state.conv_tail, memory.qkv.weight,
                                      memory.conv.weight, memory.conv.bias,
                                      memory.gates.weight, memory.gates.bias,
                                      options.max_inner_learning_rate)
            bias_intervention = memory.conv.bias.clone()
            bias_intervention[:2*width] = 0
            unbiased = project_tokens(hidden, state.conv_tail, memory.qkv.weight,
                                      memory.conv.weight, bias_intervention,
                                      memory.gates.weight, memory.gates.bias,
                                      options.max_inner_learning_rate)
            original_cosine = average_cosine(original[1])
            expected = reference[str(layer)][index]['key_pair_cosine']
            if abs(original_cosine-expected) > 2e-6:
                raise AssertionError('Offline fresh projection failed to reproduce the GPU trace')
            torch.testing.assert_close(original[2], unbiased[2], rtol=0, atol=0)
            projected = F.linear(hidden, memory.qkv.weight)
            context = torch.cat((state.conv_tail, projected.transpose(1, 2)), dim=-1)
            signal = F.conv1d(context, memory.conv.weight, groups=3*width)[:, width:2*width]
            bias = memory.conv.bias[width:2*width]
            rows.append({'id': record['id'], 'layer': layer,
                         'key_signal_rms': float(signal.square().mean().sqrt()),
                         'key_bias_rms': float(bias.square().mean().sqrt()),
                         'key_cosine_original': original_cosine,
                         'key_cosine_zero_bias': average_cosine(unbiased[1]),
                         'value_rms_original': float(original[2].square().mean().sqrt()),
                         'value_rms_zero_bias': float(unbiased[2].square().mean().sqrt())})
    return {'claim': 'Query/key bias removal changes fresh-key geometry while preserving values; QA untested.',
            'seed': 28112026, 'rows': rows,
            'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in (traces, source_report)}}


def main() -> None:
    """Replay recorded inputs and save the finite, observational projection comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, required=True)
    parser.add_argument('--source-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare_projections(args.traces, args.source_report)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'cases': len(result['rows']), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
