"""Check the memory recurrence and emitted reads at the archived Qwen adapter's full width."""

import argparse
import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F

from titans.methods.titans import (
    PRETRAINED_FORGET_HALF_LIFE,
    MemoryState,
    NeuralMemory,
    TitansConfig,
)


def literal_read(weights: tuple[Tensor, ...], query: Tensor) -> Tensor:
    """Evaluate the fitted two-layer residual memory on a single key or query.

    Args:
        weights: Unbatched fast-weight matrices from the inspected checkpoint.
        query: Input in the 128-dimensional associative space.

    Returns:
        Input plus normalized two-layer network output.
    """
    output = F.linear(F.gelu(F.linear(query, weights[0])), weights[1])
    return query + F.layer_norm(output, query.shape[-1:], eps=1e-5)


def reference(memory: NeuralMemory, hidden: Tensor, *, write: bool, post_write: bool
              ) -> tuple[Tensor, tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Execute the chunk-start gradient rule one token at a time using PyTorch autograd.

    Args:
        memory: Checkpoint parameters for projections, gates and initial memory.
        hidden: One unbatched sequence of decoder activations.
        write: Whether tokens can modify the stream's fast weights.
        post_write: Whether a closing token can read the update it just committed.

    Returns:
        Every projected read, the last committed weights and their momentum.
    """
    weights = tuple(w.detach().clone().requires_grad_() for w in memory.initial_weights)
    momentum = tuple(torch.zeros_like(w) for w in weights)
    committed = weights
    raw = F.linear(hidden, memory.qkv.weight).detach()
    padded = F.pad(raw, (0, 0, memory.config.conv_kernel - 1, 0))
    outputs = []
    for index, token in enumerate(hidden):
        window = padded[index:index + memory.config.conv_kernel].T
        projected = F.silu((window * memory.conv.weight[:, 0]).sum(dim=1) + memory.conv.bias)
        query, key, value = projected.detach().chunk(3)
        query, key = F.normalize(query, dim=0, eps=1e-6), F.normalize(key, dim=0, eps=1e-6)
        previous = committed
        if write:
            predicted = literal_read(committed, key)
            gradients = torch.autograd.grad((predicted - value).square().sum(), committed)
            alpha, eta, theta = memory.gates(token).detach().sigmoid()
            theta = theta * memory.config.max_inner_learning_rate
            momentum = tuple(eta * s - theta * g for s, g in zip(momentum, gradients, strict=True))
            weights = tuple(((1 - alpha) * w.detach() + s).detach()
                            for w, s in zip(weights, momentum, strict=True))
            if (index + 1) % memory.config.chunk_size == 0:
                committed = tuple(w.requires_grad_() for w in weights)
        read = literal_read(committed if post_write else previous, query).detach()
        read = F.layer_norm(read, read.shape, memory.read_norm.weight, memory.read_norm.bias,
                            memory.read_norm.eps)
        outputs.append((memory.output(read) * memory.mix_gate(token).sigmoid()).detach())
    # The production state exposes only complete chunks. Reconstruct the comparison
    # at an exact commit boundary so momentum and weights have the same visibility.
    assert hidden.shape[0] % memory.config.chunk_size == 0
    return torch.stack(outputs), committed, momentum


def audit(adapter: Path) -> dict[str, object]:
    """Compare 32-token, two-commit trajectories in both execution precisions.

    Args:
        adapter: The archived selected checkpoint's memory.safetensors file.

    Returns:
        Maximum absolute errors across reads, final weights and momentum for each policy.
    """
    torch.set_num_threads(2)
    state_dict = {k.removeprefix('memories.0.'): v for k, v in load_file(adapter).items()
                  if k.startswith('memories.0.')}
    generator = torch.Generator().manual_seed(17)
    hidden = torch.randn(32, 1536, generator=generator) * 0.3
    errors = {}
    for dtype in (torch.float64, torch.float32):
        memory = NeuralMemory(1536, TitansConfig(compile_kernels=False)).to(dtype)
        memory.load_state_dict(state_dict)
        x = hidden.to(dtype)
        for write, post_write in ((False, False), (True, False), (True, True)):
            state = memory.initial_state()
            with torch.no_grad():
                parts = [memory._read_and_update(piece[None], state, write=write, post_write=post_write)
                         for piece in x.split((5, 11, 1, 15))]
                outputs = torch.cat(parts, dim=1)[0]
            literal, weights, momentum = reference(memory, x, write=write, post_write=post_write)
            groups = {'reads': [(outputs, literal)],
                      'weights': list(zip((w[0] for w in state.weights), weights, strict=True)),
                      'momentum': list(zip((s[0] for s in state.momentum), momentum, strict=True))}
            error = {}
            for kind, tensors in groups.items():
                error[kind] = max(float((a - b).detach().abs().max()) for a, b in tensors)
                for actual, expected in tensors:
                    tolerance = 2e-5 if dtype == torch.float32 else 1e-10
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            errors[f'{dtype}/write={write}/post={post_write}'] = error
    return {'seed': 17, 'shape': [32, 1536], 'chunk_size': 16, 'split': [5, 11, 1, 15],
            'input': 'synthetic FP32 Gaussian activations scaled by 0.3, identical across conditions',
            'adapter_sha256': hashlib.sha256(adapter.read_bytes()).hexdigest(), 'max_absolute_error': errors}


@torch.no_grad()
def replay_precision(memory: NeuralMemory, activations: Tensor) -> dict[str, float | int | None]:
    """Compare free-running FP32/FP64 trajectories and FP32 restarted at each FP64 chunk.

    Args:
        memory: The fitted CPU memory in FP32, including its input-dependent update rule.
        activations: Fixed real-token layer-zero attention outputs, in original document order.

    Returns:
        Maximum and final chunk-relative read errors, maximum same-state one-chunk error,
        first token exceeding 1%, and the half-life implied by the geometric mean decay.
        The metric conditions on the supplied activations throughout.
    """
    double = copy.deepcopy(memory).double()
    single_state, double_state = memory.initial_state(), double.initial_state()
    peak_error = local_error = last_error = log_retained = 0.0
    crossed = None
    position = 0
    for block in activations.split(memory.config.chunk_size):
        anchor = MemoryState(tuple(w.float() for w in double_state.weights),
                             tuple(v.float() for v in double_state.momentum),
                             double_state.pending.float(), double_state.conv_tail.float())
        single = memory._read_and_update(block[None], single_state, write=True, post_write=True)
        anchored = memory._read_and_update(block[None], anchor, write=True, post_write=True)
        exact = double._read_and_update(block[None].double(), double_state, write=True, post_write=True)
        denominator = exact.norm().clamp_min(1e-30).item()
        last_error = (single - exact).norm().item() / denominator
        local_error = max(local_error, (anchored - exact).norm().item() / denominator)
        peak_error = max(peak_error, last_error)
        position += len(block)
        if crossed is None and last_error > .01:
            crossed = position
        log_retained += F.logsigmoid(-double.gates(block.double())[:, 0]).sum().item()
    return {'tokens': position, 'max_chunk_relative_l2': peak_error, 'final_chunk_relative_l2': last_error,
            'max_same_state_relative_l2': local_error, 'first_above_one_percent': crossed,
            'direct_forget_half_life': math.log(.5) * position / log_retained}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('adapter', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--traces', type=Path, help='Optional fixed FP32 decoder attention traces')
    args = parser.parse_args()
    results = audit(args.adapter)
    if args.traces:
        inputs = torch.load(args.traces, weights_only=True)
        params = {k.removeprefix('memories.0.'): v for k, v in load_file(args.adapter).items()
                  if k.startswith('memories.0.')}
        original = NeuralMemory(1536, TitansConfig())
        original.load_state_dict(params)
        retimed = copy.deepcopy(original)
        updated = replace(original.config, initial_forget_half_life=PRETRAINED_FORGET_HALF_LIFE)
        with torch.no_grad():
            retimed.gates.bias[0].add_(updated.initial_forget_logit - original.config.initial_forget_logit)
        results['traces_sha256'] = hashlib.sha256(args.traces.read_bytes()).hexdigest()
        results['trace_replays'] = {name: {case: replay_precision(model, trace) for case, trace in inputs.items()}
                                    for name, model in [('archived', original), ('retimed', retimed)]}
    args.output.write_text(json.dumps(results, indent=2) + '\n')
