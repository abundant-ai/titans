"""Replay a failed full-horizon training interval and passively trace its backward pass."""

import gc
import json
import random
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from checks.frozen_mac.alignment import FactAddress, aligned_loss
from checks.frozen_mac.checkpoint import load_adapter
from checks.frozen_mac.curriculum import sample_expanded_rows
from checks.frozen_mac.query_variants import VARIANTS, augment_query
from checks.frozen_mac.study import tensor_digest
from titans.methods import titans as memory_method
from titans.training.precision import clip_gradients
from titans.training.pretraining import fp32_execution


def gradient_summary(gradient: Tensor) -> dict[str, object]:
    """Describe a gradient without overflowing the norm or serializing NaN numbers.

    Args:
        gradient: An observed backward tensor, never modified by this diagnostic.

    Returns:
        Shape, nonfinite count, largest finite magnitude and an FP64 norm when all
        elements are finite. Null norm explicitly marks a nonfinite gradient.
    """
    value = gradient.detach()
    finite = torch.isfinite(value)
    bad = int((~finite).sum())
    return {'shape': list(value.shape), 'nonfinite': bad,
            'maximum_finite_absolute': float(torch.where(finite, value.abs(), 0.).max()),
            'norm': float(value.double().norm()) if bad == 0 else None}


@contextmanager
def observe_backward(records: list[dict[str, object]]) -> Iterator[None]:
    """Observe incoming adjoints of actual write results, returning every gradient unchanged.

    Args:
        records: Destination for every fast-weight and momentum adjoint, in backward
            execution order. Chunk indices count actual writes across source batches.

    Yields:
        A passive eager-kernel scope. The caller must run backward before exiting;
        neither the update results nor any registered gradient are replaced.
    """
    original = memory_method.chunk_update
    count = 0

    def hook(chunk: int, kind: str, index: int) -> Callable[[Tensor], None]:
        """Build a passive adjoint observer for one actual write-result tensor.

        Args:
            chunk: One-based forward write index across this loss calculation.
            kind: Weight or momentum result.
            index: Matrix index within the memory network.

        Returns:
            A hook returning None so PyTorch retains the exact incoming gradient.
        """
        def record(gradient: Tensor) -> None:
            """Append scalar diagnostics without modifying the backward tensor.

            Args:
                gradient: Original incoming adjoint of the observed result.
            """
            records.append({'chunk': chunk, 'kind': kind, 'matrix': index,
                            **gradient_summary(gradient)})
        return record

    def update(weights: tuple[Tensor, ...], momentum: tuple[Tensor, ...],
               keys: Tensor, values: Tensor, alpha: Tensor, eta: Tensor,
               theta: Tensor, *, paper: bool = False,
               anchor: tuple[Tensor, ...] | None = None,
               ) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Run the original kernel and attach passive backward observers to its outputs.

        Args:
            weights: Unchanged chunk-start weights.
            momentum: Unchanged chunk-start momentum.
            keys: Actual source keys.
            values: Actual source targets.
            alpha: Actual forget gates.
            eta: Actual momentum gates.
            theta: Actual inner learning rates.
            paper: Original memory-network variant.
            anchor: Optional matrices that forgetting decays toward, passed through unchanged.

        Returns:
            The exact original result, with hooks that never replace its gradients.
        """
        nonlocal count
        result = original(weights, momentum, keys, values, alpha, eta, theta, paper=paper,
                          anchor=anchor)
        count += 1
        for kind, matrices in zip(('weight', 'momentum'), result, strict=True):
            for index, value in enumerate(matrices):
                if value.requires_grad:
                    value.register_hook(hook(count, kind, index))
        return result

    with patch.object(memory_method, 'chunk_update', update):
        yield


def run_gradient_replay(name: str, source: str, reference: str) -> dict[str, object]:
    """Restore optimizer and sampler state, reproduce the failure, then trace it safely.

    Args:
        name: New /runs directory for per-update logs, failure state and traces.
        source: Failed run identifier, recorded for provenance; its preserved input
            checkpoint and protocol are mounted as immutable replay data.
        reference: Completed predecessor adapter supplying original model metadata.

    Returns:
        The failed update and offending gradient tensors, passive backward trace
        and anomaly report. Finite updates are replayed with the original optimizer;
        the failed update is never applied. The failing state and exact prepared
        examples are saved for subsequent mathematical and implementation checks.
    """
    root = Path('/runs')/name
    root.mkdir()
    protocol = json.loads(Path('/data/replay-protocol.json').read_text())
    checkpoint = torch.load('/data/replay-checkpoint.pt', map_location='cpu', weights_only=True)
    model, previous = load_adapter(Path('/runs')/reference)
    if float(model.backbone.config.attention_dropout) != 0:
        raise ValueError('Exact data/optimizer replay requires the original zero-dropout decoder')
    missing, unexpected = model.load_state_dict(checkpoint['adapter'], strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Replay failed to restore every phi tensor')
    parameters = tuple(parameter for parameter in model.shared_parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=protocol['learning_rate'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    rng = random.Random()
    rng.setstate(checkpoint['rng_state'])
    start = int(checkpoint['step'])
    del checkpoint
    groups = torch.load('/data/train-qa1-person-groups.pt', weights_only=True)
    pools = [torch.load('/data/'+filename, weights_only=True) for filename in (
        'train-qa1-interleaved-person-groups.pt', 'train-qa1-interleaved-expanded4-person-groups.pt',
        'train-qa1-interleaved-expanded16-person-groups.pt')]
    cache: dict[str, FactAddress] = {}
    history = []
    failure = None
    model.train()
    with fp32_execution(model.backbone.device):
        for step in range(start+1, min(protocol['steps'], start+50)+1):
            optimizer.zero_grad(set_to_none=True)
            rng_before = rng.getstate()
            rows, _ = sample_expanded_rows(groups, pools, rng, cache,
                                           step=step, steps=protocol['steps'])
            rows = [augment_query(row, VARIANTS[rng.randrange(len(VARIANTS))],
                                  model.tokenizer, cache, model.prompt_format) for row in rows]
            preserve = bool(protocol['ordinary_every'] and step % protocol['ordinary_every'] == 0)
            loss, metrics = aligned_loss(model, rows, cache, protocol['alignment_weight'],
                                         protocol['positive_alignment_weight'], preserve_context=preserve)
            if not torch.isfinite(loss):
                raise FloatingPointError('Replay encountered a nonfinite forward loss')
            loss.backward()
            if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                raise AssertionError('Replay gave gradients to frozen Qwen')
            bad = {key: gradient_summary(parameter.grad) for key, parameter in model.named_parameters()
                   if parameter.grad is not None and not torch.isfinite(parameter.grad).all()}
            row = {'step': step, 'loss': float(loss.detach()), 'metrics': metrics,
                   'ids': [item['id'] for item in rows],
                   'source_tokens': [int(item['document_ids'].shape[1]) for item in rows],
                   'ordinary': preserve, 'nonfinite_parameters': bad}
            if bad:
                failure = row
                adapter = {key: value.detach().cpu() for key, value in model.state_dict().items()
                           if not key.startswith('backbone.')}
                torch.save({'adapter': adapter, 'optimizer': optimizer.state_dict(),
                            'step_before_failed_update': step-1, 'failed_step': step,
                            'rng_before': rng_before, 'rng_after': rng.getstate()}, root/'failure-state.pt')
                torch.save({'rows': rows, 'addresses': {item['id']: asdict(cache[item['id']]) for item in rows},
                            'ordinary': preserve}, root/'failure-examples.pt')
                print('reproduced failure', json.dumps(row), flush=True)
                break
            row['gradient_norm'] = clip_gradients(parameters, 1.)
            optimizer.step()
            history.append(row)
            print('replay', step, row['loss'], row['gradient_norm'], flush=True)
            (root/'progress.json').write_text(json.dumps(history, indent=2)+'\n')
        if failure is None:
            raise AssertionError('The original failure did not recur in the predeclared replay interval')
        del loss
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        before_trace = tensor_digest(model.memories)
        traces = []
        with observe_backward(traces):
            observed_loss, _ = aligned_loss(model, rows, cache, protocol['alignment_weight'],
                                            protocol['positive_alignment_weight'], preserve_context=preserve)
            observed_loss.backward()
        if float(observed_loss.detach()) != failure['loss']:
            raise AssertionError('Passive tracing changed the failing forward loss')
        (root/'backward-trace.json').write_text(json.dumps(traces, indent=2)+'\n')
        del observed_loss
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        anomaly = None
        anomaly_loss = None
        try:
            with torch.autograd.detect_anomaly(check_nan=True):
                anomaly_loss, _ = aligned_loss(model, rows, cache, protocol['alignment_weight'],
                                               protocol['positive_alignment_weight'], preserve_context=preserve)
                anomaly_loss.backward()
        except RuntimeError:
            anomaly = traceback.format_exc()
            (root/'anomaly.txt').write_text(anomaly)
        del anomaly_loss
        optimizer.zero_grad(set_to_none=True)
        gc.collect()
        scaled_attempts = []
        reference_direction = None
        first_finite_exponent = None
        for exponent in (16, 32, 64):
            optimizer.zero_grad(set_to_none=True)
            scaled_loss, _ = aligned_loss(model, rows, cache, protocol['alignment_weight'],
                                          protocol['positive_alignment_weight'], preserve_context=preserve)
            if float(scaled_loss.detach()) != failure['loss']:
                raise AssertionError('Loss downscaling changed the unscaled forward calculation')
            scale = 2.**(-exponent)
            (scaled_loss*scale).backward()
            finite = all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                         for parameter in parameters)
            attempt = {'loss_scale': scale, 'finite': finite}
            if finite:
                flat = torch.cat([parameter.grad.detach().cpu().double().flatten()
                                  for parameter in parameters if parameter.grad is not None])
                norm = float(flat.norm())
                if norm == 0:
                    raise AssertionError('Downscaling erased every gradient after a nonfinite original pass')
                reference_direction = flat/norm
                first_finite_exponent = exponent
                attempt['unscaled_global_norm'] = norm/scale
                torch.save(reference_direction, root/'scaled-gradient-direction.pt')
                del flat
            scaled_attempts.append(attempt)
            print('loss downscaling', attempt, flush=True)
            del scaled_loss
            gc.collect()
            if finite:
                break
        scale_parity = None
        if first_finite_exponent is not None:
            optimizer.zero_grad(set_to_none=True)
            check_loss, _ = aligned_loss(model, rows, cache, protocol['alignment_weight'],
                                         protocol['positive_alignment_weight'], preserve_context=preserve)
            if float(check_loss.detach()) != failure['loss']:
                raise AssertionError('Scale-parity forward differs from the failing calculation')
            scale = 2.**(-first_finite_exponent-1)
            (check_loss*scale).backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in parameters):
                raise AssertionError('The smaller gradient scale failed after a larger one passed')
            flat = torch.cat([parameter.grad.detach().cpu().double().flatten()
                              for parameter in parameters if parameter.grad is not None])
            direction = flat/flat.norm()
            scale_parity = {'second_loss_scale': scale,
                            'direction_cosine': float(reference_direction@direction),
                            'direction_relative_l2': float((reference_direction-direction).norm()),
                            'unscaled_global_norm': float(flat.norm())/scale}
            del flat, direction, check_loss
        if tensor_digest(model.memories) != before_trace:
            raise AssertionError('Backward diagnostics changed phi')
    decoder_after = tensor_digest(model.backbone)
    if decoder_after != previous['decoder_sha256_before']:
        raise AssertionError('Replay changed frozen Qwen')
    report = {'source': source, 'reference': reference, 'restored_step': start,
              'finite_replayed_updates': len(history), 'failure': failure,
              'backward_records': len(traces),
              'first_nonfinite_backward_records': [item for item in traces if item['nonfinite']][:12],
              'anomaly': anomaly, 'failed_update_applied': False,
              'scaled_backward_attempts': scaled_attempts, 'scaled_direction_parity': scale_parity,
              'trace_phi_unchanged': True, 'decoder_sha256': decoder_after,
              'decoder_unchanged': True, 'decoder_trainable_parameters': 0}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
