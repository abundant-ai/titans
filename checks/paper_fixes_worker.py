"""GPU validation jobs for the paper-alignment fixes, run inside one H100 sandbox.

Each job prints its JSON result between RESULT markers and writes it to the run
directory on the mounted volume. No job reads a reserved evaluation set.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

MARK = '=====PAPER-FIXES-RESULT====='


def gpu_regression() -> dict[str, object]:
    """Run the manual CUDA inference checks, including the three added for these fixes.

    Returns:
        Pytest return code, counted outcomes and the tail of its output.
    """
    command = [sys.executable, '-m', 'pytest', '/workspace/checks/gpu_inference.py', '-vv',
               '--tb=short', '-p', 'no:cacheprovider', '-s']
    done = subprocess.run(command, cwd='/workspace', capture_output=True, text=True)
    print(done.stdout[-12000:], flush=True)
    summary = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else ''
    lines = [line for line in done.stdout.splitlines() if 'rotary table error' in line]
    return {'returncode': done.returncode, 'summary': summary, 'rotary': lines,
            'passed': done.returncode == 0 and 'skipped' not in summary,
            'stderr_tail': done.stderr[-2000:]}


def scratch_check() -> dict[str, object]:
    """Forward and backward 4,096 tokens through the default scratch model.

    Returns:
        The post-training check report without per-file hashes, plus the placement.
    """
    from checks.posttraining_check import verify_posttraining

    report = verify_posttraining(False)
    report.pop('source_sha256', None)
    return report


@torch.no_grad()
def rotary_shift() -> dict[str, object]:
    """Measure how a constant position shift changes a trained Qwen's predictions.

    A rotary model depends only on relative positions, so a shift should be invisible.
    The host module's float32 phases break that at large positions; the library's
    helper must not.

    Returns:
        Per-offset KL divergence and top-1 agreement for stock Qwen with shifted
        position_ids, and for the library runtime with a shifted stream position.
    """
    from transformers import AutoModelForCausalLM

    from titans import TitansConfig, TitansModel
    from titans.runtime.backbones import PRETRAINED_BACKBONE, TOKENIZER_REVISION

    stock = AutoModelForCausalLM.from_pretrained(
        PRETRAINED_BACKBONE, dtype=torch.float32, local_files_only=True,
        attn_implementation='sdpa', revision=TOKENIZER_REVISION).cuda().eval()
    rows = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    batches = [row['document_ids'][:, :384].cuda() for row in rows[:8]]
    offsets = [4096, 65536, 2**18, 2**20, 2**22, 10_000_000 - 10_000_000 % 512, 2**24, 2**26, 2**30]

    def compare(reference: list[torch.Tensor], other: list[torch.Tensor]) -> dict[str, float]:
        kl, agree, tokens = 0., 0, 0
        worst = 0.
        for a, b in zip(reference, other, strict=True):
            item = (a.exp() * (a - b)).sum(-1)
            kl += item.sum().item()
            worst = max(worst, item.max().item())
            agree += int((a.argmax(-1) == b.argmax(-1)).sum())
            tokens += a.shape[0]
        return {'mean_kl': kl / tokens, 'max_kl': worst, 'top1_agreement': agree / tokens}

    def stock_run(offset: int) -> list[torch.Tensor]:
        return [stock(input_ids=ids, position_ids=torch.arange(
            offset, offset + ids.shape[1], device='cuda')[None]).logits[0].double().log_softmax(-1)
            for ids in batches]

    report: dict[str, object] = {'documents': len(batches),
                                 'tokens': [int(ids.shape[1]) for ids in batches],
                                 'stock': {}, 'library': {}}
    base = stock_run(0)
    for offset in offsets:
        report['stock'][str(offset)] = compare(base, stock_run(offset))
        print('stock', offset, report['stock'][str(offset)], flush=True)
    stock.cpu()
    torch.cuda.empty_cache()

    model = TitansModel.from_pretrained(
        config=TitansConfig(memory_layers=(0,), persistent_tokens=0, compile_kernels=False),
        device='cuda', local_files_only=True)

    def library_run(offset: int) -> list[torch.Tensor]:
        outputs = []
        for ids in batches:
            state = model._new_state()
            state._position = offset
            logits = model._forward_embeddings(model.backbone.model.embed_tokens(ids), state,
                                               write=False)
            outputs.append(logits[0].double().log_softmax(-1))
        return outputs

    base = library_run(0)
    for offset in offsets:
        report['library'][str(offset)] = compare(base, library_run(offset))
        print('library', offset, report['library'][str(offset)], flush=True)
    from titans.runtime.model import ROTARY_FLOAT32_LIMIT

    # Below the limit the library keeps the host's float32 tables on purpose (checked bit
    # for bit by gpu_inference.py), so it inherits stock Qwen's small float32 error there.
    # Its own attention path adds run-to-run GPU noise of order 1e-5 in KL, so the check
    # below the limit is a sanity bound. The float64 path is judged where it applies.
    exact = [key for key in report['library'] if int(key) >= ROTARY_FLOAT32_LIMIT]
    worst = max(report['library'][key]['max_kl'] for key in exact)
    below = all(report['library'][key]['max_kl'] < 1e-4
                and report['library'][key]['top1_agreement'] == 1.0
                for key in report['library'] if int(key) < ROTARY_FLOAT32_LIMIT)
    report['passed'] = worst < 1e-6 and below
    report['library_worst_max_kl_at_or_above_limit'] = worst
    report['library_matches_stock_below_limit'] = below
    return report


def long_streams(model: object, out: Path) -> dict[str, object]:
    """Score recall and record matrix sizes after long distractor streams.

    Args:
        model: Trained frozen-Qwen MAC model from the study condition.
        out: Condition directory for decoded answers.

    Returns:
        Stored-memory and empty-memory accuracy on the 8x and 32x development sets,
        and each memory layer's matrix norms before and after ingestion.
    """
    from titans_task.memory_dependency_training import committed_document, memory_score

    from titans.training.posttraining import forward_tokens
    from titans.training.pretraining import fp32_execution

    report: dict[str, object] = {}
    for factor, limit in ((8, 20), (32, 5)):
        rows = torch.load(f'/data/development-qa1-scaled{factor}.pt', weights_only=True)[:limit]
        stored = memory_score(model, rows, out/f'scaled{factor}.jsonl')
        empty = memory_score(model, rows, out/f'scaled{factor}-empty.jsonl', reset_memory=True)
        norms = []
        with torch.no_grad(), fp32_execution(model.backbone.device):
            for row in rows[:3]:
                state = model._new_state(prefix_hidden_only=True)
                start = {layer: [w.norm().item() for w in memory.weights]
                         for layer, memory in state.memory.items()}
                for block in committed_document(model, row['document_ids']).split(4096, dim=1):
                    forward_tokens(model, block, state, last_only=True)
                norms.append({'tokens': int(row['document_ids'].shape[1]), 'start': start,
                              'end': {layer: [w.norm().item() for w in memory.weights]
                                      for layer, memory in state.memory.items()}})
        report[f'scaled{factor}'] = {'stored': stored, 'empty': empty, 'matrix_norms': norms}
        print('long streams', factor, stored, empty, norms[0], flush=True)
    return report


def layer_study(root: Path, placements: str, steps: int, forget_target: str,
                read_history: str) -> dict[str, object]:
    """Train fresh frozen-Qwen MAC placements and measure short and long recall.

    Args:
        root: New run directory on the volume.
        placements: Semicolon-separated lists of comma-separated layer indices.
        steps: Optimizer budget for each placement.
        forget_target: "zero" for the paper's rule or "initial" for the anchored rule.
        read_history: MAC retrieval read-history mode.

    Returns:
        One study report per placement, including the long-stream measurement.
    """
    import gc

    from checks.frozen_mac.study import StudyConfig, run_condition

    config = StudyConfig(steps=steps, forget_target=forget_target, mac_read_history=read_history)
    results: dict[str, object] = {}
    for item in placements.split(';'):
        layers = tuple(int(value) for value in item.split(','))
        key = '-'.join(str(layer) for layer in layers)
        report = run_condition(layers, config, root/key, after=long_streams)
        results[key] = {name: report[name] for name in (
            'layers', 'settings', 'initial', 'development', 'empty_memory', 'associations',
            'extra', 'decoder_unchanged', 'phi_trainable_parameters', 'seconds')}
        results[key]['final_loss'] = [h for h in report['history'] if 'mean_loss' in h][-1]
        (root/'summary.json').write_text(json.dumps(results, indent=2)+'\n')
        gc.collect()
        torch.cuda.empty_cache()
    return {'conditions': results, 'passed': all(v['decoder_unchanged'] for v in results.values())}


def scratch_pretrain(root: Path, blocks: int, gate: str) -> dict[str, object]:
    """Pretrain the default every-block scratch model for a few blocks.

    Args:
        root: New run directory on the volume; the checkpoint is not kept.
        blocks: Number of consecutive 4,096-token blocks from the training stream.
        gate: "identity" for the new default gate or "silu" for the earlier one.

    Returns:
        Per-block loss, the mean gate multiplier per memory block before and after,
        timing, peak memory and whether the starting weights stayed fixed.
    """
    import shutil

    import numpy as np
    from torch.nn import functional as F

    import titans.training.pretraining as pretraining
    from titans import TitansConfig, TitansModel
    from titans.methods.titans import titans_mac_connection

    model = TitansModel.from_scratch(
        TitansConfig(compile_kernels=False, use_liger=True), device='cuda', seed=17,
        local_files_only=True, connection_factory=titans_mac_connection if gate == 'silu' else None)
    stream = np.load('/train-stream.npy', mmap_mode='r')
    tokens = torch.from_numpy(np.asarray(stream[:blocks * 4096 + 1]).astype(np.int64))[None]
    batches = [(tokens[:, i * 4096:(i + 1) * 4096], tokens[:, i * 4096 + 1:(i + 1) * 4096 + 1])
               for i in range(blocks)]
    start = [p.detach().clone() for memory in model.memories.values()
             for p in memory.initial_weights]
    losses: list[float] = []
    original = pretraining._block_loss

    def recorded(*args: object, **kwargs: object) -> torch.Tensor:
        value = original(*args, **kwargs)
        losses.append(value.item() / 4096)
        print('block', len(losses), losses[-1], flush=True)
        return value

    def multipliers() -> list[float]:
        """Mean absolute gate multiplier per memory block on the first 512 tokens."""
        seen: list[float] = []
        hooks = []
        for connection in model.connections.values():
            kind = type(connection)

            def combine(context, attention, plan, *, _kind=kind, _self=connection):
                read = plan.memory_output
                factor = F.silu(read) if _kind.__name__ == 'TitansMACConnection' else 1 + read.tanh()
                seen.append(factor.abs().mean().item())
                return _kind.combine(_self, context, attention, plan)

            connection.combine = combine
            hooks.append(connection)
        with torch.no_grad():
            state = model._new_state(prefix_hidden_only=True)
            model._forward_embeddings(model.backbone.model.embed_tokens(tokens[:, :512].cuda()),
                                      state, last_only=True)
        for connection in hooks:
            del connection.combine
        return seen

    report: dict[str, object] = {'gate': gate, 'blocks': blocks,
                                 'memory_layers': list(model.config.memory_layers),
                                 'parameters': model.parameter_counts()['total'],
                                 'multiplier_before': multipliers()}
    pretraining._block_loss = recorded
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    try:
        result = model.pretrain(batches, output_dir=Path('/tmp')/root.name/'checkpoint')
    finally:
        pretraining._block_loss = original
    report.update(seconds=time.monotonic()-started, losses=losses,
                  mean_loss=result.mean_loss, optimizer_steps=result.optimizer_steps,
                  peak_vram_bytes=torch.cuda.max_memory_allocated(),
                  multiplier_after=multipliers())
    shutil.rmtree(Path('/tmp')/root.name, ignore_errors=True)
    report['starting_weights_unchanged'] = all(
        torch.equal(a, b) for a, b in zip(
            start, [p for memory in model.memories.values() for p in memory.initial_weights],
            strict=True))
    report['passed'] = (report['starting_weights_unchanged']
                        and all(torch.isfinite(torch.tensor(losses)).tolist()))
    return report


def main() -> None:
    """Check the one-H100 invariant, run the selected job and publish its result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--job', required=True, choices=(
        'gpu-regression', 'scratch-check', 'rotary-shift', 'layer-study', 'scratch-pretrain'))
    parser.add_argument('--placements', default='27;7,14,21,27')
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--forget-target', default='zero')
    parser.add_argument('--read-history', default='cursor')
    parser.add_argument('--blocks', type=int, default=24)
    parser.add_argument('--gate', default='identity')
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name():
        raise RuntimeError('This validation requires exactly one visible H100')
    print('device', torch.cuda.get_device_name(), flush=True)
    root = Path('/runs')/args.name
    root.mkdir()
    started = time.monotonic()
    if args.job == 'gpu-regression':
        result = gpu_regression()
    elif args.job == 'scratch-check':
        result = scratch_check()
    elif args.job == 'rotary-shift':
        result = rotary_shift()
    elif args.job == 'layer-study':
        result = layer_study(root, args.placements, args.steps, args.forget_target,
                             args.read_history)
    else:
        result = scratch_pretrain(root, args.blocks, args.gate)
    result.update(job=args.job, name=args.name, device=torch.cuda.get_device_name(),
                  job_seconds=time.monotonic()-started)
    (root/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(MARK, flush=True)
    print(json.dumps(result), flush=True)
    print(MARK, flush=True)
    if not result.get('passed', False):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
