"""Controlled layer-placement study with an immutable pretrained Qwen decoder."""

import hashlib
import json
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from titans import TitansConfig, TitansModel
from titans.methods.titans import NeuralMemory, PretrainedMACConnection
from titans.training.precision import clip_gradients
from titans.training.pretraining import fp32_execution


@dataclass(frozen=True)
class StudyConfig:
    """Prespecified optimization settings shared by all placement conditions."""

    steps: int = 600
    batch_size: int = 4
    learning_rate: float = 3e-4
    max_inner_rate: float = 0.001
    seed: int = 28112026
    evaluation_interval: int = 200
    forget_target: str = 'zero'
    mac_read_history: str = 'cursor'


def tensor_digest(module: nn.Module) -> str:
    """Hash every named decoder tensor without relying on sampled checksums.

    Args:
        module: Frozen decoder whose parameters and persistent buffers are checked.

    Returns:
        SHA-256 of ordered names, shapes, dtypes and complete tensor bytes. GPU
        tensors are copied one at a time to keep host memory bounded.
    """
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        value = tensor.detach().cpu().contiguous()
        digest.update(f'{name}:{tuple(value.shape)}:{value.dtype}'.encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def make_model(layers: tuple[int, ...], config: StudyConfig) -> TitansModel:
    """Load original Qwen and initialize independent MAC parameters from scratch.

    Every condition loads the original cached Hugging Face model. Common memory
    placements receive identical initialization across conditions. The decoder
    and persistent prefix remain frozen; only neural-memory parameters train.

    Args:
        layers: Zero-based Qwen blocks carrying MAC.
        config: Seed and common inner-update limit for this study.

    Returns:
        FP32 model retaining context retrieval, attention-output writes, and
        multiplicative MAC fusion. The pre-existing identity-centered Qwen MAC
        gate is used explicitly; the additive connection is not used.
    """
    torch.manual_seed(config.seed)
    options = TitansConfig(memory_layers=layers, compile_kernels=False, gate_bias=0.,
                           max_inner_learning_rate=config.max_inner_rate,
                           initial_forget_half_life=65536,
                           forget_target=config.forget_target,
                           mac_read_history=config.mac_read_history)
    model = TitansModel.from_pretrained(config=options, device='cuda', local_files_only=True)
    for layer in layers:
        torch.manual_seed(config.seed + layer)
        model.memories[str(layer)] = NeuralMemory(model.backbone.config.hidden_size,
                                                  options).to('cuda')
        if type(model.connections[str(layer)]) is not PretrainedMACConnection:
            raise TypeError('The frozen study requires the existing Qwen MAC connection')
    model.backbone.requires_grad_(False)
    model.persistent.requires_grad_(False)
    return model


def run_condition(layers: tuple[int, ...], config: StudyConfig, out: Path, *,
                  after: Callable[[TitansModel, Path], dict[str, object]] | None = None,
                  ) -> dict[str, object]:
    """Train one MAC placement, measure memory dependence, and verify Qwen stayed fixed.

    A fresh model ingests independently sampled QA1 training documents. Each
    supervised question receives only committed fast matrices, with source KV,
    retrieval snapshots, convolution history, momentum and partial writes reset.
    Questions never write. Final generation uses the same separation and includes
    empty-memory controls. This function creates no second model or GPU worker.

    Args:
        layers: Placement condition, independent of every other run's optimizer.
        config: Fixed budget and optimizer settings, shared across placements.
        out: New directory receiving raw predictions, adapter weights and report.
        after: Optional read-only measurement on the trained model, stored as "extra".

    Returns:
        Loss history, development generations, complete decoder hashes and timing.
        Development results guide later experiments; reserved cases are not read.
    """
    from titans_task.memory_association_cases import association_cases
    from titans_task.memory_batched_training import prepared_loss
    from titans_task.memory_dependency_training import memory_score

    out.mkdir()
    model = make_model(layers, config)
    model.eval()
    before = tensor_digest(model.backbone)
    parameters = tuple(p for p in model.shared_parameters() if p.requires_grad)
    decoder_ids = {id(p) for p in model.backbone.parameters()}
    if any(id(p) in decoder_ids for p in parameters):
        raise AssertionError('Decoder parameter entered the adapter optimizer')
    rows = torch.load('/data/train-qa1-expanded.pt', weights_only=True)
    dev = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    rng = random.Random(config.seed)
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate)
    started = time.monotonic()
    history: list[dict[str, object]] = []
    recent: list[float] = []
    with fp32_execution(model.backbone.device):
        initial = memory_score(model, dev, out/'initial.jsonl')
        print('initial', layers, initial, flush=True)
        for step in range(config.steps):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            selected = [rows[rng.randrange(len(rows))] for _ in range(config.batch_size)]
            loss = prepared_loss(model, selected)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite frozen-MAC training loss')
            loss.backward()
            if any(p.grad is not None for p in model.backbone.parameters()):
                raise AssertionError('Frozen decoder received gradients')
            norm = clip_gradients(parameters, 1.)
            optimizer.step()
            recent.append(float(loss.detach()))
            if (step+1) % 50 == 0:
                item = {'step': step+1, 'mean_loss': sum(recent)/len(recent),
                        'gradient_norm': norm}
                history.append(item)
                print(layers, item, flush=True)
                recent.clear()
            if (step+1) % config.evaluation_interval == 0:
                model.eval()
                score = memory_score(model, dev, out/f'dev-{step+1}.jsonl')
                history.append({'step': step+1, 'development': score})
                print('development', layers, step+1, score, flush=True)
        model.eval()
        final = memory_score(model, dev, out/'final.jsonl')
        empty = memory_score(model, dev, out/'empty.jsonl', reset_memory=True)
        associations = memory_score(model, association_cases(model), out/'associations.jsonl')
        extra = after(model, out) if after is not None else None
    digest = tensor_digest(model.backbone)
    if before != digest:
        raise AssertionError('Pretrained decoder changed during the frozen study')
    adapter = {name: value.detach().cpu() for name, value in model.state_dict().items()
               if not name.startswith('backbone.')}
    torch.save(adapter, out/'adapter.pt')
    report = {'layers': list(layers), 'settings': asdict(config),
              'titans_config': asdict(model.config), 'initial': initial,
              'development': final, 'empty_memory': empty, 'associations': associations,
              'history': history, 'extra': extra, 'decoder_sha256_before': before,
              'decoder_sha256_after': digest, 'decoder_unchanged': before == digest,
              'decoder_trainable_parameters': 0,
              'phi_trainable_parameters': sum(p.numel() for p in parameters),
              'train_ids': [row['id'] for row in rows],
              'connection': 'PretrainedMACConnection', 'frozen_persistent_prefix': True,
              'seconds': time.monotonic()-started, 'device': torch.cuda.get_device_name()}
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('condition complete', layers, final, empty, flush=True)
    return report
