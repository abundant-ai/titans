"""Save and measure an explicit phi-only forgetting-bias calibration."""

import json
import math
import time
from pathlib import Path

import torch

from checks.frozen_mac.checkpoint import load_adapter
from checks.frozen_mac.retention import evaluate_retention
from checks.frozen_mac.study import tensor_digest
from titans.training.pretraining import fp32_execution


def run_calibration(name: str, source: str, forget_logit_offset: float) -> dict[str, object]:
    """Apply a declared bias offset, preserving all other parameters, then measure recall.

    Args:
        name: New /runs-relative candidate directory; existing data are not replaced.
        source: Verified frozen-Qwen MAC adapter whose learned phi is being calibrated.
        forget_logit_offset: Finite negative offset added to each memory's forgetting
            bias. The sigmoid and input-dependent gate projection remain unchanged.

    Returns:
        A loadable candidate report with explicit zero-gradient calibration metadata,
        short/association/retention measurements, exact changed tensor names and
        complete before/after decoder hashes. No reserved examples are evaluated.
        Longer development and native serving validation are separate requirements.
    """
    from titans_task.babilong_transfer import FILLER
    from titans_task.memory_association_cases import association_cases
    from titans_task.memory_dependency_training import memory_score

    if not math.isfinite(forget_logit_offset) or forget_logit_offset >= 0:
        raise ValueError('Calibration requires a finite negative forgetting-logit offset')
    root = Path('/runs')/name
    root.mkdir()
    started = time.monotonic()
    model, previous = load_adapter(Path('/runs')/source)
    original = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                if not key.startswith('backbone.')}
    before = tensor_digest(model.backbone)
    changed = []
    with torch.no_grad():
        for layer, memory in model.memories.items():
            memory.gates.bias[0].add_(forget_logit_offset)
            changed.append(f'memories.{layer}.gates.bias')
    calibrated = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                  if not key.startswith('backbone.')}
    for key, value in calibrated.items():
        expected = original[key].clone()
        if key in changed:
            expected[0].add_(forget_logit_offset)
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    torch.save(calibrated, root/'adapter.pt')
    dev = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    with torch.no_grad(), fp32_execution(model.backbone.device):
        final = memory_score(model, dev, root/'final.jsonl')
        empty = memory_score(model, dev, root/'empty.jsonl', reset_memory=True)
        cases = association_cases(model)
        associations = memory_score(model, cases, root/'associations.jsonl')
        distant = memory_score(model, association_cases(model, length=2048), root/'associations-2048.jsonl')
        filler = model.tokenizer.encode(FILLER, add_special_tokens=False)
        filler_ids = torch.tensor([(filler*(1+2048//len(filler)))[:2048]])
        retention_out = root/'staged-retention'
        retention_out.mkdir()
        retention = evaluate_retention(model, cases, filler_ids, retention_out)
    after = tensor_digest(model.backbone)
    if before != after or before != previous['decoder_sha256_before']:
        raise AssertionError('Calibration changed the frozen Qwen decoder')
    for key, value in model.state_dict().items():
        if not key.startswith('backbone.'):
            torch.testing.assert_close(value.detach().cpu(), calibrated[key], rtol=0, atol=0)
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise AssertionError('Calibration left trainable decoder parameters')
    report = {'source': source, 'layers': previous['layers'], 'settings': previous['settings'],
              'titans_config': previous['titans_config'], 'connection': previous['connection'],
              'calibration': {'forget_logit_offset': forget_logit_offset, 'gradient_steps': 0,
                              'changed_tensors': changed, 'changed_elements_per_tensor': [0],
                              'all_other_phi_elements_unchanged': True},
              'development': final, 'empty_memory': empty, 'associations': associations,
              'associations_2048': distant, 'staged_retention': retention,
              'decoder_sha256_before': before, 'decoder_sha256_after': after,
              'decoder_unchanged': True, 'decoder_trainable_parameters': 0,
              'phi_trainable_parameters': previous['phi_trainable_parameters'],
              'frozen_persistent_prefix': True, 'train_ids': previous['train_ids'],
              'seconds': time.monotonic()-started, 'device': torch.cuda.get_device_name()}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('calibrated', {'development': final, 'associations': associations,
                          'associations_2048': distant, 'staged_retention': retention}, flush=True)
    return report
