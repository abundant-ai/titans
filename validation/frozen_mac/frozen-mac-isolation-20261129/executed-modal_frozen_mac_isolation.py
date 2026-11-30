"""Separate layer placement, layer count and the two MAC read paths on one H100."""

import json
from pathlib import Path

import modal

from checks.modal_frozen_mac import ROOT, image, volume

app = modal.App('titans-frozen-mac-isolation')


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=7200,
              max_containers=1, scaledown_window=2, retries=0, volumes={'/runs': volume})
def isolate(name: str, source: str) -> dict[str, object]:
    """Ablate the successful four-layer adapter, then train three fresh placements.

    The source checkpoint is restored into original frozen Qwen. Read-only
    questions first test each layer's stored matrices, each MAC read path, and
    matched-question memory swaps. After releasing that model, single layers 27
    and 7 and the pair (7,27) receive the original 600-step budget and data order.
    Reports are committed after each stage; at most one model occupies the H100.

    Args:
        name: New volume/local report directory; existing runs are not overwritten.
        source: Completed original placement study with its four-layer adapter.

    Returns:
        Controlled-generation results and independent fresh-placement reports.
    """
    import gc

    import torch

    from checks.frozen_mac.controls import ReadControl, evaluate_controls
    from checks.frozen_mac.study import StudyConfig, make_model, run_condition, tensor_digest
    from titans.training.pretraining import fp32_execution
    from titans_task.memory_association_cases import association_cases

    root = Path('/runs')/name
    root.mkdir()
    source_root = Path('/runs')/source
    report = json.loads((source_root/'result.json').read_text())['conditions']['7-14-21-27']
    model = make_model(tuple(report['layers']), StudyConfig(**report['settings']))
    adapter = torch.load(source_root/'7-14-21-27/adapter.pt', weights_only=True)
    if any(key.startswith('backbone.') for key in adapter):
        raise ValueError('Source adapter contains Qwen tensors')
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Source adapter did not restore all phi tensors')
    model.eval()
    before = tensor_digest(model.backbone)
    if before != report['decoder_sha256_before']:
        raise ValueError('Source study used a different Qwen decoder')
    layers = model.config.memory_layers
    controls = [ReadControl('stored'), ReadControl('empty', reset_layers=layers)]
    controls += [ReadControl(f'reset-{layer}', reset_layers=(layer,)) for layer in layers]
    controls += [ReadControl('initial-context', context_initial=True),
                 ReadControl('initial-gate', gate_initial=True),
                 ReadControl('initial-both', context_initial=True, gate_initial=True)]
    result = {'source': source, 'controls': {}, 'conditions': {}, 'concurrent_h100_limit': 1}
    dev = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    datasets = [('development', dev, controls),
                ('associations', association_cases(model), controls+[ReadControl('swapped', swap=True)]),
                ('associations-2048', association_cases(model, length=2048), controls[:2])]
    with fp32_execution(model.backbone.device):
        for label, cases, selected in datasets:
            destination = root/label
            destination.mkdir()
            result['controls'][label] = evaluate_controls(model, cases, selected, destination)
            if label != 'associations-2048':
                empty = [json.loads(line)['generated'] for line in (destination/'empty.jsonl').read_text().splitlines()]
                reset = [json.loads(line)['generated'] for line in (destination/'initial-both.jsonl').read_text().splitlines()]
                if empty != reset:
                    raise AssertionError('Resetting both read paths did not reproduce empty memory')
            (root/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            volume.commit()
    after = tensor_digest(model.backbone)
    if before != after:
        raise AssertionError('Decoder changed during read-only controls')
    result['control_decoder_sha256'] = before
    del model, adapter, datasets
    gc.collect()
    torch.cuda.empty_cache()
    for placement in ((27,), (7,), (7, 27)):
        key = '-'.join(str(layer) for layer in placement)
        result['conditions'][key] = run_condition(placement, StudyConfig(), root/key)
        (root/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        volume.commit()
        gc.collect()
        torch.cuda.empty_cache()
    return result


@app.local_entrypoint()
def main(name: str, source: str) -> None:
    """Launch the sequential causal controls and placement comparisons.

    Args:
        name: Unique new report directory.
        source: Completed source study; its GPU must already be released.
    """
    destination = ROOT/'validation/frozen_mac'/name
    destination.mkdir(parents=True)
    call = isolate.spawn(name, source)
    handle = {'app_id': app.app_id, 'call_id': call.object_id, 'name': name, 'source': source}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(handle, flush=True)
    result = call.get()
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
