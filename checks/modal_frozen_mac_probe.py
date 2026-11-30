"""Diagnose completed frozen-MAC placements without training another decoder."""

import json
from pathlib import Path

import modal

from checks.modal_frozen_mac import ROOT, image, volume

app = modal.App('titans-frozen-mac-diagnosis')


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=3600,
              max_containers=1, scaledown_window=2, retries=0, volumes={'/runs': volume})
def diagnose(name: str, source: str) -> dict[str, object]:
    """Measure fresh and trained phi for every completed placement on one H100.

    Source reports determine the exact placements and initialization settings.
    A separate fresh Qwen model is loaded for each variant, and adapters may load
    only non-backbone keys. Features come from twelve development documents;
    gradient measurements use three fixed training records. No optimizer runs.

    Args:
        name: New report directory in the existing experiment volume.
        source: Completed placement study, including its adapter files and reports.

    Returns:
        Full per-layer geometry and source-write gradient norms for both variants,
        with raw feature tensors persisted beside each report.
    """
    import gc

    import torch

    from checks.frozen_mac.diagnosis import representation_trace, write_credit
    from checks.frozen_mac.study import StudyConfig, make_model
    from titans.training.pretraining import fp32_execution

    source_root = Path('/runs')/source
    completed = json.loads((source_root/'result.json').read_text())
    root = Path('/runs')/name
    root.mkdir()
    dev = torch.load('/data/development-qa1-expanded.pt', weights_only=True)[:12]
    train = torch.load('/data/train-qa1-expanded.pt', weights_only=True)
    result = {'source': source, 'conditions': {}}
    conditions = {}
    for key, report in completed['conditions'].items():
        if not report['decoder_unchanged'] or report['decoder_trainable_parameters'] != 0:
            raise ValueError('Source condition failed its frozen-decoder invariant')
        variants = {}
        for variant in ('fresh', 'trained'):
            model = make_model(tuple(report['layers']), StudyConfig(**report['settings']))
            if variant == 'trained':
                adapter = torch.load(source_root/key/'adapter.pt', weights_only=True)
                if any(name.startswith('backbone.') for name in adapter):
                    raise ValueError('Adapter contains decoder weights')
                missing, unexpected = model.load_state_dict(adapter, strict=False)
                if unexpected or any(not name.startswith('backbone.') for name in missing):
                    raise ValueError('Adapter did not restore all phi tensors')
            model.eval()
            out = root/key/variant
            out.mkdir(parents=True)
            with fp32_execution(model.backbone.device):
                trace = representation_trace(model, dev, out)
                gradients = [write_credit(model, train[index]) for index in (0, 101, 203)]
            variants[variant] = {'geometry': trace, 'gradients': gradients}
            (out/'result.json').write_text(json.dumps(variants[variant], indent=2)+'\n')
            print('diagnosed', key, variant, gradients, flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        conditions[key] = variants
        result['conditions'] = conditions
        (root/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        volume.commit()
    return result


@app.local_entrypoint()
def main(name: str, source: str) -> None:
    """Launch the read/write-interface diagnosis after the placement study finishes.

    Args:
        name: Unique new report directory and local filename.
        source: Completed source study; the caller must wait for its GPU to finish.
    """
    destination = ROOT/'validation/frozen_mac'/name
    destination.mkdir(parents=True)
    call = diagnose.spawn(name, source)
    handle = {'app_id': app.app_id, 'call_id': call.object_id, 'source': source, 'name': name}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(handle, flush=True)
    result = call.get()
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
