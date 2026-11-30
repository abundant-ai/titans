"""Test initialization fixes while preserving single-layer frozen-Qwen MAC."""

import json
from pathlib import Path

import modal

from checks.modal_frozen_mac import ROOT, image, volume

app = modal.App('titans-frozen-mac-initialization')


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=7200,
              max_containers=1, scaledown_window=2, retries=0, volumes={'/runs': volume})
def compare_initializations(name: str) -> dict[str, object]:
    """Run the two fixed initialization conditions with explicit volume commits.

    Both conditions use the same shared implementation as the isolated sandbox
    runner. Fresh phi, original frozen Qwen, data order and optimizer settings
    match the original layer-21 baseline. Models run sequentially on one H100.

    Args:
        name: New volume directory for reports, predictions and phi-only adapters.

    Returns:
        Full 600-step reports for zero-bias and identity-filter initialization.
    """
    from checks.frozen_mac.initialization import run_initializations
    from checks.frozen_mac.study import StudyConfig

    return run_initializations(Path('/runs')/name, StudyConfig(), checkpoint_callback=volume.commit)


@app.local_entrypoint()
def main(name: str) -> None:
    """Launch the initialization comparison once the previous H100 job has ended.

    Args:
        name: Unique new report directory in the experiment volume and workspace.
    """
    destination = ROOT/'validation/frozen_mac'/name
    destination.mkdir(parents=True)
    call = compare_initializations.spawn(name)
    handle = {'app_id': app.app_id, 'call_id': call.object_id, 'name': name}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(handle, flush=True)
    result = call.get()
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
