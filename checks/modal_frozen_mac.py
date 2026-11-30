"""Run frozen-Qwen MAC layer studies sequentially on one H100."""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT.parent/'swe-marathon-2/local/tasks/swe-m2-ai-research/titans-training'
volume = modal.Volume.from_name('titans-babilong-runs')
image = (modal.Image.debian_slim(python_version='3.12').apt_install('g++')
         .pip_install('torch==2.9.1', 'transformers==4.57.1', 'liger-kernel==0.6.4', 'numpy')
         .env({'PYTHONPATH': '/workspace:/workspace/common:/probe',
               'TOKENIZERS_PARALLELISM': 'false', 'HF_HOME': '/runs/hf'})
         .add_local_dir(ROOT/'titans', '/workspace/titans')
         .add_local_dir(ROOT/'checks', '/workspace/checks')
         .add_local_dir(TASK/'common', '/workspace/common')
         .add_local_dir(TASK/'experiment/babilong/prepared', '/data')
         .add_local_file(TASK/'experiment/babilong/official_metrics.py', '/probe/official_metrics.py'))
app = modal.App('titans-frozen-qwen-mac')


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=14400,
              max_containers=1, scaledown_window=2, retries=0, volumes={'/runs': volume})
def layer_study(name: str, steps: int, placements: str) -> dict[str, object]:
    """Execute a fixed list of independent placement conditions on one allocated GPU.

    Each condition loads original Qwen, trains only fresh memory phi, verifies all
    decoder tensors, then releases its model before the next condition starts.
    Every completed condition is committed to the volume before continuing.

    Args:
        name: New volume directory; existing experiments are never overwritten.
        steps: Equal optimizer budget per condition.
        placements: Semicolon-separated lists of zero-based comma-separated layers.

    Returns:
        Reports for all completed conditions, plus the immutable experiment order.
    """
    import gc

    import torch

    from checks.frozen_mac.study import StudyConfig, run_condition

    root = Path('/runs')/name
    root.mkdir()
    configurations = [tuple(int(value) for value in item.split(','))
                      for item in placements.split(';')]
    report: dict[str, object] = {'placements': [list(x) for x in configurations],
                               'conditions': {}, 'concurrent_h100_limit': 1}
    results = {}
    for layers in configurations:
        key = '-'.join(str(layer) for layer in layers)
        results[key] = run_condition(layers, StudyConfig(steps=steps), root/key)
        report['conditions'] = results
        (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
        volume.commit()
        gc.collect()
        torch.cuda.empty_cache()
    return report


@app.local_entrypoint()
def main(name: str, steps: int = 600, placements: str = '0;14;21;14,21;7,14,21,27') -> None:
    """Submit one sequential H100 study and save its final report locally.

    Args:
        name: Unique experiment directory and local report filename.
        steps: Prespecified number of optimizer updates for each placement.
        placements: Ordered conditions, interpreted only as integer layer lists.
    """
    destination = ROOT/'validation/frozen_mac'/name
    destination.mkdir(parents=True)
    call = layer_study.spawn(name, steps, placements)
    handle = {'app_id': app.app_id, 'call_id': call.object_id, 'name': name,
              'steps': steps, 'placements': placements}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(handle, flush=True)
    result = call.get()
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
