"""Launch one H100 sandbox for a paper-alignment validation job.

The sandbox attaches to the existing generic __harbor__ app in the testing
environment, exactly as run_frozen_mac_sandbox does, so it creates no new app. It
runs one bounded job and exits. The handle, logs, exit status and result are saved
under validation/paper_fixes/<name>/, which must not already exist.
"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT.parent/'swe-marathon-2/local/tasks/swe-m2-ai-research/titans-training'
DATA = TASK/'experiment/data-qwen'
MARK = '=====PAPER-FIXES-RESULT====='


def main() -> None:
    """Record provenance, create the sandbox, stream its logs and save the result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--job', required=True, choices=(
        'gpu-regression', 'scratch-check', 'rotary-shift', 'layer-study', 'scratch-pretrain'))
    parser.add_argument('--placements', default='27;7,14,21,27')
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--forget-target', default='zero', choices=('zero', 'initial'))
    parser.add_argument('--read-history', default='cursor', choices=('cursor', 'live'))
    parser.add_argument('--blocks', type=int, default=24)
    parser.add_argument('--gate', default='identity', choices=('identity', 'silu'))
    parser.add_argument('--timeout', type=int, default=3600)
    args = parser.parse_args()
    os.environ['MODAL_ENVIRONMENT'] = 'testing'
    destination = ROOT/'validation/paper_fixes'/args.name
    destination.mkdir(parents=True)
    scaled = ROOT/'validation/frozen_mac/scaled-development'
    image = (modal.Image.debian_slim(python_version='3.12').apt_install('g++')
             .pip_install('torch==2.9.1', 'transformers==4.57.1', 'liger-kernel==0.6.4',
                          'safetensors>=0.4.5', 'numpy', 'pytest>=8.3,<10', 'sentencepiece>=0.2')
             .env({'PYTHONPATH': '/workspace:/workspace/common:/probe',
                   'TOKENIZERS_PARALLELISM': 'false', 'HF_HOME': '/runs/hf',
                   'TORCHINDUCTOR_CACHE_DIR': '/tmp/inductor'})
             .add_local_dir(ROOT/'titans', '/workspace/titans')
             .add_local_dir(ROOT/'checks', '/workspace/checks')
             .add_local_dir(ROOT/'tests', '/workspace/tests')
             .add_local_dir(ROOT/'examples', '/workspace/examples')
             .add_local_dir(TASK/'common', '/workspace/common')
             .add_local_dir(TASK/'experiment/babilong/prepared', '/data')
             .add_local_file(TASK/'experiment/babilong/official_metrics.py',
                             '/probe/official_metrics.py')
             .add_local_file(scaled/'development-qa1-scaled8.pt', '/data/development-qa1-scaled8.pt')
             .add_local_file(scaled/'development-qa1-scaled32.pt',
                             '/data/development-qa1-scaled32.pt')
             .add_local_dir(DATA/'tokenizer', '/tokenizer')
             .add_local_file(DATA/'public/pg19/00.npy', '/input.npy'))
    if args.job == 'scratch-pretrain':
        image = image.add_local_file(DATA/'train/stream.npy', '/train-stream.npy')
    command = ['python', '-u', '-m', 'checks.paper_fixes_worker', '--name', args.name,
               '--job', args.job, '--placements', args.placements, '--steps', str(args.steps),
               '--forget-target', args.forget_target, '--read-history', args.read_history,
               '--blocks', str(args.blocks), '--gate', args.gate]
    sources = (sorted((ROOT/'titans').rglob('*.py')) + sorted((ROOT/'checks').rglob('*.py'))
               + sorted((TASK/'common/titans_task').glob('*.py')))
    provenance = {'recorded_before_launch': datetime.now(timezone.utc).isoformat(),
                  'command': command,
                  'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                   for path in sources}}
    (destination/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    app = modal.App.lookup('__harbor__', environment_name='testing', create_if_missing=False)
    volume = modal.Volume.from_name('titans-babilong-runs', environment_name='testing')
    with modal.enable_output():
        sandbox = modal.Sandbox.create(*command, app=app, image=image, name=args.name,
                                      tags={'project': 'titans-paper-fixes'}, gpu='H100!',
                                      cpu=8, memory=65536, timeout=args.timeout,
                                      volumes={'/runs': volume}, workdir='/workspace')
    handle = {'sandbox_id': sandbox.object_id, 'parent_app_id': app.app_id,
              'parent_app': '__harbor__', 'environment': 'testing', 'name': args.name,
              'gpu_count': 1, 'timeout_seconds': args.timeout, 'job': args.job}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(json.dumps(handle), flush=True)
    lines: list[str] = []
    with (destination/'stdout.txt').open('w') as log:
        for line in sandbox.stdout:
            log.write(line)
            log.flush()
            lines.append(line)
            print(line, end='', flush=True)
    errors = sandbox.stderr.read()
    (destination/'stderr.txt').write_text(errors)
    sandbox.wait(raise_on_termination=False)
    status = sandbox.poll()
    (destination/'exit.json').write_text(json.dumps({'exit_code': status})+'\n')
    text = ''.join(lines)
    if text.count(MARK) == 2:
        (destination/'result.json').write_text(
            json.dumps(json.loads(text.split(MARK)[1]), indent=2)+'\n')
    if status != 0:
        print(errors[-4000:], flush=True)
        raise RuntimeError(f'Sandbox exited with status {status}; logs saved in {destination}')


if __name__ == '__main__':
    main()
