"""Launch one isolated H100 under the existing generic sandbox host."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import modal

from checks.modal_frozen_mac import ROOT, TASK, image


def main() -> None:
    """Create one bounded sandbox, record its handle, stream logs and retrieve results.

    The existing testing environment's generic __harbor__ app is used only as a
    sandbox parent; no functions or deployment settings are changed. The sandbox
    executes the selected initialization or continuation experiment and exits
    when that fixed workload finishes. Continuation adds the verified paired
    training data to the image; initialization retains the original data mount.
    Before launch, hashes record source/data files and any predeclared protocol.
    A saved sandbox ID allows observation after a local-client interruption.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--job', choices=('initialization', 'continuation', 'features', 'verification', 'balanced-ordinary', 'robustness', 'feedback', 'forgetting', 'calibration', 'gradient-replay'),
                        default='initialization')
    parser.add_argument('--source')
    parser.add_argument('--steps', type=int, default=1400)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=29112026)
    parser.add_argument('--paired-questions', action='store_true')
    parser.add_argument('--alignment-weight', type=float, default=0.)
    parser.add_argument('--positive-alignment-weight', type=float, default=0.)
    parser.add_argument('--augment-questions', action='store_true')
    parser.add_argument('--ordinary-every', type=int, default=0)
    parser.add_argument('--include-interleaved', action='store_true')
    parser.add_argument('--book-curriculum', action='store_true')
    parser.add_argument('--expanded-curriculum', action='store_true')
    parser.add_argument('--include-scaled', action='store_true')
    parser.add_argument('--reservation', default='reserved-60-79')
    parser.add_argument('--trace-writes', action='store_true')
    parser.add_argument('--reference')
    parser.add_argument('--forget-logit-offset', type=float, default=0.)
    parser.add_argument('--resume-from')
    parser.add_argument('--loss-downscaling', action='store_true')
    args = parser.parse_args()
    # The SDK resolves image-builder dependencies from process context even when
    # the parent App and Volume were looked up with an explicit environment.
    os.environ['MODAL_ENVIRONMENT'] = 'testing'
    destination = ROOT/'validation/frozen_mac'/args.name
    destination.mkdir(parents=True, exist_ok=True)
    if (destination/'handle.json').exists():
        raise FileExistsError('A handle already exists; inspect that sandbox instead of relaunching')
    paths = sorted((ROOT/'titans').rglob('*.py'))+sorted((ROOT/'checks/frozen_mac').glob('*.py'))
    paths += [ROOT/'checks/run_frozen_mac_sandbox.py', ROOT/'checks/modal_frozen_mac.py']
    paths += sorted((TASK/'common/titans_task').glob('*.py'))
    paths += [TASK/'experiment/babilong/prepared'/name for name in
              ('train-qa1-expanded.pt', 'development-qa1-expanded.pt')]
    if (destination/'protocol.json').exists():
        paths.append(destination/'protocol.json')
    command = ['python', '-u', '-m', 'checks.frozen_mac.sandbox_worker', '--name', args.name,
               '--job', args.job]
    selected_image = image
    if args.job == 'continuation':
        if not args.source:
            raise ValueError('Continuation requires its explicit source condition')
        pairs = ROOT/'validation/frozen_mac/person-training/train-qa1-person-groups.pt'
        paths.append(pairs)
        selected_image = image.add_local_file(pairs, '/data/train-qa1-person-groups.pt')
        if args.book_curriculum:
            for directory, filename in (('far-person-training', 'train-qa1-far-person-groups.pt'),
                                        ('interleaved-person-training', 'train-qa1-interleaved-person-groups.pt')):
                path = ROOT/'validation/frozen_mac'/directory/filename
                paths.append(path)
                selected_image = selected_image.add_local_file(path, '/data/'+filename)
            command.append('--book-curriculum')
        if args.expanded_curriculum:
            if args.book_curriculum:
                raise ValueError('Select only one book curriculum')
            for suffix in ('', '-expanded4', '-expanded16'):
                directory = 'interleaved'+suffix+'-training' if suffix else 'interleaved-person-training'
                filename = f'train-qa1-interleaved{suffix}-person-groups.pt'
                path = ROOT/'validation/frozen_mac'/directory/filename
                paths.append(path)
                selected_image = selected_image.add_local_file(path, '/data/'+filename)
            command.append('--expanded-curriculum')
        command += ['--source', args.source, '--steps', str(args.steps),
                    '--learning-rate', str(args.learning_rate), '--seed', str(args.seed),
                    '--alignment-weight', str(args.alignment_weight),
                    '--positive-alignment-weight', str(args.positive_alignment_weight),
                    '--ordinary-every', str(args.ordinary_every)]
        if args.augment_questions:
            command.append('--augment-questions')
        if args.paired_questions:
            command.append('--paired-questions')
        if args.loss_downscaling:
            command.append('--loss-downscaling')
        if args.resume_from:
            resume_root = ROOT/'validation/frozen_mac'/args.resume_from
            paths.extend(resume_root/filename for filename in (
                'result.json', 'failure-state.pt', 'scaled-gradient-direction.pt'))
            command += ['--resume-from', args.resume_from]
    elif args.job == 'features':
        if not args.source:
            raise ValueError('The feature probe requires its explicit source condition')
        command += ['--source', args.source]
    elif args.job == 'calibration':
        if not args.source:
            raise ValueError('Calibration requires its explicit source condition')
        command += ['--source', args.source, '--forget-logit-offset', str(args.forget_logit_offset)]
    elif args.job == 'gradient-replay':
        if not args.source or not args.reference:
            raise ValueError('Gradient replay requires a failed run and its predecessor')
        for source_name, target_name in (('latest-training.pt', 'replay-checkpoint.pt'),
                                         ('protocol.json', 'replay-protocol.json')):
            path = ROOT/'validation/frozen_mac'/args.source/source_name
            paths.append(path)
            selected_image = selected_image.add_local_file(path, '/data/'+target_name)
        for directory, filename in (
            ('person-training', 'train-qa1-person-groups.pt'),
            ('interleaved-person-training', 'train-qa1-interleaved-person-groups.pt'),
            ('interleaved-expanded4-training', 'train-qa1-interleaved-expanded4-person-groups.pt'),
            ('interleaved-expanded16-training', 'train-qa1-interleaved-expanded16-person-groups.pt')):
            path = ROOT/'validation/frozen_mac'/directory/filename
            paths.append(path)
            selected_image = selected_image.add_local_file(path, '/data/'+filename)
        command += ['--source', args.source, '--reference', args.reference]
    elif args.job in ('verification', 'balanced-ordinary'):
        if not args.source:
            raise ValueError('Verification requires its explicit selected checkpoint')
        reserved = ROOT/'validation/frozen_mac'/args.reservation
        cases, manifest = reserved/'cases.pt', reserved/'manifest.json'
        paths.extend((cases, manifest))
        selected_image = (image.add_local_file(cases, '/data/frozen-mac-reserved.pt')
                          .add_local_file(manifest, '/data/frozen-mac-reserved-manifest.json'))
        if args.job == 'balanced-ordinary':
            for filename, mounted in (('result.json', 'ordinary-prior-result.json'),
                                       ('reserved-predictions.jsonl', 'ordinary-prior-predictions.jsonl')):
                path = ROOT/'validation/frozen_mac'/args.source/filename
                paths.append(path)
                selected_image = selected_image.add_local_file(path, '/data/'+mounted)
        if args.include_interleaved:
            interleaved = ROOT/'validation/frozen_mac/interleaved-development/development-qa1-interleaved.pt'
            paths.append(interleaved)
            selected_image = selected_image.add_local_file(interleaved, '/data/development-qa1-interleaved.pt')
            command.append('--include-interleaved')
        command += ['--source', args.source]
    elif args.job == 'robustness':
        if not args.source:
            raise ValueError('Robustness diagnosis requires its explicit checkpoint')
        paths.append(TASK/'experiment/babilong/prepared/development-qa1-far.pt')
        if args.trace_writes:
            command.append('--trace-writes')
        if args.include_interleaved:
            interleaved = ROOT/'validation/frozen_mac/interleaved-development/development-qa1-interleaved.pt'
            paths.append(interleaved)
            selected_image = image.add_local_file(interleaved, '/data/development-qa1-interleaved.pt')
            command.append('--include-interleaved')
        if args.include_scaled:
            for factor in (8, 32):
                filename = f'development-qa1-scaled{factor}.pt'
                path = ROOT/'validation/frozen_mac/scaled-development'/filename
                paths.append(path)
                selected_image = selected_image.add_local_file(path, '/data/'+filename)
            command.append('--include-scaled')
        command += ['--source', args.source]
    elif args.job in ('feedback', 'forgetting'):
        if not args.source or not args.reference:
            raise ValueError('Feedback diagnosis requires its candidate and completed reference evaluation')
        for factor in (8, 32):
            filename = f'development-qa1-scaled{factor}.pt'
            path = ROOT/'validation/frozen_mac/scaled-development'/filename
            paths.append(path)
            selected_image = selected_image.add_local_file(path, '/data/'+filename)
        reference = ROOT/'validation/frozen_mac'/args.reference
        paths.extend((reference/'result.json', reference/'predictions.jsonl'))
        command += ['--source', args.source, '--reference', args.reference]
    timeout = 10800 if args.job == 'continuation' else 7200
    provenance = {'recorded_before_launch': datetime.now(timezone.utc).isoformat(),
                  'input_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
                  'command': command}
    (destination/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    app = modal.App.lookup('__harbor__', environment_name='testing', create_if_missing=False)
    volume = modal.Volume.from_name('titans-babilong-runs', environment_name='testing')
    with modal.enable_output():
        sandbox = modal.Sandbox.create(*command, app=app, image=selected_image,
                                      name=args.name, tags={'project': 'titans-frozen-mac'},
                                      gpu='H100!', cpu=8, memory=65536, timeout=timeout,
                                      volumes={'/runs': volume}, workdir='/workspace')
    handle = {'sandbox_id': sandbox.object_id, 'parent_app_id': app.app_id,
              'parent_app': '__harbor__', 'environment': 'testing', 'name': args.name,
              'gpu_count': 1, 'timeout_seconds': timeout, 'job': args.job,
              'source': args.source, 'paired_questions': args.paired_questions}
    handle['alignment_weight'] = args.alignment_weight
    handle['positive_alignment_weight'] = args.positive_alignment_weight
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(json.dumps(handle), flush=True)
    with (destination/'stdout.txt').open('w') as log:
        for line in sandbox.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
    errors = sandbox.stderr.read()
    (destination/'stderr.txt').write_text(errors)
    if errors:
        print(errors, flush=True)
    sandbox.wait(raise_on_termination=False)
    status = sandbox.poll()
    (destination/'exit.json').write_text(json.dumps({'exit_code': status})+'\n')
    if status != 0:
        raise RuntimeError(f'Sandbox exited with status {status}; saved logs and handle identify this run')
    payload = b''.join(volume.read_file(f'{args.name}/result.json'))
    (destination/'result.json').write_bytes(payload)
    print('saved completed result', flush=True)


if __name__ == '__main__':
    main()
