"""Run a frozen-MAC experiment inside one isolated GPU sandbox."""

import argparse
from pathlib import Path

import torch

from checks.frozen_mac.initialization import run_initializations
from checks.frozen_mac.study import StudyConfig


def main() -> None:
    """Check the one-H100 invariant and execute the explicitly selected experiment.

    Initialization runs its two fresh conditions sequentially. Continuation loads
    one verified frozen-Qwen MAC adapter and executes a fixed additional budget,
    optionally with paired-person supervision and final retention controls.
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
    parser.add_argument('--trace-writes', action='store_true')
    parser.add_argument('--reference')
    parser.add_argument('--forget-logit-offset', type=float, default=0.)
    parser.add_argument('--resume-from')
    parser.add_argument('--loss-downscaling', action='store_true')
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or 'H100' not in torch.cuda.get_device_name():
        raise RuntimeError('This experiment requires exactly one visible H100')
    print('device', torch.cuda.get_device_name(), flush=True)
    if args.job == 'initialization':
        run_initializations(Path('/runs')/args.name, StudyConfig())
    elif args.job == 'features':
        from checks.frozen_mac.features import run_feature_probe

        if not args.source:
            raise ValueError('The feature probe requires its explicit source condition')
        run_feature_probe(args.name, args.source)
    elif args.job == 'balanced-ordinary':
        from checks.frozen_mac.balanced_ordinary import run_balanced_ordinary

        if not args.source:
            raise ValueError('Balanced ordinary inference requires its fixed native checkpoint')
        run_balanced_ordinary(args.name, args.source)
    elif args.job == 'verification':
        from checks.frozen_mac.verification import run_verification

        if not args.source:
            raise ValueError('Verification requires its explicit selected checkpoint')
        run_verification(args.name, args.source, interleaved_controls=args.include_interleaved)
    elif args.job == 'robustness':
        from checks.frozen_mac.robustness import run_robustness

        if not args.source:
            raise ValueError('Robustness diagnosis requires its explicit checkpoint')
        run_robustness(args.name, args.source, include_interleaved=args.include_interleaved,
                       include_scaled=args.include_scaled, trace_writes=args.trace_writes)
    elif args.job == 'feedback':
        from checks.frozen_mac.feedback import run_feedback

        if not args.source or not args.reference:
            raise ValueError('Feedback diagnosis requires its candidate and completed reference')
        run_feedback(args.name, args.source, args.reference)
    elif args.job == 'forgetting':
        from checks.frozen_mac.forgetting import run_forgetting

        if not args.source or not args.reference:
            raise ValueError('Forgetting diagnosis requires its candidate and completed reference')
        run_forgetting(args.name, args.source, args.reference)
    elif args.job == 'calibration':
        from checks.frozen_mac.calibration import run_calibration

        if not args.source:
            raise ValueError('Calibration requires its explicit source condition')
        run_calibration(args.name, args.source, args.forget_logit_offset)
    elif args.job == 'gradient-replay':
        from checks.frozen_mac.gradient_replay import run_gradient_replay

        if not args.source or not args.reference:
            raise ValueError('Gradient replay requires its failed run and predecessor checkpoint')
        run_gradient_replay(args.name, args.source, args.reference)
    else:
        from checks.frozen_mac.continuation import run_continuation

        if not args.source:
            raise ValueError('Continuation requires its explicit source condition')
        run_continuation(args.name, args.source, args.steps, args.learning_rate,
                         args.seed, args.paired_questions, alignment_weight=args.alignment_weight,
                         positive_alignment_weight=args.positive_alignment_weight,
                         augment_questions=args.augment_questions, ordinary_every=args.ordinary_every,
                         book_curriculum=args.book_curriculum,
                         expanded_curriculum=args.expanded_curriculum,
                         resume_from=args.resume_from, loss_downscaling=args.loss_downscaling)
    print('experiment complete', args.name, flush=True)


if __name__ == '__main__':
    main()
