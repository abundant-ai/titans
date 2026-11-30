"""Continue frozen-Qwen MAC learning with ordinary or paired-person supervision."""

import gc
import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import torch

from checks.frozen_mac.alignment import FactAddress, aligned_loss, evaluate_addresses
from checks.frozen_mac.curriculum import BookCurriculum, sample_book_rows, sample_expanded_rows
from checks.frozen_mac.person_questions import PersonGroup, TrainingCase
from checks.frozen_mac.query_variants import VARIANTS, augment_query
from checks.frozen_mac.retention import evaluate_retention
from checks.frozen_mac.scaled_backward import backward_with_downscaling
from checks.frozen_mac.study import StudyConfig, make_model, tensor_digest
from titans.training.precision import clip_gradients
from titans.training.pretraining import fp32_execution


def sample_training_rows(rows: Sequence[TrainingCase], groups: Sequence[PersonGroup] | None,
                         rng: random.Random) -> list[TrainingCase]:
    """Draw four ordinary questions or two pairs with different person-location answers.

    Args:
        rows: Original prepared training examples, used when groups is absent.
        groups: Verified training-only sources containing all known-person questions.
        rng: Owned sampler whose state is saved alongside optimizer checkpoints.

    Returns:
        Four examples. Each paired group contributes two questions about the same
        unchanged source with different targets. An invalid single-answer group
        raises before any model update instead of silently weakening the objective.
    """
    if groups is None:
        return [rows[rng.randrange(len(rows))] for _ in range(4)]
    selected = []
    for _ in range(2):
        queries = groups[rng.randrange(len(groups))]['queries']
        pairs = [(left, right) for index, left in enumerate(queries)
                 for right in queries[index+1:] if left['target'] != right['target']]
        if not pairs:
            raise ValueError('Paired supervision requires two distinct final locations')
        selected.extend(pairs[rng.randrange(len(pairs))])
    return selected


def run_continuation(name: str, source: str, steps: int, learning_rate: float,
                     seed: int, paired_questions: bool,
                     checkpoint_callback: Callable[[], None] | None = None,
                     alignment_weight: float = 0.,
                     positive_alignment_weight: float = 0.,
                     augment_questions: bool = False,
                     ordinary_every: int = 0,
                     book_curriculum: bool = False,
                     expanded_curriculum: bool = False,
                     resume_from: str | None = None,
                     loss_downscaling: bool = False) -> dict[str, object]:
    """Restore a phi-only MAC adapter, train a fixed budget, then test selection and retention.

    Original metadata reconstructs Qwen and its MAC placement. All phi tensors
    are restored while Qwen and the persistent prefix stay frozen. AdamW restarts
    because the first placement study saved adapters only. The fixed sampling seed
    supplies four questions per step; paired mode draws two sources and asks two
    people with different locations in each. Development is measured every 200
    steps, without selecting or stopping on its score. The fixed final checkpoint
    receives empty-memory, association and matrix-only retention controls.

    Args:
        name: New directory under /runs for predictions, reports and phi checkpoints.
        source: Existing /runs-relative condition directory with adapter and report.
        steps: Additional optimizer updates, fixed before execution.
        learning_rate: AdamW learning rate applied only to trainable phi.
        seed: New record-sampling seed, independent of model reconstruction.
        paired_questions: Select same-source questions with different correct rooms.
        checkpoint_callback: Optional durable commit after intermediate and final saves.
            Sandbox mounts commit in the background and when their process exits.
        alignment_weight: Optional training-only contrastive query/key objective,
            using same-source person identities. Forward MAC and inference are unchanged.
        positive_alignment_weight: Additional matching-pair distance inside the
            addressing objective, multiplied by alignment_weight in the total loss.
        augment_questions: Uniformly sample the declared wording/whitespace variants
            for each training question, while preserving source tokens and targets.
        ordinary_every: Every Nth update retains ordinary source context and partial
            writes; zero keeps matrix-only training. Other updates remain isolated.
        book_curriculum: Pair one short source with one distant or official interleaved
            book source per update. The distant suffix grows through fixed stages;
            all full interleaved sources are preserved. These are training-only data.
        expanded_curriculum: Instead use complete interleaved sources with fixed
            1x/4x/16x book-span expansion stages, preserving every movement fact
            once. Mutually exclusive with the earlier book curriculum. A forward
            and backward pass over the longest pair checks memory capacity before
            optimizer updates; it does not alter shared parameters or sampler RNG.
        resume_from: Completed gradient-replay directory containing the state just
            before a rejected update. Restore its phi, AdamW state and pre-sampling
            RNG, then continue toward the same global step budget. Requires the
            expanded curriculum and verified backward downscaling.
        loss_downscaling: Retry nonfinite backward passes at declared power-of-two
            loss scales, preserving the full graph and globally clipped direction.
            Finite ordinary passes retain the original clipping implementation.

    Returns:
        Original and final decoder hashes, sampling configuration, complete losses
        and final retrieval controls. Optimizer/RNG state is saved for later reuse.
    """
    from titans_task.babilong_transfer import FILLER
    from titans_task.memory_association_cases import association_cases
    from titans_task.memory_batched_training import prepared_loss
    from titans_task.memory_dependency_training import memory_score

    if alignment_weight < 0 or (alignment_weight > 0 and not paired_questions):
        raise ValueError('Addressing supervision requires a nonnegative weight and paired questions')
    if positive_alignment_weight < 0 or (positive_alignment_weight and not alignment_weight):
        raise ValueError('Positive-pair supervision requires a nonnegative weight and addressing loss')
    if ordinary_every < 0 or ((augment_questions or ordinary_every) and not alignment_weight):
        raise ValueError('Query/context augmentation requires addressing supervision and a nonnegative interval')
    if book_curriculum and (not paired_questions or not alignment_weight):
        raise ValueError('Book curriculum requires paired addressing supervision')
    if expanded_curriculum and (book_curriculum or not paired_questions or not alignment_weight):
        raise ValueError('Expanded curriculum requires paired addressing and excludes book_curriculum')
    if loss_downscaling and not alignment_weight:
        raise ValueError('Backward downscaling currently requires the explicit addressing objective')
    if resume_from and (not expanded_curriculum or not loss_downscaling):
        raise ValueError('Gradient replay resumption requires expanded data and backward downscaling')
    root = Path('/runs')/name
    root.mkdir()
    source_root = Path('/runs')/source
    previous = json.loads((source_root/'result.json').read_text())
    if (previous['connection'] != 'PretrainedMACConnection' or not previous['decoder_unchanged']
            or previous['decoder_trainable_parameters'] != 0):
        raise ValueError('Source must be a verified frozen-Qwen MAC condition')
    model = make_model(tuple(previous['layers']), StudyConfig(**previous['settings']))
    adapter = torch.load(source_root/'adapter.pt', weights_only=True)
    if any(key.startswith('backbone.') for key in adapter):
        raise ValueError('Phi adapter contains decoder tensors')
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Adapter did not restore all phi tensors')
    before = tensor_digest(model.backbone)
    if before != previous['decoder_sha256_before']:
        raise ValueError('Pretrained decoder differs from the source condition')
    parameters = tuple(parameter for parameter in model.shared_parameters() if parameter.requires_grad)
    backbone_ids = {id(parameter) for parameter in model.backbone.parameters()}
    if any(id(parameter) in backbone_ids for parameter in parameters):
        raise AssertionError('Decoder parameter entered the phi optimizer')
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    rng = random.Random(seed)
    start_step = 0
    resume_metadata = None
    if resume_from:
        resume_root = Path('/runs')/resume_from
        diagnosis = json.loads((resume_root/'result.json').read_text())
        if (diagnosis['decoder_sha256'] != before or diagnosis['failed_update_applied']
                or not diagnosis['trace_phi_unchanged'] or diagnosis['scaled_direction_parity'] is None
                or diagnosis['scaled_direction_parity']['direction_relative_l2'] > 1e-6):
            raise ValueError('Resumption requires verified frozen-decoder and gradient-direction parity')
        packet_path = resume_root/'failure-state.pt'
        packet = torch.load(packet_path, map_location='cpu', weights_only=True)
        if any(key.startswith('backbone.') for key in packet['adapter']):
            raise ValueError('Replay packet includes decoder parameters')
        missing, unexpected = model.load_state_dict(packet['adapter'], strict=False)
        if unexpected or any(not key.startswith('backbone.') for key in missing):
            raise ValueError('Replay packet failed to restore all phi tensors')
        optimizer.load_state_dict(packet['optimizer'])
        if any(group['lr'] != learning_rate for group in optimizer.param_groups):
            raise ValueError('Declared learning rate differs from the restored optimizer')
        rng.setstate(packet['rng_before'])
        start_step = int(packet['step_before_failed_update'])
        if packet['failed_step'] != start_step+1 or not 0 < start_step < steps:
            raise ValueError('Invalid replay resumption boundary')
        resume_metadata = {'source': resume_from, 'restored_step': start_step,
                           'first_update': packet['failed_step'],
                           'checkpoint_sha256': hashlib.sha256(packet_path.read_bytes()).hexdigest(),
                           'optimizer_restored': True, 'sampler_restored': True}
        del packet
    if loss_downscaling and float(model.backbone.config.attention_dropout) != 0:
        raise ValueError('Deterministic backward retries require zero decoder dropout')
    train = torch.load('/data/train-qa1-expanded.pt', weights_only=True)
    pair_path = Path('/data/train-qa1-person-groups.pt')
    groups = torch.load(pair_path, weights_only=True) if paired_questions else None
    book_paths = (Path('/data/train-qa1-far-person-groups.pt'),
                  Path('/data/train-qa1-interleaved-person-groups.pt')) if book_curriculum else ()
    if expanded_curriculum:
        book_paths = tuple(Path('/data')/f'train-qa1-interleaved{suffix}-person-groups.pt'
                           for suffix in ('', '-expanded4', '-expanded16'))
    book_groups = [torch.load(path, weights_only=True) for path in book_paths]
    curriculum_config = BookCurriculum()
    dev = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    history = []
    recent = []
    recent_address = []
    address_cache: dict[str, FactAddress] = {}
    started = time.monotonic()
    preflight = None
    scaling_events = []
    with fp32_execution(model.backbone.device):
        if expanded_curriculum and not resume_from:
            model.train()
            phi_before_preflight = tensor_digest(model.memories)
            largest = max(book_groups[-1], key=lambda group: group['queries'][0]['document_ids'].shape[1])
            probe, _ = sample_expanded_rows(groups, [[largest]], random.Random(seed+1),
                                            address_cache, step=1, steps=1)
            torch.cuda.reset_peak_memory_stats()
            probe_loss, _ = aligned_loss(model, probe, address_cache, alignment_weight,
                                         positive_alignment_weight)
            if not torch.isfinite(probe_loss):
                raise FloatingPointError('Nonfinite longest-context preflight loss')
            probe_loss.backward()
            if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                raise AssertionError('Frozen decoder received preflight gradients')
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in parameters):
                raise FloatingPointError('Nonfinite longest-context preflight gradients')
            preflight = {'source_tokens': int(largest['queries'][0]['document_ids'].shape[1]),
                         'loss': float(probe_loss.detach()), 'optimizer_steps': 0,
                         'peak_gpu_memory_gib': torch.cuda.max_memory_allocated()/2**30,
                         'phi_unchanged': tensor_digest(model.memories) == phi_before_preflight}
            if not preflight['phi_unchanged']:
                raise AssertionError('Capacity preflight changed shared parameters')
            optimizer.zero_grad(set_to_none=True)
            del probe_loss, probe
            gc.collect()
            torch.cuda.empty_cache()
            (root/'capacity-preflight.json').write_text(json.dumps(preflight, indent=2)+'\n')
            print('longest-context capacity preflight', preflight, flush=True)
        model.eval()
        initial = memory_score(model, dev, root/'initial.jsonl')
        print('reloaded', source, initial, flush=True)
        initial_address = evaluate_addresses(model, dev, address_cache) if alignment_weight else None
        if initial_address is not None:
            print('initial addresses', initial_address, flush=True)
        for step in range(start_step+1, steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            rng_before = rng.getstate()
            sampling_metrics = {}
            if expanded_curriculum:
                selected, sampling_metrics = sample_expanded_rows(
                    groups, book_groups, rng, address_cache, step=step, steps=steps)
            elif book_curriculum:
                selected, sampling_metrics = sample_book_rows(
                    groups, book_groups[0], book_groups[1], rng, address_cache,
                    step=step, steps=steps, config=curriculum_config)
            else:
                selected = sample_training_rows(train, groups, rng)
            if augment_questions:
                selected = [augment_query(row, VARIANTS[rng.randrange(len(VARIANTS))],
                                          model.tokenizer, address_cache, model.prompt_format) for row in selected]
            preserve_context = bool(ordinary_every and step % ordinary_every == 0)
            if loss_downscaling:
                attempts = []
                try:
                    value, address_metrics, norm = backward_with_downscaling(
                        partial(aligned_loss, model, selected, address_cache, alignment_weight,
                                positive_alignment_weight, preserve_context=preserve_context),
                        parameters, attempts=attempts)
                except (FloatingPointError, AssertionError):
                    saved = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()
                             if not key.startswith('backbone.')}
                    torch.save({'adapter': saved, 'optimizer': optimizer.state_dict(),
                                'step_before_failed_update': step-1, 'failed_step': step,
                                'rng_before': rng_before, 'rng_after': rng.getstate()},
                               root/'failure-state.pt')
                    (root/'failure.json').write_text(json.dumps({'step': step, 'attempts': attempts,
                        'ids': [row['id'] for row in selected], 'optimizer_update_applied': False}, indent=2)+'\n')
                    raise
                address_metrics.update(sampling_metrics)
                recent_address.append(address_metrics)
                if resume_from and step == start_step+1:
                    if ([row['id'] for row in selected] != diagnosis['failure']['ids']
                            or value != diagnosis['failure']['loss']):
                        raise AssertionError('Resumption did not reproduce the saved failing objective')
                    expected_direction = torch.load(resume_root/'scaled-gradient-direction.pt',
                                                    map_location='cpu', weights_only=True)
                    actual_direction = torch.cat([parameter.grad.detach().cpu().double().flatten()
                                                  for parameter in parameters if parameter.grad is not None])
                    actual_direction /= actual_direction.norm()
                    error = float((actual_direction-expected_direction).norm())
                    if error > 1e-6 or not math.isclose(
                            norm, diagnosis['scaled_direction_parity']['unscaled_global_norm'], rel_tol=1e-6):
                        raise AssertionError('Recovered optimizer gradient differs from the verified direction')
                    resume_metadata['first_update_direction_l2_error'] = error
                    resume_metadata['first_objective_reproduced'] = True
                    print('resumed first gradient verified', error, norm, flush=True)
                    del expected_direction, actual_direction
                if len(attempts) > 1:
                    event = {'step': step, 'attempts': attempts, 'ids': [row['id'] for row in selected]}
                    scaling_events.append(event)
                    (root/'loss-downscaling-events.json').write_text(json.dumps(scaling_events, indent=2)+'\n')
                    print('backward recovered', step, attempts[-1], flush=True)
            elif alignment_weight:
                loss, address_metrics = aligned_loss(model, selected, address_cache, alignment_weight,
                                                     positive_alignment_weight,
                                                     preserve_context=preserve_context)
                address_metrics.update(sampling_metrics)
                recent_address.append(address_metrics)
            else:
                loss = prepared_loss(model, selected)
            if not loss_downscaling:
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite continuation loss')
                loss.backward()
                value = float(loss.detach())
            if any(parameter.grad is not None for parameter in model.backbone.parameters()):
                raise AssertionError('Frozen decoder received gradients')
            if not loss_downscaling:
                norm = clip_gradients(parameters, 1.)
            optimizer.step()
            recent.append(value)
            if step % 50 == 0:
                item = {'step': step, 'mean_loss': sum(recent)/len(recent), 'gradient_norm': norm}
                item['peak_gpu_memory_gib'] = torch.cuda.max_memory_allocated()/2**30
                if recent_address:
                    item.update({key: sum(row[key] for row in recent_address)/len(recent_address)
                                 for key in recent_address[0]})
                    recent_address.clear()
                history.append(item)
                print(item, flush=True)
                recent.clear()
            if step % 200 == 0:
                model.eval()
                score = memory_score(model, dev, root/f'dev-{step}.jsonl')
                history.append({'step': step, 'development': score})
                print('development', step, score, flush=True)
                if alignment_weight:
                    addresses = evaluate_addresses(model, dev, address_cache)
                    history.append({'step': step, 'development_addresses': addresses})
                    print('development addresses', step, addresses, flush=True)
                saved = {key: value.detach().cpu() for key, value in model.state_dict().items()
                         if not key.startswith('backbone.')}
                torch.save({'adapter': saved, 'optimizer': optimizer.state_dict(),
                            'rng_state': rng.getstate(), 'step': step}, root/'latest-training.pt')
                (root/'progress.json').write_text(json.dumps(history, indent=2)+'\n')
                if checkpoint_callback is not None:
                    checkpoint_callback()
        model.eval()
        final_address = evaluate_addresses(model, dev, address_cache) if alignment_weight else None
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
        if retention['conditions']['facts']['correct'] != associations['strict_correct']:
            raise AssertionError('Staged retention failed to reproduce the facts-only association score')
    after = tensor_digest(model.backbone)
    if before != after:
        raise AssertionError('Decoder changed during continuation')
    saved = {key: value.detach().cpu() for key, value in model.state_dict().items()
             if not key.startswith('backbone.')}
    torch.save(saved, root/'adapter.pt')
    torch.save({'optimizer': optimizer.state_dict(), 'rng_state': rng.getstate(),
                'step': steps}, root/'optimizer.pt')
    training_ids = ([row['id'] for row in train] if groups is None else
                    [row['id'] for group in groups for row in group['queries']])
    training_ids += [row['id'] for collection in book_groups for group in collection for row in group['queries']]
    result = {'source': source, 'layers': previous['layers'], 'settings': previous['settings'],
              'titans_config': previous['titans_config'], 'initial': initial,
              'continuation': {'steps': steps, 'learning_rate': learning_rate, 'seed': seed,
                               'batch_size': 4, 'optimizer_restarted': resume_from is None,
                               'resume': resume_metadata,
                               'optimizer_updates_this_job': steps-start_step,
                               'loss_downscaling': loss_downscaling,
                               'paired_questions': paired_questions,
                               'alignment_weight': alignment_weight,
                               'positive_alignment_weight': positive_alignment_weight,
                               'question_variants': list(VARIANTS) if augment_questions else ['canonical'],
                               'ordinary_every': ordinary_every,
                               'ordinary_updates': (steps//ordinary_every-start_step//ordinary_every)
                               if ordinary_every else 0,
                               'book_curriculum': book_curriculum,
                               'expanded_curriculum': expanded_curriculum,
                               'expansion_factors': [1, 4, 16] if expanded_curriculum else [],
                               'book_gaps': list(curriculum_config.gaps) if book_curriculum else [],
                               'book_data_sha256': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                                    for path in book_paths},
                               'paired_data_sha256': hashlib.sha256(pair_path.read_bytes()).hexdigest()
                               if paired_questions else None},
              'development': final, 'empty_memory': empty, 'associations': associations,
              'associations_2048': distant, 'staged_retention': retention, 'history': history,
              'initial_addresses': initial_address, 'final_addresses': final_address,
              'capacity_preflight': preflight,
              'loss_downscaling_events': scaling_events,
              'decoder_sha256_before': before, 'decoder_sha256_after': after,
              'decoder_unchanged': before == after, 'decoder_trainable_parameters': 0,
              'phi_trainable_parameters': sum(parameter.numel() for parameter in parameters),
              'frozen_persistent_prefix': True, 'connection': 'PretrainedMACConnection',
              'train_ids': training_ids, 'seconds': time.monotonic()-started,
              'device': torch.cuda.get_device_name()}
    (root/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    if checkpoint_callback is not None:
        checkpoint_callback()
    return result
