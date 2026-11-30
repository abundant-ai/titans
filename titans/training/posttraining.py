"""Single-instance FP32 QA training with one gradient graph per packed block."""

import time
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from titans.core.protocols import LossContext, LossValue, Objective, UpdateContext, UpdateRule
from titans.core.types import (
    AnswerTokens,
    Observe,
    PostTrainingBlock,
    TrainingConfig,
    TrainingResult,
)
from titans.data.chat import tokenizer_fingerprint
from titans.data.posttraining import BLOCK_SIZE, IGNORE_INDEX
from titans.runtime.state import StreamState
from titans.training.learning import validate_loss
from titans.training.precision import clip_gradients
from titans.training.pretraining import _prepare_next_block, fp32_execution

if TYPE_CHECKING:
    from titans.runtime.model import ContinualModel


def validate_block(block: PostTrainingBlock, vocabulary: int, fingerprint: str) -> None:
    """Validate a complete CPU/device block before advancing the document stream.

    Args:
        block: Pretokenized observations and atomic QA branches.
        vocabulary: Model output vocabulary capacity.
        fingerprint: Expected tokenizer identity.

    Raises:
        ValueError: Shape, dtype, budget, target alignment or tokenizer is invalid.
    """
    if block.tokenizer_fingerprint not in (None, fingerprint):
        raise ValueError("Post-training data does not match the model tokenizer")
    total = 0
    for event in block.events:
        if not isinstance(event, (Observe, AnswerTokens)):
            raise ValueError("Unknown post-training event")
        ids = event.token_ids if isinstance(event, Observe) else event.input_ids
        if (ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1
                or ids.dtype != torch.long or ids.min() < 0 or ids.max() >= vocabulary):
            raise ValueError("Post-training inputs require int64 [1, T] tensors with valid IDs")
        total += ids.numel()
        if isinstance(event, AnswerTokens):
            labels = event.next_token_labels
            if labels.shape != ids.shape or labels.dtype != torch.long:
                raise ValueError("Answer labels must match input shape and int64 dtype")
            valid = labels != IGNORE_INDEX
            if not valid.any() or (labels[valid].min() < 0 or labels[valid].max() >= vocabulary):
                raise ValueError("An answer requires valid supervised targets")
            if not torch.equal(labels[:, :-1][valid[:, :-1]], ids[:, 1:][valid[:, :-1]]):
                raise ValueError("Answer labels must be shifted next-token targets")
    if not 1 <= total <= BLOCK_SIZE:
        raise ValueError("Post-training blocks require 1 to 4096 forwarded tokens")


def forward_tokens(model: "ContinualModel", ids: Tensor, state: StreamState, *,
                   write: bool = True, last_only: bool = False) -> Tensor:
    """Run causal protocol-owned execution without the legacy prefill scheduler.

    Args:
        model: FP32 model.
        ids: One instance of token IDs.
        state: Stream or disposable branch to advance.
        write: Whether the inner algorithm may update active memory.
        last_only: Avoid retaining unneeded output vectors for documents.

    Returns:
        Normalized hidden vectors; vocabulary projection is deferred until supervision.
    """
    ids = ids.to(model.backbone.model.embed_tokens.weight.device)
    result = model._forward_embeddings(model.backbone.model.embed_tokens(ids), state,
                                       write=write, last_only=last_only, return_hidden=True)
    state._tokens += ids.numel()
    for memory in (*state.memory.values(), *state._retrieval.values(),
                   *state._retired.values()):
        if any(t.is_floating_point() and t.dtype != torch.float32 for t in memory.tensors()):
            raise ValueError("Post-training memory buffers must use FP32")
    return result


def answer_loss(model: "ContinualModel", event: AnswerTokens, state: StreamState, *,
                objective: Objective | None = None, train_backbone: bool = False,
                write: bool = True, objective_state: StreamState | None = None) -> LossValue:
    """Score only supervised next-token positions after causal branch execution.

    Args:
        model: FP32 model with selected trainable shared parameters.
        event: Inputs and already shifted labels.
        state: Disposable branch, mutated by the causal forward pass.
        objective: Custom objective over selected logits, or ordinary cross-entropy.
        train_backbone: Expose backbone parameters to custom objectives.
        write: Permit inner writes on the branch; explicit feedback rules use read-only.
        objective_state: Pre-question state for explicit-update protocol compatibility.

    Returns:
        Summed differentiable loss and its positive normalization weight.
    """
    hidden = forward_tokens(model, event.input_ids, state, write=write)
    labels = event.next_token_labels.to(hidden.device).flatten()
    selected = labels != IGNORE_INDEX
    hidden = hidden.flatten(0, 1)[selected]
    targets = labels[selected]
    if objective is None and model.config.use_liger and hidden.is_cuda:
        from titans.optim.gpu_ops import liger_loss

        result = LossValue(liger_loss(model.backbone.lm_head.weight, hidden, targets),
                           float(targets.numel()))
    else:
        logits = model.backbone.lm_head(hidden)
        if objective is None:
            result = LossValue(F.cross_entropy(logits.float(), targets, reduction="sum"),
                               float(targets.numel()))
        else:
            result = objective(LossContext(
                logits, targets, objective_state or state, model.shared_parameters(), "answer",
                tuple(model.backbone.parameters()) if train_backbone else (),
            ))
    validate_loss(result)
    return result


def explicit_update(model: "ContinualModel", event: AnswerTokens, state: StreamState,
                    objective: Objective | None, rule: UpdateRule, train_backbone: bool
                    ) -> float:
    """Invoke a caller-owned update once per QA, committing only explicit W replacements.

    Args:
        model: Model whose shared parameters the callback may update.
        event: Complete released QA supervision.
        state: Continuing document stream.
        objective: Optional custom loss.
        rule: Caller-owned update policy and optimizer.
        train_backbone: Expose theta separately to the policy.

    Returns:
        Normalized checkpoint loss, matching the explicit feedback protocol.
    """
    was_training = model.training
    model.eval()
    try:
        working = state._copy()
        memory = {(layer, name): tensor for layer, value in working.memory.items()
                  for name, tensor in value.adaptable().items()}
        for tensor in memory.values():
            if not tensor.is_floating_point():
                raise ValueError("Adaptable memory tensors must be floating point")
            tensor.requires_grad_(True)
        result = answer_loss(model, event, working._copy(), objective=objective,
                             train_backbone=train_backbone, write=False, objective_state=working)
        normalized = result.value / result.weight
        measured = float(normalized.detach())
        changed = rule(UpdateContext(normalized, model.shared_parameters(), memory,
                                     tuple(model.backbone.parameters()) if train_backbone else ()))
        for key, tensor in changed.memory.items():
            if key not in memory:
                raise ValueError("Updater returned an undeclared memory target")
            previous = memory[key]
            if tensor.shape != previous.shape or tensor.dtype != previous.dtype or tensor.device != previous.device:
                raise ValueError("Memory replacement changed shape, device or dtype")
            if not torch.isfinite(tensor).all():
                raise FloatingPointError("Updater returned nonfinite memory")
            working.memory[key[0]].replace({key[1]: tensor})
        state._memory = working._memory
        state._detach()
        return measured
    finally:
        model.train(was_training)


def fit_blocks(model: "ContinualModel", blocks: Iterable[PostTrainingBlock], config: TrainingConfig,
               *, loss: Objective | None = None, update: UpdateRule | None = None) -> TrainingResult:
    """Train FP32 document streams in blocks of up to 4096 tokens.

    Args:
        model: Runtime with arbitrary protocol-conforming memory and connections.
        blocks: Offline tokenized single-instance blocks. A starts_new_stream marker
            initializes the next independent story with current shared parameters.
        config: Output, budget, trainable parameters and learning rate. Legacy scheduling
            fields and episode reset policy do not control this path.
        loss: Optional objective retaining its own positive normalization weight.
        update: Optional caller-owned QA update policy; no AdamW is created for it.

    Returns:
        Checkpoint, token/step counts, normalized loss and detached continuing memory.

    Raises:
        ValueError: Invalid blocks or an empty input stream.
        FileExistsError: Output checkpoint already exists.
        FloatingPointError: Nonfinite loss, memory replacement or gradient.
    """
    if config.output_dir.exists():
        raise FileExistsError(config.output_dir)
    started = time.perf_counter()
    train_backbone = not (config.freeze_backbone if config.freeze_backbone is not None
                          else model.backbone_kind != "scratch")
    previous_flags = tuple(p.requires_grad for p in model.parameters())
    was_training, was_checkpointing = model.training, model._checkpoint_backbone
    state: StreamState | None = None
    optimizer: torch.optim.AdamW | None = None
    tokens = steps = 0
    total_loss = total_weight = 0.0
    stopped = False
    device = model.backbone.model.embed_tokens.weight.device
    fingerprint = tokenizer_fingerprint(model.tokenizer)
    model._revision += 1
    try:
        model.float()
        model.train()
        model.backbone.requires_grad_(train_backbone)
        for parameter in model.shared_parameters():
            parameter.requires_grad_(True)
        model._checkpoint_backbone = config.activation_checkpointing
        parameters = model.outer_parameters(train_backbone=train_backbone)
        if update is None:
            optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate)
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.enable_grad(), fp32_execution(device):
            torch.manual_seed(config.seed)
            for block in blocks:
                validate_block(block, model.backbone.config.vocab_size, fingerprint)
                if state is None or block.starts_new_stream:
                    state = model._new_state(prefix_hidden_only=True)
                else:
                    _prepare_next_block(model, state)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                losses: list[Tensor] = []
                weight = 0.0
                for event in block.events:
                    remaining = config.max_tokens - tokens
                    ids = event.token_ids if isinstance(event, Observe) else event.input_ids
                    if remaining <= 0 or (isinstance(event, AnswerTokens) and ids.numel() > remaining):
                        stopped = True
                        break
                    if isinstance(event, Observe):
                        count = min(ids.numel(), remaining)
                        forward_tokens(model, ids[:, :count], state, last_only=True)
                        tokens += count
                        if event.document_end and count == ids.numel():
                            state._documents += 1
                        if count < ids.numel():
                            stopped = True
                            break
                    elif update is not None:
                        total_loss += explicit_update(model, event, state, loss, update, train_backbone)
                        total_weight += 1
                        tokens += ids.numel()
                        steps += 1
                        _prepare_next_block(model, state)
                    else:
                        branch = state._copy()
                        result = answer_loss(model, event, branch, objective=loss,
                                             train_backbone=train_backbone)
                        losses.append(result.value)
                        weight += result.weight
                        total_loss += float(result.value.detach())
                        total_weight += result.weight
                        tokens += ids.numel()
                if losses:
                    assert optimizer is not None
                    (torch.stack(losses).sum() / weight).backward()
                    clip_gradients(parameters, 1.0)
                    optimizer.step()
                    steps += 1
                state._detach()
                if stopped or tokens >= config.max_tokens:
                    stopped = True
                    break
            if state is None:
                raise ValueError("Post-training requires at least one block")
            # The returned stream is also at a block boundary. Refresh it under
            # the final parameters without retaining a graph that cannot be used.
            with torch.no_grad():
                _prepare_next_block(model, state)
        checkpoint = model.save_pretrained(config.output_dir)
    except Exception:
        if state is not None:
            state._valid = False
        raise
    finally:
        if state is not None:
            state._detach()
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        for parameter, enabled in zip(model.parameters(), previous_flags, strict=True):
            parameter.requires_grad_(enabled)
        model.train(was_training)
        model._checkpoint_backbone = was_checkpointing
    return TrainingResult(checkpoint, tokens, steps, total_loss / total_weight if total_weight else None,
                          time.perf_counter() - started,
                          "token_budget" if stopped else "data_exhausted", state)
