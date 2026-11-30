"""Measure and supervise MAC query/key addressing without changing its forward path."""

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TypedDict
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import PreTrainedTokenizerBase

from checks.frozen_mac.episodes import committed_document
from checks.frozen_mac.person_questions import TrainingCase, final_locations
from titans import ConnectionContext, ConnectionPlan, TitansModel
from titans.core.protocols import MemoryModule, MemoryState
from titans.methods.titans import MemoryState as FastMemoryState
from titans.methods.titans import NeuralMemory, project_tokens
from titans.runtime.state import StreamState
from titans.training.posttraining import forward_tokens


@dataclass(frozen=True)
class FactAddress:
    """Training-only final-fact positions and the person requested by a question."""

    positions: tuple[int, ...]
    target: int
    query_position: int


class AddressRecord(TypedDict):
    """Tensor-free serialization of a verified training-only fact address."""

    positions: tuple[int, ...]
    target: int
    query_position: int


def fact_address(row: TrainingCase, tokenizer: PreTrainedTokenizerBase) -> FactAddress:
    """Locate actual writer tokens for each person's last movement in a QA1 story.

    Args:
        row: Prepared training/development record, including the target-free prompt.
        tokenizer: Original fast tokenizer supporting character offset mappings.

    Returns:
        Last room-token positions for all named people and the requested person's
        index. The query is the final prompt token, before any teacher answer.
        Unsupported grammar or a tokenization/prompt mismatch raises. Answer labels
        are checked for their boundary only; their values do not define addresses.
    """
    text = tokenizer.decode(row['document_ids'][0], skip_special_tokens=True)
    people = tuple(final_locations(text))
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded['input_ids'] != row['document_ids'][0, :len(encoded['input_ids'])].tolist():
        raise ValueError('Decoded source did not round-trip to its actual writer tokens')
    endpoints = {}
    for sentence in re.finditer(r'[^.]+\.', text):
        person = sentence.group().strip().split()[0]
        character = sentence.start()+len(sentence.group()[:-1].rstrip())-1
        matches = [index for index, (start, end) in enumerate(encoded['offset_mapping'])
                   if start <= character < end]
        if len(matches) != 1:
            raise ValueError('The final room character does not identify one writer token')
        endpoints[person] = matches[0]
    question = re.fullmatch(r'Where is (Mary|John|Sandra|Daniel)\?', row['question'])
    if question is None or question[1] not in people:
        raise ValueError('Question must name a person present in this source')
    position = row['prompt_ids'].shape[1]-1
    first_label = int((row['qa_labels'][0] != -100).nonzero()[0])
    if first_label != position or not torch.equal(
            row['qa_input_ids'][:, :position+1], row['prompt_ids']):
        raise ValueError('Alignment query must precede every teacher answer token')
    return FactAddress(tuple(endpoints[person] for person in people), people.index(question[1]), position)


def capture_finish(original: Callable[..., Tensor], inputs: list[Tensor],
                   writes: list[Tensor]) -> Callable[..., Tensor]:
    """Observe actual MAC inputs and writer outputs while retaining their graphs.

    Args:
        original: Bound finish method of this exclusively owned MAC connection.
        inputs: Destination for normalized residual inputs to the attention block.
        writes: Destination for the attention outputs passed to the real writer.

    Returns:
        A wrapper with identical forward behavior; a patch context restores it.
    """
    def finish(context: ConnectionContext, attention: Tensor, plan: ConnectionPlan,
               memory: MemoryModule, state: MemoryState, *, write: bool) -> Tensor:
        """Record real activations and execute the unmodified write/fusion operation.

        Args:
            context: Original real-token decoder context.
            attention: Actual attention output, before the MAC fusion gate.
            plan: Unmodified context retrieval plan.
            memory: Current memory module.
            state: Owned live writer state.
            write: Original write policy, passed through unchanged.

        Returns:
            The original MAC output, with no replacement or extra state transition.
        """
        inputs.append(context.normalized)
        writes.append(attention)
        return original(context, attention, plan, memory, state, write=write)
    return finish


def new_batch(model: TitansModel, size: int) -> StreamState:
    """Build independent source states using the existing experimental batch schedule.

    Args:
        model: Frozen decoder with trainable memory phi.
        size: Number of independent documents sharing token positions.

    Returns:
        Fresh matrices, buffers and persistent attention prefix for every row.
    """
    state = StreamState(model._owner, model._revision)
    state._memory = {int(key): memory.initial_state(batch_size=size)
                     for key, memory in model.memories.items()}
    if model.config.persistent_tokens:
        model._forward_embeddings(model.persistent.expand(size, -1, -1), state,
                                  write=False, last_only=True, return_hidden=True)
    return state


def capture_queries(original: Callable[..., ConnectionPlan], queries: list[Tensor]
                    ) -> Callable[..., ConnectionPlan]:
    """Observe context queries using each actual segment cursor without changing it.

    Args:
        original: Bound MAC prepare_block method of the exclusively owned model.
        queries: Destination for differentiable projected query blocks, in order.

    Returns:
        A wrapper that computes the same query projection from the incoming cursor
        before calling the original method. It does not assign a convolution tail,
        replace a read or alter the state. Reading the cursor for every block also
        handles a question that crosses a MAC segment boundary.
    """
    def prepare(context: ConnectionContext, memory: MemoryModule, state: MemoryState,
                *, retrieval: MemoryState | None, write: bool) -> ConnectionPlan:
        """Record the current block's queries and perform its original MAC retrieval.

        Args:
            context: Real decoder inputs at the current scheduled block.
            memory: Actual neural memory supplying its shared projection parameters.
            state: Live writer state, passed through unchanged to the original call.
            retrieval: Runtime-owned segment snapshot before this block's read.
            write: Original policy; this wrapper neither enables nor suppresses writes.

        Returns:
            The original connection plan. Non-Titans states are rejected because
            the addressing diagnostic depends on this memory's projection contract.
        """
        if not isinstance(memory, NeuralMemory) or not isinstance(retrieval, FastMemoryState):
            raise TypeError('Query addressing requires a Titans neural-memory retrieval cursor')
        query, _, _, _, _ = project_tokens(
            context.normalized, retrieval.conv_tail, memory.qkv.weight,
            memory.conv.weight, memory.conv.bias, memory.gates.weight, memory.gates.bias,
            memory.config.max_inner_learning_rate)
        queries.append(query)
        return original(context, memory, state, retrieval=retrieval, write=write)
    return prepare


def alignment_batch(model: TitansModel, documents: Tensor, questions: Tensor,
                    labels: Tensor, addresses: Sequence[FactAddress], *,
                    temperature: float = 0.1, positive_weight: float = 0.,
                    preserve_context: bool = False,
                    observations: list[dict[str, float]] | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ordinary answer loss and contrast actual context queries with writer keys.

    By default only committed matrices pass into the question; preserve_context
    instead retains the ordinary source attention, retrieval snapshot and partial
    writes. Questions remain read-only in both modes. Auxiliary
    logits are cosine similarities between the last pre-answer context query and
    keys at each person's last room token. They supervise addressing, not output
    values; they never alter inference or inject a retrieved answer into Qwen.

    Args:
        model: Frozen Qwen/MAC instance; hooks are restored before returning.
        documents: Equal committed source lengths, one independent row per example.
        questions: Teacher inputs, right-padded after their own answer sequences.
        labels: Shifted targets, with -100 at prompts and padding.
        addresses: Training-only positions and person identity for each row.
        temperature: Positive cosine-logit divisor.
        positive_weight: Nonnegative weight on 1-cosine for the matching pair.
            Unlike ranking alone, this penalizes a remaining query/key distance.
        preserve_context: Continue from an independent copy of the complete source
            state. Callers supply unpadded documents to match ordinary ingestion.
        observations: Optional destination for detached cosine and ranking metrics.

    Returns:
        Per-example answer losses, mean per-layer address losses, and counts of
        correct address choices per example. Answers are not used by the auxiliary
        loss; its selected queries causally precede all teacher answer tokens.
    """
    if temperature <= 0 or positive_weight < 0 or len(addresses) != documents.shape[0]:
        raise ValueError('A positive temperature and one address per example are required')
    for index, address in enumerate(addresses):
        first_label = int((labels[index] != -100).nonzero()[0])
        if (address.query_position != first_label or not address.positions
                or not 0 <= address.target < len(address.positions)
                or any(not 0 <= position < documents.shape[1] for position in address.positions)):
            raise ValueError('Addresses must select real source tokens and the pre-answer query')
    source = new_batch(model, documents.shape[0])
    source_tails = {layer: state.conv_tail.clone() for layer, state in source.memory.items()}
    writer_inputs = {layer: [] for layer in model.config.memory_layers}
    query_blocks = {layer: [] for layer in model.config.memory_layers}
    with ExitStack() as stack:
        for layer in model.config.memory_layers:
            connection = model.connections[str(layer)]
            stack.enter_context(patch.object(connection, 'finish', capture_finish(
                connection.finish, [], writer_inputs[layer])))
        forward_tokens(model, documents, source, last_only=True)
    if preserve_context:
        branch = source._copy()
    else:
        branch = new_batch(model, documents.shape[0])
        for layer, state in source.memory.items():
            branch.memory[layer].weights = tuple(weight.clone() for weight in state.weights)
    with ExitStack() as stack:
        for layer in model.config.memory_layers:
            connection = model.connections[str(layer)]
            stack.enter_context(patch.object(connection, 'prepare_block', capture_queries(
                connection.prepare_block, query_blocks[layer])))
        hidden = forward_tokens(model, questions, branch, write=False)
    target = labels.to(hidden.device)
    valid = target != -100
    token_loss = F.cross_entropy(model.backbone.lm_head(hidden[valid]), target[valid], reduction='none')
    losses = token_loss.new_zeros(documents.shape[0]).scatter_add(0, valid.nonzero()[:, 0], token_loss)
    losses = losses/valid.sum(dim=1)
    auxiliary = []
    correct = []
    for layer in model.config.memory_layers:
        memory = model.memories[str(layer)]
        arguments = (memory.qkv.weight, memory.conv.weight, memory.conv.bias,
                     memory.gates.weight, memory.gates.bias, memory.config.max_inner_learning_rate)
        _, keys, _, _, _ = project_tokens(torch.cat(writer_inputs[layer], 1), source_tails[layer], *arguments)
        queries = torch.cat(query_blocks[layer], 1)
        for index, address in enumerate(addresses):
            logits = keys[index, list(address.positions)] @ queries[index, address.query_position]/temperature
            expected = torch.tensor([address.target], device=logits.device)
            ranking = F.cross_entropy(logits.unsqueeze(0), expected)
            positive = logits[address.target]*temperature
            auxiliary.append(ranking+positive_weight*(1-positive))
            correct.append((logits.argmax() == address.target).to(losses.dtype))
            if observations is not None:
                other = torch.cat((logits[:address.target], logits[address.target+1:]))*temperature
                observations.append({'address_ce_loss': float(ranking.detach()),
                                     'positive_cosine': float(positive.detach()),
                                     'highest_other_cosine': float(other.detach().max()) if other.numel() else 0.})
    return (losses, torch.stack(auxiliary).reshape(-1, documents.shape[0]).mean(0),
            torch.stack(correct).reshape(-1, documents.shape[0]).sum(0))


def aligned_loss(model: TitansModel, rows: Sequence[TrainingCase],
                 cache: dict[str, FactAddress], coefficient: float,
                 positive_weight: float = 0., *,
                 preserve_context: bool = False) -> tuple[Tensor, dict[str, float]]:
    """Batch the unchanged answer objective plus an explicit addressing auxiliary.

    Args:
        model: Frozen decoder and ordinary MAC connections.
        rows: Prepared training examples with target-free inference prompts.
        cache: Caller-owned verified address metadata keyed by unique record ID.
        coefficient: Nonnegative auxiliary weight; zero preserves the answer objective.
        positive_weight: Weight on matching-pair cosine distance inside that auxiliary.
        preserve_context: Retain source attention and partial writes in the question;
            otherwise commit final chunks and pass only fast matrices as before.

    Returns:
        Differentiable total loss and detached answer/address metrics. Address
        metadata is used only for this training/diagnostic loss, never generation.
    """
    if coefficient < 0:
        raise ValueError('Auxiliary coefficient must be nonnegative')
    groups = defaultdict(list)
    for row in rows:
        if row['id'] not in cache:
            cache[row['id']] = fact_address(row, model.tokenizer)
        document = row['document_ids'] if preserve_context else committed_document(model, row['document_ids'])
        groups[document.shape[1]].append((row, document))
    answers, addresses, matches = [], [], []
    observations: list[dict[str, float]] = []
    for group in groups.values():
        length = max(row['qa_input_ids'].shape[1] for row, _ in group)
        documents = torch.cat([document for _, document in group])
        questions = torch.cat([F.pad(row['qa_input_ids'], (0, length-row['qa_input_ids'].shape[1]),
                                     value=model.tokenizer.pad_token_id) for row, _ in group])
        labels = torch.cat([F.pad(row['qa_labels'], (0, length-row['qa_labels'].shape[1]), value=-100)
                            for row, _ in group])
        answer, address, match = alignment_batch(model, documents, questions, labels,
                                                [cache[row['id']] for row, _ in group],
                                                positive_weight=positive_weight, observations=observations,
                                                preserve_context=preserve_context)
        answers.append(answer.sum())
        addresses.append(address.sum())
        matches.append(match.sum())
    answer = torch.stack(answers).sum()/len(rows)
    address = torch.stack(addresses).sum()/len(rows)
    match = torch.stack(matches).sum()/(len(rows)*len(model.config.memory_layers))
    metrics = {'answer_loss': float(answer.detach()), 'address_loss': float(address.detach()),
               'address_accuracy': float(match.detach())}
    metrics.update({key: sum(row[key] for row in observations)/len(observations) for key in observations[0]})
    return answer+coefficient*address, metrics


@torch.no_grad()
def evaluate_addresses(model: TitansModel, rows: Sequence[TrainingCase],
                       cache: dict[str, FactAddress]) -> dict[str, float | int]:
    """Measure question-to-person addressing on sources with multiple named people.

    Args:
        model: Frozen-Qwen MAC checkpoint in evaluation mode.
        rows: Development records used only for measurement, never parameter updates.
        cache: Owned verified metadata, shared across repeated diagnostic checks.

    Returns:
        Mean address accuracy/loss, eligible example count and uniform-choice
        baseline. This is a projection diagnostic, not generated-answer accuracy.
    """
    selected = []
    for row in rows:
        if row['id'] not in cache:
            cache[row['id']] = fact_address(row, model.tokenizer)
        if len(cache[row['id']].positions) > 1:
            selected.append(row)
    totals = {'address_loss': 0., 'address_accuracy': 0., 'positive_cosine': 0.,
              'highest_other_cosine': 0.}
    for start in range(0, len(selected), 4):
        batch = selected[start:start+4]
        _, metrics = aligned_loss(model, batch, cache, 0.)
        for key in totals:
            totals[key] += metrics[key]*len(batch)
    return {**{key: value/len(selected) for key, value in totals.items()}, 'n': len(selected),
            'uniform_accuracy': sum(1/len(cache[row['id']].positions) for row in selected)/len(selected)}
