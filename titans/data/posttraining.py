"""Offline QA tokenization and packing, independent of memory algorithms."""

from collections.abc import Iterable, Iterator

import torch
from transformers import PreTrainedTokenizerBase

from titans.core.types import AnswerTokens, Document, Observe, PostTrainingBlock, TrainingEpisode
from titans.data.chat import (
    PromptFormat,
    answer_tokens,
    default_format,
    document_separator,
    tokenizer_fingerprint,
)

BLOCK_SIZE = 4096
IGNORE_INDEX = -100


def document_tokens(tokenizer: PreTrainedTokenizerBase, document: Document,
                    prompt_format: PromptFormat) -> list[int]:
    """Encode one document using its checkpoint's document format.

    Args:
        tokenizer: Model tokenizer.
        document: Raw document and its legacy display identifier.
        prompt_format: Checkpoint formatting version.

    Returns:
        Document IDs including an explicit boundary.
    """
    if prompt_format == "legacy":
        return tokenizer.encode(f"\nDocument {document.document_id}:\n{document.text}\n",
                                add_special_tokens=False)
    return tokenizer.encode(document.text, add_special_tokens=False) + [document_separator(tokenizer)]


def prepare_answer(tokenizer: PreTrainedTokenizerBase, question: str, answer: str, *,
                   prompt_format: PromptFormat | None = None) -> AnswerTokens:
    """Construct CPU int64 QA tensors, supervising only assistant content and end.

    Args:
        tokenizer: Saved model tokenizer and chat template.
        question: User content without role headers.
        answer: Teacher answer without an added answer prefix.
        prompt_format: Explicit legacy override, otherwise infer the native format.

    Returns:
        One atomic branch with [1, T] input IDs and shifted, masked target IDs.
    """
    ids, mask = answer_tokens(tokenizer, question, answer,
                              prompt_format or default_format(tokenizer))
    tokens = torch.tensor([ids], dtype=torch.long)
    targets = tokens[:, 1:].clone()
    targets[~torch.tensor([mask[1:]], dtype=torch.bool)] = IGNORE_INDEX
    return AnswerTokens(tokens[:, :-1].clone(), targets)


def pack_posttraining(events: Iterable[Observe | AnswerTokens], *,
                      fingerprint: str | None = None) -> Iterator[PostTrainingBlock]:
    """Pack document pieces and atomic QA branches into fixed-budget blocks.

    Args:
        events: Pretokenized events in arrival order; documents can exceed a block.
        fingerprint: Optional tokenizer identity copied to every produced block.

    Yields:
        Nonempty blocks of at most 4096 forwarded tokens. No QA is truncated.

    Raises:
        ValueError: An event is empty, has multiple instances, or QA exceeds the limit.
    """
    pending: list[Observe | AnswerTokens] = []
    size = 0
    for event in events:
        ids = event.token_ids if isinstance(event, Observe) else event.input_ids
        if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
            raise ValueError("Post-training requires nonempty [1, T] token tensors")
        length = ids.shape[1]
        if isinstance(event, AnswerTokens):
            if length > BLOCK_SIZE:
                raise ValueError("A complete QA event must fit within 4096 forwarded tokens")
            if size + length > BLOCK_SIZE:
                yield PostTrainingBlock(tuple(pending), fingerprint)
                pending, size = [], 0
            pending.append(event)
            size += length
        else:
            offset = 0
            while offset < length:
                count = min(BLOCK_SIZE - size, length - offset)
                pending.append(Observe(ids[:, offset:offset + count].clone(),
                                       event.document_end and offset + count == length))
                offset += count
                size += count
                if size == BLOCK_SIZE:
                    yield PostTrainingBlock(tuple(pending), fingerprint)
                    pending, size = [], 0
        if size == BLOCK_SIZE:
            yield PostTrainingBlock(tuple(pending), fingerprint)
            pending, size = [], 0
    if pending:
        yield PostTrainingBlock(tuple(pending), fingerprint)


def posttraining_blocks(episodes: Iterable[TrainingEpisode], tokenizer: PreTrainedTokenizerBase,
                        *, prompt_format: PromptFormat | None = None
                        ) -> Iterator[PostTrainingBlock]:
    """Prepare one continuous document stream from raw QA episodes offline.

    Args:
        episodes: Ordered documents and QA checkpoints; episode boundaries do not reset memory.
        tokenizer: Tokenizer used by the eventual model.
        prompt_format: Historical formatting override for an existing checkpoint.

    Yields:
        Packed CPU tensors with a tokenizer fingerprint, ready for fit without tokenization.

    Raises:
        ValueError: A question references a nonexistent document checkpoint.
    """
    version = prompt_format or default_format(tokenizer)

    def events() -> Iterator[Observe | AnswerTokens]:
        """Yield pretokenized observations and QA in their original causal order."""
        for episode in episodes:
            if any(not 0 <= item.after_documents <= len(episode.documents)
                   for item in episode.questions):
                raise ValueError("after_documents must reference a document checkpoint")
            for index in range(len(episode.documents) + 1):
                for item in episode.questions:
                    if item.after_documents == index:
                        yield prepare_answer(tokenizer, item.question.text, item.target_answer,
                                             prompt_format=version)
                if index < len(episode.documents):
                    ids = document_tokens(tokenizer, episode.documents[index], version)
                    if ids:
                        yield Observe(torch.tensor([ids], dtype=torch.long))

    yield from pack_posttraining(events(), fingerprint=tokenizer_fingerprint(tokenizer))
