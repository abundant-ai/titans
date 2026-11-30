"""Public data contracts for document streams and post-training."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from torch import Tensor

if TYPE_CHECKING:
    from titans.runtime.state import StreamState


@dataclass(frozen=True)
class Document:
    """One document; arrival order, including repeated IDs, defines stream order."""

    document_id: str
    text: str


@dataclass(frozen=True)
class Question:
    """A question about the documents seen so far."""

    question_id: str
    text: str


@dataclass(frozen=True)
class TrainingQuestion:
    """A question scheduled after the first ``after_documents`` documents.

    With ``after_documents=k``, the trainer has read ``episode.documents[:k]``
    in the supplied order. For documents ``(d1, d2)``, use 0 to ask before
    either document, 1 to ask after d1, or 2 to ask after both. The question
    can refer to any fact in the documents seen so far.

    In standard QA training, each question at the same count gets its own
    copy of the document stream state. Its prompt and answer stay on that copy.
    """

    after_documents: int
    question: Question
    target_answer: str


@dataclass(frozen=True)
class TrainingEpisode:
    """Ordered documents and questions with episode-local checkpoint counts.

    QA preprocessing carries document memory across episodes; teacher tokens
    remain on disposable branches. Legacy language-model training still uses
    TrainingConfig.episode_memory to select fresh or carried state.
    """

    episode_id: str
    documents: tuple[Document, ...]
    questions: tuple[TrainingQuestion, ...] = ()


@dataclass(frozen=True)
class Observe:
    """Pretokenized document piece [1, tokens]; only its final piece ends a document."""

    token_ids: Tensor
    document_end: bool = True


@dataclass(frozen=True)
class AnswerTokens:
    """One atomic QA branch with aligned next-token labels (-100 means unscored)."""

    input_ids: Tensor
    next_token_labels: Tensor


@dataclass(frozen=True)
class PostTrainingBlock:
    """At most 4096 forwarded tokens from one continuing document stream.

    Tokenizer fingerprints are attached by offline preparation. Explicitly
    constructed tensors may omit one when the caller owns tokenization. Set
    starts_new_stream on the first block of an independent story to reset both
    attention history and fast memory while keeping shared training weights.
    """

    events: tuple[Observe | AnswerTokens, ...]
    tokenizer_fingerprint: str | None = None
    starts_new_stream: bool = field(default=False, kw_only=True)


@dataclass(frozen=True)
class RuntimeConfig:
    """Fixed backbone execution settings, independent of the memory algorithm.

    memory_layers=None selects the backbone's default when the model is built: every
    decoder block for the scratch decoder, as in the Titans paper, and block zero for
    pretrained Qwen. The model stores the resolved tuple, so checkpoints are explicit.
    mac_read_history="cursor" lets each MAC segment's retrieval reads continue the
    preceding segment's read-side convolution history. "live" restores the earlier
    behavior, where a new segment inherited the write path's history.
    """

    memory_layers: tuple[int, ...] | None = None
    attention_window: int = 512
    persistent_tokens: int = 4
    compile_kernels: bool = False
    prefill_chunk_size: int = 256
    inference_backend: Literal["auto", "torch"] = "torch"
    attention_backend: Literal["sdpa", "auto"] = "sdpa"
    use_liger: bool = False
    cuda_graphs: bool = field(default=False, repr=False, compare=False)  # Legacy constructor slot; ignored.
    mac_segment_length: int = field(default=512, kw_only=True)
    mac_read_history: Literal["cursor", "live"] = field(default="cursor", kw_only=True)

    def __post_init__(self) -> None:
        """Reject invalid runtime settings before allocating the backbone adapter."""
        if min(self.mac_segment_length, self.attention_window, self.prefill_chunk_size) < 1:
            raise ValueError("MAC segment length, attention window and prefill size must be positive")
        if self.persistent_tokens < 0:
            raise ValueError("persistent_tokens must be nonnegative")
        if self.memory_layers is not None:
            if not self.memory_layers or min(self.memory_layers) < 0:
                raise ValueError("At least one nonnegative memory layer is required")
            if len(set(self.memory_layers)) != len(self.memory_layers):
                raise ValueError("memory_layers must contain unique indices")
        if self.mac_read_history not in ("cursor", "live"):
            raise ValueError("mac_read_history must be cursor or live")
        if self.inference_backend not in ("auto", "torch"):
            raise ValueError("Inference runs locally. Use inference_backend='torch' or 'auto'.")
        if self.attention_backend not in ("sdpa", "auto"):
            raise ValueError("Titans uses PyTorch SDPA. Set attention_backend to 'sdpa' or 'auto'.")


@dataclass(frozen=True)
class TrainingConfig:
    """Training budget and optimization settings.

    Standard QA training uses continuous document memory, FP32 execution and
    one normalized optimizer step per block of at most 4096 forwarded tokens.
    sequence_length, tokens_per_step, episode_memory and max_grad_norm are
    retained for legacy language-model training, not the standard QA schedule.

    In that legacy path, episode_memory="reset" starts independent memory at
    every episode; "carry" continues document state within one fit call with
    detached history between episodes. Question counts stay episode-local.

    freeze_backbone=None selects joint training for scratch Llama and memory-only
    training for Qwen. An explicit boolean overrides that training selection.

    ``max_tokens`` counts document, question and target tokens actually forwarded;
    persistent prefix tokens are excluded. In the legacy path only,
    ``sequence_length`` bounds each autograd unroll. Optimizer steps occur at
    unroll boundaries after at least ``tokens_per_step`` forwarded tokens, or
    at the end of the data/budget.
    """

    output_dir: Path
    max_tokens: int
    sequence_length: int = 2048
    tokens_per_step: int = 8192
    learning_rate: float = 1e-4
    objective: Literal["language_modeling", "document_qa", "mixed"] = "mixed"
    freeze_backbone: bool | None = None
    seed: int = 0
    max_grad_norm: float = 1.0
    activation_checkpointing: bool = True
    episode_memory: Literal["reset", "carry"] = field(default="reset", kw_only=True)

    def __post_init__(self) -> None:
        """Validate the finite token budget and optimizer controls."""
        if min(self.max_tokens, self.sequence_length, self.tokens_per_step) < 1:
            raise ValueError("Token budgets and sequence_length must be positive")
        if any(not math.isfinite(value) or value <= 0
               for value in (self.learning_rate, self.max_grad_norm)):
            raise ValueError("learning_rate and max_grad_norm must be positive")
        if self.episode_memory not in ("reset", "carry"):
            raise ValueError("episode_memory must be 'reset' or 'carry'")
        if self.objective not in ("language_modeling", "document_qa", "mixed"):
            raise ValueError("Unknown training objective")


@dataclass(frozen=True)
class TrainingResult:
    """Measurements for one fit call and an optional continuing stream.

    Default AdamW training averages loss using Objective weights. Standard QA
    always returns final_state; legacy training returns it in "carry" mode.
    Custom-update training reports the mean normalized checkpoint loss and
    always returns final_state.
    Active W lives in that state and is not saved in the model checkpoint.
    """

    checkpoint_path: Path
    tokens_processed: int
    optimizer_steps: int
    mean_loss: float | None
    elapsed_seconds: float
    stop_reason: Literal["token_budget", "data_exhausted"]
    final_state: "StreamState | None" = None


@dataclass(frozen=True)
class AnswerConfig:
    """Decoding controls; temporary memory writes are always discarded."""

    max_new_tokens: int = 128
    temperature: float = 0.0
    memory_policy: Literal["read_only", "temporary"] = "temporary"
    seed: int = 0

    def __post_init__(self) -> None:
        """Reject invalid decoding lengths, temperatures and memory policies."""
        if self.max_new_tokens < 1 or self.temperature < 0:
            raise ValueError("max_new_tokens must be positive and temperature nonnegative")
        if self.memory_policy not in ("read_only", "temporary"):
            raise ValueError("Unknown memory policy")


@dataclass(frozen=True)
class Answer:
    """Generated response; abstained means the model emitted ``[unknown]``."""

    question_id: str
    text: str
    abstained: bool
    generated_tokens: int
    stopped_by_limit: bool


@dataclass(frozen=True)
class LearningResult:
    """One explicit feedback update; teacher tokens are accounted but not committed."""

    loss: float
    tokens_processed: int
    shared_changed: bool
    memory_tensors_changed: int
