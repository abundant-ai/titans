# Pretokenized QA post-training

`fit` accepts an iterable of `PostTrainingBlock` records. Each block contains
ordered `Observe(token_ids, document_end=True)` and
`AnswerTokens(input_ids, next_token_labels)` events. All tensors are int64
`[1, T]`. The block's total forwarded length is at most 4,096.

```python
from pathlib import Path
from titans import (
    Document, Question, TrainingEpisode, TrainingQuestion, TrainingConfig,
    TitansModel, posttraining_blocks,
)

model = TitansModel.from_scratch(device="cuda")
episodes = [TrainingEpisode("stream", (Document("a", "Alice lives in Paris."),),
                            (TrainingQuestion(1, Question("q", "Where does Alice live?"), "Paris"),))]
# Run this preprocessing once, before the training loop. Persist the resulting
# records with the corpus when preparing a larger offline dataset.
blocks = list(posttraining_blocks(episodes, model.tokenizer))
result = model.fit(blocks, TrainingConfig(Path("checkpoints/qa"), 100_000,
                                         objective="document_qa", freeze_backbone=True))
```

`posttraining_blocks` stamps each block with its tokenizer fingerprint. `fit`
rejects mismatched fingerprints. Explicit tensor callers can omit the fingerprint
when they own tokenization. For independent QA stories, pass
`starts_new_stream=True` on the first block of each story. This initializes
fresh attention caches, fast weights, momentum and pending writes. Later blocks
of the same story carry that state. The shared optimizer continues across stories.

`prepare_answer(tokenizer, question, answer)` creates one QA event.
`pack_posttraining(events)` splits documents and packs whole QA events.

## Formatting and causal labels

New models use the pinned Qwen2.5-1.5B-Instruct tokenizer and its native chat
template. Every QA includes the explicit system message `You are a helpful assistant.`
The question is a user message and the answer is an assistant message.
There is no `Answer:` prefix. Raw documents end with `<|endoftext|>`;
assistant answers end with `<|im_end|>`.

Generation spans mark only assistant content and its closing token. The formatter
checks that those span annotations emit exactly the same tokens as the native
template and that the inference prompt matches the training prefix.

`input_ids = tokens[:-1]`; labels are `tokens[1:]`, with all unscored targets
replaced by `-100`. Thus the final assistant-header token predicts the first
answer token. The first answer token is a label before it enters memory.
Trailing template whitespace is unscored. Direct document, question and header
loss is zero, but their computation graph remains available to the answer loss.

## Training and memory ownership

The standard path runs in FP32 with autocast and TF32 disabled. It sums answer
cross-entropies and divides by the total scored-token count in the block. A
custom `Objective` receives only selected logits/targets and retains its own
normalization weight. Then one backward pass and one AdamW step update the
selected shared parameters. Global gradients are clipped to norm 1 with a
reduction that avoids overflowing finite FP32 values.

New models default to `compile_kernels=False`. Liger's SwiGLU and fused
cross-entropy remain available through `use_liger=True`. Compilation is a
separate opt-in: the larger model's 4,096-token H100 check found a loss and
gradient disagreement with native PyTorch. Clipping reduced the gradient
difference but did not make that comparison pass.

Each document advances the continuing memory. Each QA gets a differentiable copy
of that memory. Questions and teacher answers may write to that copy, which is
discarded. All QA losses in a block are accumulated before backward. There is no
optimizer step in a block without targets, including no weight decay.

After a block, detach document memory and carry its values, momentum, pending
writes, convolution history and method-owned context. Before the next block,
clear ordinary attention KV and refresh the learned persistent prefix.
Connections retain their own context according to the execution protocol.
Titans still uses 512-token MAC segments and 16-token writes.

`sequence_length`, `tokens_per_step`, `prefill_chunk_size`, `max_grad_norm`, and
`episode_memory` remain parseable for compatibility but do not override these
fixed QA rules. Raw `document_qa` episodes are preprocessed before training, up
to the requested token budget, and use the same continuous document stream.
New Qwen-formatted models also use this QA path for the default `mixed` setting.
Explicit `language_modeling` retains its legacy trainer; `pretrain` is the
recommended continuous language-model interface.

A QA event must fit entirely within one block. Packing may produce short blocks
to preserve that boundary. Documents may span blocks. When the remaining token
budget cannot fit a QA, stop before it. Previously processed observations remain
in the final stream. A later QA can read old memory values, but cannot send
gradients through a previous block's writes.

## Explicit update rules

With `update=`, no AdamW optimizer is constructed. Each complete QA invokes the
custom rule once. As in `learn`, its objective receives pre-question memory,
and the teacher-forced branch is read-only. The rule can replace declared W
tensors and update selected shared parameters. Only explicit W replacements
are committed; teacher tokens never become document history. Each update
detaches the continuing graph. This path reports mean normalized loss per QA.

## Checkpoints and parameter counts

Format 5 checkpoints save tokenizer semantics, prompt format, chat template,
document separator, stop IDs, vocabulary capacity and unique parameter counts.
Loads verify the fingerprint and counts. Formats 1–4 retain historical prompting
and their original architecture/tokenizer. New Qwen token IDs must not be fed to
an old 32K checkpoint.

The default 24-layer, 1,536-wide scratch decoder plus Titans has
**1,225,139,784 parameters**: decoder blocks/final norm 679,552,512; input
embeddings 233,373,696; output head 233,373,696; neural memory 78,833,736
(3,284,739 in each of 24 blocks); persistent prefix 6,144. The counts include each
memory's fixed starting matrices (131,072 per block), which are stored but not trained. MAC adds no further registered parameters. Counts
exclude live memory copies, caches and optimizer buffers. `parameter_counts()`
reports actual counts for custom configurations, counting tied weights once.

CPU tests cover masking, write gradients, branch isolation, normalization,
clipping, independent recurrent memory and checkpoint compatibility. The manual
`checks/modal_posttraining.py` H100 job uses 4,096 real tokens and runs no
optimizer steps. It is outside CI; its report distinguishes raw/clipped gradient
parity and records compilation time separately from uncompiled measurements.
