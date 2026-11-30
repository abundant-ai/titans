# Qwen memory retrieval investigation, November 28

Status: completed evaluation. The repaired checkpoint passes controlled
memory-use and 2,048-token retention tests and benefits from memory on unseen
0K–4K QA1 stories. Accuracy at 16K and 64K remains weak. All accelerator runs used
one H100 at a time. The candidate still makes person/location mistakes, including
when facts are nearby.

Writing changes the small memory network's fast weights while a document is
ingested. Reading evaluates that network and passes its output into Qwen.
These are separate operations. The experiment below discards every document
attention cache before asking a question; it preserves only the fast matrices.
Questions and generated answers are read-only. No document tokens, convolution
history, momentum or pending writes are copied into the question branch.

## What the interventions established

The original training setup gave most short questions access to their answer
through ordinary attention: 293 of 300 QA1 short questions finished in the first
MAC segment. Success on those stories did not require retrieving stored facts.

Forcing questions to depend on memory did not immediately solve the problem.
A layer-21 memory with frozen Qwen scored 1/10 on the original short development
set. Training that layer's attention as well scored 2/10. Changing the writer
and using the existing additive connection improved controlled three-person
stories, but those early candidates still failed the real development stories.

The current candidate combines memory-dependent questions, contextual input
writes through the existing residual connection, and adaptation of decoder
blocks 20–22 around memory at layer 21. Its query and key projections began
aligned, with an identity causal convolution. The memory retains the paper MLP
write/read rule. This is a pretrained-model adaptation; it is not the paper's
MAC connection or its joint pretraining regime. These changes were cumulative,
so the final improvement cannot be assigned to one change alone.

The larger training stage used 4,450 QA1 short stories. Its 60 development story
groups were excluded from training, as were the existing benchmark groups.
The final checkpoint, rather than the highest intermediate score, was evaluated.

| Condition | Correct |
| --- | ---: |
| Short development, only document fast weights retained | 41/60 |
| Same questions with initial empty memory | 4/60 |
| Same development cases with ordinary document attention | 38/60 |
| Three-person association questions, recent facts | 48/72 |
| Same association questions after 2,048 filler tokens | 11/72 |

A predictor that only sees each question and always gives the same answer to it
could get at most 17/60 on this development set. Thus the 41/60 result requires
information from the source. The association cases query all three people in
each story; half the stories include a later move. They expose a substantial
retention failure even after the decoder has learned to use memory.
Here, retention means recovering the answer after intervening text. These
generation tests alone do not establish whether the information was erased or
became too difficult for the decoder to retrieve.

On the previously used 30 QA1 benchmark presentations at 0K, 2K and 4K, the
candidate scored 19/30 with only fast weights retained and 3/30 with empty
memory. Ordinary inference scored 19/30 with writes and 10/30 without writes.
Six of twelve cases with a supporting fact more than 512 tokens away were
correct. This slice has been used repeatedly for diagnosis and is not an
untouched final test. A separate set of source IDs remains reserved.

Subtracting the initial memory's read reduced short development accuracy to
39/60. Disabling question writes in ordinary inference scored 24/60, but that
condition also leaves partial document write chunks uncommitted. Neither
intervention is adopted as a fix. The memory-only experiment explicitly pads
the document with at most 15 separator tokens before copying committed weights.

## Longer-context training

The next stage used the same 4,450 short training stories and 1,200 paired
longer contexts. It freezes the document encoder through layer 21, trains the
memory parameters and decoder block 22, and accumulates two short and two long
episodes per update. Exact cached encoder activations avoid repeated document
encoding. Gradients still pass through every document memory update and Qwen's
answer loss. Differential tests compare the cached and full losses and gradients
on both supported decoder families. Fourteen focused tests pass, including
the controlled writer's parity with normal memory updates.

After the fixed 1,000 updates, short memory-only development was 46/60, versus
9/60 with empty memory. Longer-context development was 18/30, versus 4/30 with
empty memory. The function took 2,395.7 seconds, including feature caching,
training and its final development evaluation.

The controlled association results were unchanged: 48/72 with recent facts and
11/72 after 2,048 filler tokens. This stage has not fixed the controlled distant
retrieval failure. On the same 30 longer benchmark development contexts, the
preceding checkpoint scored 13/30 with only fast weights and 12/30 in ordinary
inference. The new checkpoint scored 18/30 in both conditions. With writes off,
ordinary inference scored 4/30 for both models.

## Which later writes cause damage?

The paired diagnostic first commits the factual prefix, then processes identical
cached encoder features for 2,048 filler tokens. It changes one term of the later
write rule and generates the answers with Qwen. Scores below use normalized
whole-answer exact match on 72 questions.

| Later writes in the newer checkpoint | Correct |
| --- | ---: |
| Normal updates | 11/72 |
| Disabled after the factual prefix | 48/72 |
| Forgetting term disabled | 11/72 |
| Momentum term disabled | 11/72 |
| Learning-rate gate multiplied by 0.1 | 15/72 |
| Learning-rate gate multiplied by 0.01 | 31/72 |

Subsequent learning updates are interfering with retrieval. Removing explicit
forgetting does not address this failure. The interventions use the known
synthetic fact boundary and are not deployable inference policies.

The 1,200 longer training records had a median supporting-fact distance of 421
tokens and a maximum of 1,706; only 173 exceeded 1,024. None trained recovery at
the 2,048-token distance of the controlled failure.

## Distance curriculum

The next run places real short training stories before unrelated book text from
the training split. Its 600 distant contexts include repetitions of 32-token,
128-token and full book excerpts. Thirty separate development cases use 64-token,
256-token and full excerpts. The clock-and-rain diagnostic filler is excluded.
Training progresses through 256, 512, 1,024 and 2,048 intervening tokens, while
mixing in the 4,450 short stories. Blocks 20–22 adapt together with memory. The
existing inner learning-rate cap is reduced from 0.01 to 0.001 for all writes.
The cap change is evaluated before training, and intermediate checkpoints are
saved every 250 updates. The fixed final checkpoint is used for verification.

Before training with the smaller cap, scores were 41/60 on short development and
8/30 on the distant development set with varied repetition. At update 250, they
were 48/60 and 16/30. Training had reached the 512-token stage; distant
development still used the full 2,048-token suffix.
At update 500, the scores were 51/60 and 21/30, with training at 1,024 tokens.
At update 750, they were 47/60 and 24/30, with training at 2,048 tokens.
The final update 1,000 scored 49/60 and 24/30; empty memory scored 10/60 and 4/30.
On the ordinary longer development contexts, the final checkpoint scored 22/30.
The unchanged association probe scored 47/72 with recent facts and 46/72 after
2,048 filler tokens, compared with 48/72 and 11/72 before this stage. Thus the
distance penalty nearly disappears on this probe, while entity/location mistakes
remain even with recent facts. This stage took 1,644.4 seconds, including
intermediate evaluation and checkpointing but excluding the final evaluations.
Reserved-case results are reported below.

Final verification also encodes the filler once in a fresh context and reuses
those exact features for every story. Only fast matrices cross the fact/filler
boundary. This blocks a separate route in which the document encoder might
carry the facts into later filler representations.

| Fact-independent filler test | Before curriculum | Final checkpoint |
| --- | ---: | ---: |
| Committed facts only | 48/72 | 47/72 |
| Facts followed by 2,048 filler tokens | 11/72 | 45/72 |
| Filler only, no facts | 11/72 | 12/72 |

These results establish recovery from the fast matrices after later writes.
Of the 47 answers correct before filler, 44 remain correct afterward; three are
lost and one previously wrong answer becomes correct. The preceding checkpoint
preserved only six of its 48 initially correct answers under the same test.
For the ordinary longer development cases, the reloaded final model scored
21/30 through normal inference, versus 3/30 with document writes disabled.
Its memory-only score was 22/30. The separate controlled-writer test, which pads
the factual prefix before filler, scored 44/72 with normal writes and 47/72 with
later writes disabled. Its boundary differs from the original 46/72 probe;
the scores are not interchangeable.

An initial curriculum run was cancelled after 150 observed updates to broaden
the distractor repetition lengths. No checkpoint from that partial run is used.

## Saved-model verification

The final checkpoint was reloaded before the paired retention controls and
reserved evaluation. On 12 ordinary longer development cases, the public
`ingest()` and `answer()` methods produced the same decoded answers as the
diagnostic path in all 12 cases; eight were correct. Token round trips were
checked before generation. The public path uses its saved 256-token prefill
size, while the diagnostic path forwards larger blocks.

The reserved set was prepared before the final training stage and stayed unused
until the checkpoint passed the development and controlled retention checks.
It contains source indices 80–99, selected in advance and excluded from training
by story-prefix group. Presentations at different lengths reuse source stories;
they are not independent samples. The evaluation uses 20 cases each at 0K, 2K
and 4K, the first ten at 16K and the first five at 64K.

| Reserved QA1 length | Ordinary inference | All writes off | Only stored matrices | Empty memory |
| --- | ---: | ---: | ---: | ---: |
| 0K | 16/20 | 7/20 | 16/20 | 3/20 |
| 2K | 10/20 | 4/20 | 9/20 | 3/20 |
| 4K | 11/20 | 2/20 | 9/20 | 3/20 |
| 16K | 3/10 | 2/10 | 3/10 | 1/10 |
| 64K | 1/5 | 0/5 | 1/5 | 0/5 |

The empty-memory condition also removes document attention, convolution history,
momentum and pending writes. The all-writes-off condition keeps ordinary document
attention. Their baselines therefore answer different questions. Question writes
are enabled on a disposable branch in ordinary inference; with those writes
disabled, scores were 8/20, 10/20, 11/20, 3/10 and 1/5. In particular, a read-only
question cannot commit the incomplete final document write chunk. This is not
the same condition as the explicitly padded, committed-matrices-only probe.

The results show that Qwen now uses information stored in its neural memory.
They do not establish reliable long-context QA: the 16K and 64K samples are small
and mostly wrong. Training used QA1 and gaps up to 2,048 tokens. QA2–QA5 and the
literal MAC connection are not validated by this repaired checkpoint. No further
training or checkpoint selection used the reserved results.

Fourteen focused CPU tests passed, covering branch isolation and gradients,
batched execution, cached/full source execution, truncated/full decoder gradients
and controlled/ordinary writer parity. Ruff passes for the changed experiment
code. The repository's full regression suite was not rerun in this continuation;
production library source was unchanged.

## Artifacts

- [Measurements and run records](../validation/memory_read_investigation.json)
- [Completed short-story training](https://modal.com/apps/abundant-ai/testing/ap-N6c2ZWAvhL44niTZPbA3y2)
- [Readout and retention controls](https://modal.com/apps/abundant-ai/testing/ap-eap2mwKBqDSsKllebtLPw7)
- [Longer-context training](https://modal.com/apps/abundant-ai/testing/ap-Z09J92Sf8yEGj5JuBycK3h)
- [Write-rule comparison](https://modal.com/apps/abundant-ai/testing/ap-KW9qCPjsO0P69OzmmbJDvy)
- [Distance curriculum](https://modal.com/apps/abundant-ai/testing/ap-76NS3rLSmyiFKlmNjj5vYn)
- [Final retention verification](https://modal.com/apps/abundant-ai/testing/ap-qwfAazU4U56x64tjXY3S9c)
- [Reserved-case evaluation](https://modal.com/apps/abundant-ai/testing/ap-LTHKWLOwUpgeCF4zmPITlO)

The final curriculum candidate is stored at
`memory-far-curriculum-20261128-v2/checkpoint` in the `titans-babilong-runs` Modal
volume, environment `testing`. The experimental training and evaluation code
lives under
`/Users/eric/Desktop/swe-marathon-2/local/tasks/swe-m2-ai-research/titans-training`.
Production library behavior has not been changed by this continuation.

The checkpoint includes the adapted Qwen weights, tokenizer, memory parameters,
residual connection selection and the 0.001 inner learning-rate cap. It loads
with `TitansModel.load_pretrained(path, device="cuda")`; no experiment-specific
connection class or inference classifier is needed. Decoder weights remain fixed
during inference. Document ingestion updates only the stream's memory state.

Download the complete checkpoint with:

```sh
modal volume get -e testing titans-babilong-runs \
  memory-far-curriculum-20261128-v2/checkpoint ./memory-far-checkpoint
```

The final training stage is reproducible from its saved source checkpoint. Run
this command from the experimental task directory, with no other H100 job active:

```sh
modal run -e testing --detach scripts/run_memory_read_diagnosis.py::retain \
  --name UNIQUE_NEW_RUN_NAME --source memory-context-retention-20261128 \
  --steps 1000 --adapt-encoder --far --max-inner-rate 0.001
```

Training and reported evaluation use FP32 with TF32 disabled. The relevant source
is `common/titans_task/memory_cached_training.py`; data construction is in
`scripts/prepare_memory_far.py`. The prepared split files and complete predictions
are preserved in the experiment directory and Modal volume.
