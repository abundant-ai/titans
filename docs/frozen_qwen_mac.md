# Frozen-Qwen MAC investigation

Status: the frozen-Qwen MAC model now demonstrably uses its stored memory. The
repaired checkpoint passes native save/reload and public-decoder parity. Swapping
memory makes all 72 controlled answers follow the donor facts. The balanced
ordinary-inference rerun uses the same 18 QA1 stories at every length and scores
18/18 at 0K, 16/18 at 2K, 12/18 at 4K, 14/18 at 16K and 9/18 at 64K. Memory
reads and writes stay enabled through each document and answer, with no extra
prequestion reset. Every original Qwen tensor remains unchanged, and all GPU
jobs ran sequentially on one H100.

The fixes address mismatched write/read vectors, question-format sensitivity,
excessive forgetting and a reproduced FP32 backward overflow during longer
training. The fixed final checkpoint completed all 600 planned curriculum updates.
QA accuracy remains imperfect, ordinary inference can trail isolated memory
recall, and the implementation retains the paper differences documented below.
The balanced rerun has 90 presentations of 18 story groups; this remains a small
QA1 subset. This establishes useful memory recall in the tested frozen-Qwen MAC
setup, with explicit limits on generalization and paper equivalence. The older
additive-memory checkpoint with adapted Qwen blocks is not used here.

## Fixed requirements

- Load original Qwen2.5-1.5B-Instruct. Exclude every decoder parameter from the
  optimizer and compare complete decoder tensor hashes before and after training.
- Retain MAC's segment-start memory retrieval into attention, writes driven by
  the attention output, and multiplicative post-write memory fusion.
- Use one H100 at a time. Independent placement conditions execute sequentially
  inside one GPU function, with fresh phi and optimizer state.
- Compare both the number and placement of MAC layers. Use identical data order,
  optimization settings and per-layer initialization rules across conditions.
- Establish finite numerical correctness of writes, outer gradients, causal
  ordering, multiple-layer execution and independent memory branches. These
  checks alone do not prove useful learned retrieval.
- Demonstrate memory-dependent generation with source attention removed,
  empty/swapped-memory controls, held-out facts and later distracting writes.
  Report ordinary inference too. Do not select checkpoints on final test results.

The initial study uses the existing `PretrainedMACConnection`: its multiplicative
gate is centered at one. This is a documented Qwen adaptation of MAC, not the
additive connection. The original SiLU gate and other paper differences must be
kept explicit when interpreting results.

## Initial experiment

Placement conditions are `[0]`, `[14]`, `[21]`, `[14, 21]` and `[7, 14, 21, 27]`.
Each receives 600 optimizer steps, four independent short QA1 examples per step,
AdamW at 0.0003, and an inner learning-rate cap of 0.001. Memory width is 128,
hidden width 512, write chunks 16 and MAC segments 512. The persistent prefix is
frozen. Memory projections, convolution, update gates, readout and initial fast
matrices are initialized afresh and trained as phi.

Every training question starts with fresh attention and retrieval state and
inherits only committed fast matrices. Questions do not write. The 4,450 training
and 60 development records use the existing disjoint story-group split. These
development cases have been used before and are not an untouched test set.

```sh
modal run -e testing --detach checks/modal_frozen_mac.py \
  --name frozen-mac-layers-20261128 --steps 600
```

## Questions being tested

1. Does increasing MAC coverage provide enough opportunities for fixed Qwen to
   interpret the retrieved vectors? Single placements distinguish depth from count.
2. Do MAC writes and reads use sufficiently compatible representations? The
   writer receives attention outputs, while context queries receive normalized
   residual inputs. Their distributions must be measured at each placement.
3. Does the shared readout create competing demands between context tokens and
   multiplicative gates? Context vectors need useful attention keys/values;
   gates must preserve the pretrained decoder's operating scale.
4. Does the inner update fit its projected targets stably? The residual LayerNorm
   memory has constraints on its output mean and scale; high association loss can
   reflect representation mismatch even when the analytic gradient is correct.
5. Does training deliver gradients through source writes into all memory layers,
   rather than only adapting a question-side answer prior?

These were the initial questions. The chronological experiments below distinguish
failed hypotheses, partial memory dependence and the latest candidate's stronger
retrieval results.

## Numerical evidence

The bounded CPU audit passed 96 tests. These cover the literal token recurrence
against the optimized update, outer derivatives, finite differences, segmented
execution, and the new one/two-layer frozen-decoder checks. The latter confirm
that gradients pass through source writes and that a phi optimizer step leaves
every decoder tensor unchanged. The strengthened check isolates value-projection
parameters: a read-only question cannot use them directly, so their nonzero
gradient must pass through document writes. A gradient through the fast matrices
alone would also include their learned initial weights and would not establish
this. Both tiny Qwen and Llama fixtures are tested.
This establishes the tested numerical contracts, not learned retrieval quality.

An initial tight finite-difference check failed because Hugging Face RMSNorm
casts activations to FP32 even after `model.double()`. The audit now evaluates
that same normalization formula in FP64 for finite differences at epsilon 1e-5.
The central differences match autograd at relative tolerance 2e-5 and absolute
tolerance 1e-8. Production RMSNorm is unchanged. The first, coarser difference
test was not used as the final numerical evidence.

- Contract: `validation/frozen_mac/numerical-contract-002.json`
- Validated run manifest: `validation/frozen_mac/numerical-002/manifest.json`
- Test report: `validation/frozen_mac/numerical-002/junit.xml`
- GPU experiment handle: `validation/frozen_mac/frozen-mac-layers-20261128/handle.json`

The five-condition study completed in one H100 function. Four layers produced
a memory-dependent development gain. Controlled recall, placement ablations and
longer-context verification remain necessary before calling this a fix.

## Normalization and inner-step checks

The published conference paper gives the memory network as a residual GELU MLP
with LayerNorm (section 3.3, page 7). The downloaded PDF and rendered pages are
under `validation/frozen_mac/sources/`. The implementation's non-affine LayerNorm
implies two exact properties:

```text
M(k) = k + LN(z(k))
mean(M(k)) = mean(k)
||M(k) - v||² >= d * (mean(k) - mean(v))²
```

Consequently, shifting every channel of a target value by the same constant
cannot change the inner gradient with respect to the fast matrices. Phi can
learn a different value representation, so this is a representation constraint,
not by itself an implementation error or an explanation of failed QA.

The separate geometry audit tested 45 combinations: three seeds, three target
scales and five step sizes, using the actual 128→512→128 memory dimensions and
16-token chunks. Mean preservation had maximum absolute error 8.33e-17, and
target-shift invariance had maximum update error 1.60e-15. With forgetting and
momentum set to zero, every optimized update matched an independent batch
gradient step. The smallest tested rate reduced the association objective in
every case. Its validated manifest is
`validation/frozen_mac/geometry-001/manifest.json`.

The scale experiment also gives a specific hypothesis to test on real Qwen
activations. At inner rate 0.001, targets with per-channel standard deviation
0.1 retained 95.3% of their initial loss after one update; standard deviation 1
retained 26.1%, averaged over three seeds. Synthetic losses do not establish a
QA fix. Real read-query and write-value distributions still need measurement.

## Placement results so far

| MAC layers | Final development | Empty memory | Association probe | Frozen decoder |
| --- | ---: | ---: | ---: | --- |
| 0 | 4/60 | 4/60 | 12/72 | Complete tensor hashes identical |
| 14 | 4/60 | 4/60 | 12/72 | Complete tensor hashes identical |
| 21 | 6/60 | 6/60 | 11/72 | Complete tensor hashes identical |
| 14, 21 | 12/60 | 12/60 | 14/72 | Complete tensor hashes identical |
| 7, 14, 21, 27 | 28/60 | 4/60 | 23/72 | Complete tensor hashes identical |

For layer 0, mean training loss fell from 2.930 in the first 50 updates to 0.695
in the final 50, but source memory provided no accuracy gain. This condition is
a failure to learn useful retrieval. Its full decoder hash before and after is
`3d7471509fd774a655f15380125471758da7328025c4a2fae4767a6d5351cd49`.
The first four conditions have equal accuracy with source and empty memory.
The four-layer condition gains 24 correct answers from stored matrices. Its
Qwen tensors are bitwise unchanged, and the question inherits no other document
state. This establishes memory-dependent development performance in the frozen
MAC setup. The 23/72 association result still shows weak fact selection.

The final report is
`validation/frozen_mac/frozen-mac-layers-20261128/result.json`.
The completed app is `ap-qaXoDv14iGUYHTahklA88V`, call
`fc-01M8J92SDKK74W78TK587QBNM6`. The placement comparison does not yet separate
layer count from the addition of layers 7 and 27. Per-layer interventions and
additional placement conditions are needed for that attribution.

## Next discriminating checks

After the placement comparison, measure real context-query versus attention-write
key geometry, value scales, context-token magnitudes and gradients through each
read path in the saved adapters. Keep a memory-empty control beside every accuracy
measurement. If multiple layers still only learn answer priors, test connection
calibration within MAC, including the conflicting scale demands on its shared
context and gate readout. The paper's normalization/gating before the final
projection also differs from the current post-projection mix gate and needs an
explicit comparison. None of these proposed explanations is established yet.

## Measured write/read interface

The diagnostic reloaded both fresh and trained phi for every placement, traced
twelve development documents, and measured gradients on three fixed training
records. It performed no optimizer steps. Reports and source hashes are under
`validation/frozen_mac/frozen-mac-interface-20261129/`.

The failed layer-21-only run suppresses its write rule during training. Its
mean learning-rate gate fell from the initial 0.000119 to 0.00000148. On the
traced prompts, replacing stored matrices with their initial values changes
the context read by only 0.10% of its norm. Write-only parameters receive about
0.11% of the total gradient norm on the three diagnostic records. Their gradients
are nonzero, so this is not a detached-graph failure.

In the four-layer model, layer 27 retains a mean write rate of 0.000154. Its
context read changes by 88.0% when source matrices are replaced, and its
write-only gradient norm averages 89.3% of the total norm. These measurements
point to layer 27, but do not establish that it alone causes the accuracy gain.

The initial representation geometry also differs by depth. Fresh memory keys
have mean pairwise cosine 0.979 at layer 7, 0.956 at layer 14, 0.954 at layer 21,
and 0.652 at layer 27. Before projection, the corresponding attention outputs
are less aligned. The convolution has a randomly initialized bias; for small
attention outputs, that shared bias may dominate its token-dependent signal.
An offline bias intervention and a controlled training comparison are needed
before assigning it a causal role.

The next single-H100 run resets individual layers and the two MAC read paths in
the saved four-layer model, swaps matrices between stories with identical
questions but different answers, and tests 2,048-token retention. It then trains
fresh placements `[27]`, `[7]` and `[7, 27]` with the original 600-step budget and
data order. Its handle is
`validation/frozen_mac/frozen-mac-isolation-20261129/handle.json`.

## Causal controls on the four-layer checkpoint

The reloaded model reproduces its original scores. All controls keep the
checkpoint fixed and change only the matrices available during a read-only
question. Resetting a layer's matrices preserves its connection and its learned
phi. Resetting a read path preserves the original MAC layout and gate formula.

| Intervention | Development | Three-person associations |
| --- | ---: | ---: |
| Stored matrices | 28/60 | 23/72 |
| Empty matrices | 4/60 | 11/72 |
| Reset layer 7 | 26/60 | 23/72 |
| Reset layer 14 | 26/60 | 23/72 |
| Reset layer 21 | 26/60 | 22/72 |
| Reset layer 27 | 8/60 | 12/72 |
| Context read uses initial matrices | 3/60 | 11/72 |
| Post-attention gate uses initial matrices | 28/60 | 23/72 |
| Both read paths use initial matrices | 4/60 | 11/72 |

The memory benefit depends chiefly on layer 27's context read. The gate's
document-dependent read is not necessary for these observed scores; the gate
and its learned phi remain present. Resetting both paths reproduces every
empty-memory decoded string. The tiny-model regression also checks this equality
across several MAC segment boundaries while leaving live source matrices intact.

Swapping only matrices between sources with identical questions and different
answers yields 22/72 answers matching the donor, versus 9/72 matching the
recipient. This supports information transfer through memory, with weak entity
selection. After factual sources are followed by filler to a total of 2,048
tokens, accuracy is 15/72 versus 11/72 empty. Retention remains unsolved.

## Projection initialization hypothesis

An offline replay reproduced fresh GPU key geometry on 48 document/layer pairs.
Removing only the query/key convolution biases left all projected values bitwise
unchanged and reduced pairwise key cosine in all 48 cases. The validated run is
`validation/frozen_mac/projection-001/manifest.json`.

| Layer | Key signal RMS before SiLU | Shared bias RMS | Original key cosine | Zero-bias key cosine |
| --- | ---: | ---: | ---: | ---: |
| 7 | 0.0650 | 0.3457 | 0.979 | 0.426 |
| 14 | 0.0764 | 0.3137 | 0.956 | 0.252 |
| 21 | 0.1103 | 0.3267 | 0.954 | 0.593 |
| 27 | 0.4004 | 0.3331 | 0.652 | 0.402 |

The random bias overwhelms the token-dependent key signal in the earlier layers.
This explains part of the initial key similarity. It does not yet explain the
training outcome: changing the geometry must also improve retrieval in a matched
training comparison. Two layer-21 comparisons are prepared: zero initial Q/K
bias, and identity initial Q/K convolution with zero bias. Both retain MAC,
frozen Qwen, identical value projections and the original optimization budget.
All changed Q/K parameters remain trainable. No production default is changed.

## Person selection and the next training stage

The four-layer checkpoint gives an identical answer to all three people in 18
of the 24 association stories. It gives only two distinct answers in the other
six. Thus the observed memory benefit is mostly retrieval of a room, with weak
selection of the person the question names. Returning the last room mentioned
would score 36/60 on development and 2,409/4,450 on training. The model's 28/60
development result does not exceed that shortcut.

A separate training-only preparation now asks about every person's final
location in the existing short stories. Its conservative parser accepts only
the five positive movement constructions actually present in QA1. All 4,450
original gold answers agree with the parsed stories. After removing 34 duplicate
documents and 453 documents with only one final location, 3,963 eligible sources
yield 12,671 questions. Every source retains its original tokens and story group;
development groups are explicitly excluded. The parser prepares training labels
only and is absent from inference.

The intended update draws two sources, each with questions about two people whose
locations differ. Answering both questions with the same room cannot satisfy this
loss. The prepared data, source hashes, tokenizer identity and tensor round-trip
check are in `validation/frozen_mac/person-training/`. The continuation launcher
supports this paired supervision and the original sampling control, with original
Qwen frozen, the MAC connection unchanged and a fresh AdamW optimizer documented
explicitly. The paired stage is now running from the saved layer-27 condition;
the ordinary-supervision continuation control has not started.

The additional single-layer placements show `[27]` at 31/60 versus
13/60 empty, and `[7]` at 5/60 versus 5/60 empty. Layer 27 alone therefore learns
some memory use, but its association score is only 18/72. The `[7, 27]` comparison
finished at 13/60 with either stored or empty memory, with 13/72 association
accuracy. These fixed-budget results are not monotone in layer count. Adding an
early MAC layer can still lead training toward a question-side answer prior.
They do not establish that additional training could never recover that placement.

Full independent final-test evaluation is reserved until a candidate improves
person selection and retention on the development controls. A separate source
slice, indices 60–79, is now prepared under
`validation/frozen_mac/reserved-60-79/`. Its twenty sources cover eighteen distinct
story-prefix groups, none shared with short or distant training/development data.
The fixed evaluation allocation is twenty cases each at 0K, 2K and 4K, ten at
16K and five at 64K. No model has been evaluated on this slice during this goal.
Remote historical predictions have not been exhaustively audited, so the slice
is not described as globally untouched.

The stricter retention helper in `checks/frozen_mac/retention.py` resets all state
except committed fast matrices at both the fact/filler and filler/question
boundaries. Read-only filler must preserve every fact-only answer exactly.
Two offline decoder-family checks pass, including buffer resets and nontrivial
changes when later writes are enabled. This helper is ready for the next trained
candidate; its stronger H100 retention results are still pending.

## Continuing within the one-H100 limit

The layer-placement study and its causal controls have finished. The Q/K
initialization comparison completed as an isolated H100 sandbox, with handle
`validation/frozen_mac/frozen-mac-qk-init-20261129/handle.json`.
Its worker checks that exactly one H100 is visible, and executes both conditions
sequentially. Input hashes are recorded before launch.

Two attempts to create a temporary Modal app failed at the account's 100-app cap;
a private deployment attempt then failed at its 1,000-deployment cap. Neither
allocated a GPU. The experiment now uses the existing generic sandbox host as
its parent, without changing any deployed function. The mounted experiment volume
persists results through background commits and a final commit on container exit,
as documented in [Modal's sandbox filesystem guide](https://modal.com/docs/guide/sandbox-files).

```sh
MODAL_ENVIRONMENT=testing python -m checks.run_frozen_mac_sandbox \
  --name frozen-mac-qk-init-20261129
```

That name already has a completed result; inspect it instead of rerunning this
command. A new experiment requires a new name. The runner records the sandbox ID
before streaming logs and refuses to relaunch a directory that already has a handle.

The continuation implementation is now independent of its Modal function wrapper,
so the same training and evaluation code can run in either a function or an isolated
sandbox. It supports a matched ordinary-supervision control and paired-person
supervision. The sampler's regression check requires identical source tokens but
different targets within each pair.

Both initialization changes failed to create an accuracy benefit from stored
memory in their matched 600-step layer-21 runs:

| Initialization | Development | Empty memory | Associations |
| --- | ---: | ---: | ---: |
| Original | 6/60 | 6/60 | 11/72 |
| Zero Q/K bias | 10/60 | 10/60 | 13/72 |
| Identity Q/K convolution and zero bias | 12/60 | 12/60 | 14/72 |

Every decoder hash matches the original frozen Qwen. Removing the bias fixes
the measured initial key similarity, but does not establish a retrieval fix at
this budget. Neither initialization is adopted as a production default.

The next stage restores the original layer-27 adapter and trains only phi for a
fixed additional 1,400 updates at learning rate 0.0001, sampling seed 29112026.
Each update contains two sources with two differing-answer person questions per
source. It uses the original convolution initialization; the failed initialization
interventions are not mixed into this comparison. The final checkpoint receives
the new matrix-only retention controls in addition to ordinary development and
association evaluation. Its live handle is
`validation/frozen_mac/frozen-mac-paired-27-20261129/handle.json`.

## Paired continuation result and addressing check

The fixed 1,400-step paired continuation completed. Development stayed at 31/60,
versus 8/60 with empty memory. Its transient 36/60 at step 600 was not selected.
Association accuracy fell from 18/72 to 16/72; 17 of the 24 stories still received
the same answer for all three people. The other seven received only two distinct
answers. Additional paired answer supervision did not establish better binding.

The stricter retention test gave these results after exactly 2,048 filler tokens:

| Condition | Correct | Initially correct answers retained |
| --- | ---: | ---: |
| Facts only | 16/72 | 16/16 |
| Filler allowed to write | 20/72 | 9/16 |
| Filler read-only | 16/72 | 16/16 |
| Filler without source facts | 14/72 | 2/16 |

Read-only filler reproduced all 72 decoded answers exactly. Writing filler changed
35 answers, losing seven initially correct answers while correcting eleven other
errors. The increased aggregate score therefore does not establish good retention.
Only fast matrices crossed both boundaries. The complete decoder hash remained
unchanged, and the sandbox exited successfully before the next experiment.

The next comparison adds a training-only addressing loss to the same paired run:
same original layer-27 checkpoint, 1,400 updates, learning rate 0.0001 and sampling
seed 29112026. For each question, it contrasts the actual pre-answer context query
against actual writer keys at each person's final room token. The auxiliary loss
uses cosine logits divided by 0.1, weighted by 0.25 alongside ordinary answer loss.
It teaches the query/key projections which person to match. It supplies no room
answer to inference, changes no MAC transition, and leaves Qwen frozen.

The diagnostic has verified source-token round trips and pre-answer boundaries on
all 4,450 original training records. Two offline decoder-family checks reproduce
ordinary answer loss exactly, preserve the auxiliary loss when teacher answers
change, and verify nonzero gradients to both query and key projections. Development
address accuracy will be reported separately from generated-answer accuracy. A
better cosine match alone will not count as a memory retrieval fix.

## Ranking succeeds; generated recall remains weak

The completed addressing run reached 54/54 correct person-key rankings on the
eligible development sources. Generated answers remained at 28/60, versus 9/60
with empty memory. Associations were 21/72, compared with 16/72 in the matched
paired run without this auxiliary. These are partial, mixed results rather than
a retrieval fix. With 2,048 later write-enabled filler tokens, 14 of its 21
initially correct association answers survived. Read-only filler preserved all
72 outputs. Qwen's complete parameter hash remained unchanged.

A separate observational run collected features from 512 fixed training sources
and the 60 development sources. Linear probes were fitted only on training
features, with fixed ridge penalties of 1 and 10. The replayed question-time
memory outputs match the actual vectors passed to MAC attention. Both Qwen and
phi hashes remained unchanged during collection. No probe is used by inference.

At penalty 1, the room classifier scored:

| Representation | Correct room labels |
| --- | ---: |
| Attention output at a source's final room token | 178/178 |
| Projected value at that token | 178/178 |
| Initial memory evaluated at that source key | 176/178 |
| Stored memory evaluated at the question query | 20/60 |
| Initial memory evaluated at the question query | 8/60 |
| Projected question-time memory output | 24/60 |

The source key already carries room information: even initial, unwritten memory
can decode that information when given the source key. Such a source-key probe
cannot demonstrate successful storage. The question contains the person but not
their room, so its memory read remains the relevant retrieval measurement.

An offline sensitivity check also reported every combination of penalties
0.01, 0.1 and 1 with pooled or person-conditioned heads. The stored query read
reached 28/60 pooled or 31/60 conditioned at penalty 0.01. The projected host read
ranged from 24–28/60 pooled and 31–33/60 conditioned. Empty-memory controls stayed
at 8–9/60. These linear probes do not prove information is absent, but they do not
reveal a strong room signal that Qwen alone is failing to decode.

The next controlled objective addresses a remaining distinction: ranking the
correct key first does not force the query to equal that key. It adds
`1 - cosine(query, correct_key)` with effective weight 1, while retaining the
ranking loss at weight 0.25 and ordinary answer loss at weight 1. Because the
query input contains only the person's question, this penalizes source-key
components that vary with the room. The run starts from the completed addressing
checkpoint for a fixed further 1,400 updates at learning rate 0.0001, sampling
seed 30112026. Initial and final matching/other-key cosines will be recorded.
This remains training-only supervision of phi; MAC and frozen Qwen are unchanged.

## Candidate with close query/key matching

The fixed final checkpoint from `frozen-mac-exact-address-27-20261129` reached:

| Check | Correct |
| --- | ---: |
| Short development, matrices only | 58/60 |
| Same development questions, empty memory | 11/60 |
| Controlled person selection | 72/72 |
| Same associations in 2,048-token documents | 49/72 |
| Associations followed by 2,048 new filler writes, with matrix-only boundaries | 62/72 |
| Read-only filler with those boundaries | 72/72 |
| Filler without any source facts | 13/72 |

All 72 association questions are initially correct, so the staged write condition
retains 62 and loses ten. The ordinary 2,048-token association construction keeps
the fact/filler encoder context continuous and gives 49/72; it is a different
protocol, not an inconsistent repeat of the staged test. Both show useful but
imperfect retention. The full decoder SHA-256 remains
`3d7471509fd774a655f15380125471758da7328025c4a2fae4767a6d5351cd49`.

Average matching cosine on the 54 eligible development sources increased from
0.624 to 0.996 while the correct-key ranking stayed at 54/54. This addresses an
important difference between selecting the nearest key and querying the memory
at almost the same point where its value was written. The new objective changes
only training; there is no parser, supporting-fact index, classifier or answer
label in inference. Original Qwen, MAC placement, write/read operations and the
identity-centered multiplicative gate remain unchanged.

The matched continuation from the same starting checkpoint, with the same 1,400
updates, optimizer and sampling seed, but no positive-pair distance term, has
completed as `frozen-mac-rank-control-27-20261129`:

| Fixed-budget continuation | Development | Empty | Associations | Staged 2,048-token writes |
| --- | ---: | ---: | ---: | ---: |
| Ranking alone | 46/60 | 4/60 | 67/72 | 49/72 |
| Ranking plus matching distance | 58/60 | 11/60 | 72/72 | 62/72 |

The ranking-only control also learns useful memory use with more training. Close
matching is therefore not established as necessary. It improves development,
association and retention performance in this matched budget; the experiment
supports its usefulness rather than a claim that Qwen cannot learn without it.
The control's final matching cosine is 0.529, versus 0.996 with the extra term.
Both decoders are bitwise unchanged. The comparison has one fixed initialization
and sampling sequence, not a multi-seed estimate.

## Independent verification: mechanics pass, generalization fails

`frozen-mac-verified-20261129` completed without training or checkpoint selection.
Native save/reload preserved the decoder and phi exactly and reproduced every
one of the 60 development answer strings. Twelve cases also matched public
inference to the experimental decoder. Original Qwen had zero trainable parameters
and the same full tensor hash before and after verification.

On the 72 controlled associations, stored memory scored 72, empty memory 11,
and swapping memories produced the donor's answer in all 72 cases and the original
recipient's answer in none. Resetting only the context read to initial memory
scored 41; resetting only the post-attention gate read scored 72; resetting both
scored 11. These controls establish memory-dependent behavior on these cases.

The independent reserved presentations were substantially weaker:

| Source length | Ordinary inference | Matrices only | Empty memory |
| --- | ---: | ---: | ---: |
| 0K | 6/20 | 11/20 | 6/20 |
| 2K | 4/20 | 1/20 | 6/20 |
| 4K | 4/20 | 2/20 | 6/20 |
| 16K | 0/10 | 0/10 | 1/10 |
| 64K | 0/5 | 0/5 | 0/5 |

These are the original measurements, with the official questions unchanged. The
reserved questions contain trailing spaces, unlike the four canonical training
question forms. This observation motivated a development-only formatting probe;
it does not explain away the failed reserved evaluation. The 60–79 reservation
has now been evaluated and must not be called untouched in a later comparison.

Report: `validation/frozen_mac/frozen-mac-verified-20261129/result.json`.

## Reproduced development failures and next training stage

The first robustness worker completed all 60 short development sources before
stopping on a distant-data token-round-trip assertion. Its saved predictions give:

| Question | Ordinary | Committed ordinary | Matrices only | Empty |
| --- | ---: | ---: | ---: | ---: |
| Original | 18/60 | 22/60 | 58/60 | 11/60 |
| Trailing space | 19/60 | 25/60 | 32/60 | 10/60 |
| Leading space | 18/60 | 25/60 | 58/60 | 11/60 |
| "Where is NAME now?" | 19/60 | 23/60 | 35/60 | 16/60 |

Each source state was held fixed while questions changed. Committing the final
write chunk only partly closes the ordinary-inference gap. Training so far used
fresh question states and four canonical forms; the failed conditions change the
query representation and, for ordinary inference, its retrieval snapshot and
attention history. This is a concrete training/inference mismatch to address.

The distant data concatenate separately tokenized fact and book-text fragments.
For example, period and newline are separate prepared tokens but merge when the
same text is tokenized as a whole. The corrected diagnostic records that mismatch
and measures exact prepared-token execution and public text ingestion separately.
The failed first worker remains recorded; its partial scores are not represented
as a completed full run.

The next fixed continuation will sample eight training question forms and retain
ordinary source context every fourth update. Other updates continue to carry only
committed memory matrices. Source texts and person/room targets remain unchanged;
questions never write. The auxiliary replay uses the actual retrieval snapshot's
convolution tail for ordinary questions. CPU checks cover both context policies,
matching answer losses, exclusion of future answer tokens and frozen Qwen.

The available test source contains only 100 cases per length. A new reservation
uses 18 distinct eligible groups from indices 80–99, excluding all known training,
development and previously reserved groups. Its fixed evaluation budget is
18/18/18/10/5 at 0K/2K/4K/16K/64K. Selection uses group membership and input order,
with no model outcomes. Remote historical usage was not exhaustively audited.

The corrected `frozen-mac-robustness-v2-27-20261129` completed and reproduced all
short-source scores above. Qwen and phi hashes were unchanged. On 30 pre-existing
development sources with facts followed by 2,048 book-text tokens, exact prepared
tokens gave 24/30 matrix-only recall for canonical questions, versus 4/30 empty.
A trailing space reduced it to 9/30; the "now" paraphrase gave 16/30. Public text
ingestion gave 22/30, 9/30 and 15/30 for those same matrix-only conditions.
All 30 distant sources had a token-round-trip difference. Thus the candidate can
retain many facts through book writes, and formatting sensitivity explains a
substantial failure on this controlled development construction. This does not
establish robustness to the official benchmark's facts interleaved throughout books.

The fixed 1,400-update continuation is `frozen-mac-query-context-27-20261129`,
starting from the close-matching candidate, learning rate 0.0001 and seed 29112027.
It uses eight question variants, paired people and ordinary context every fourth
update. The fixed final checkpoint will be evaluated; intermediate development
scores do not select it. Its protocol and executed training sources are archived
with the run. All 12,671 original training addresses and all 192 distinct
person/answer/variant combinations passed data and answer-boundary checks.

For subsequent distance training, 600 original distant records were checked;
544 eligible sources yield 1,754 paired questions. A second preparation preserves
the official 2K book interleaving for those same 600 original source indices.
Every official question, target and ordered sequence of movement facts matched
the original short source. It also yields 544 groups and 1,754 questions, with
writer addresses derived from offsets in the complete book text. Neither dataset
has been trained yet. Both exclude all known development and reserved groups.

The query/context continuation completed all 1,400 updates in 424 seconds. The
full decoder hash remained unchanged and Qwen had zero trainable parameters.
The fixed final checkpoint scored 60/60 short development versus 11/60 empty,
and 72/72 person selection. However, continuous 2,048-token associations fell
from 49/72 to 41/72, and staged retention after 2,048 new filler writes fell from
62/72 to 41/72. Read-only filler still preserved all 72 answers. This is a retention
regression, so the new candidate cannot be described as a general improvement.

`frozen-mac-query-context-robustness-27-20261129` now evaluates the predeclared
formatting/context conditions plus official interleaved-book development cases.
The new reserved test remains unused. Further phi training must address the
retention regression as well as any remaining ordinary/interleaved failures.

That robustness evaluation has completed, with Qwen and phi unchanged:

| Development condition | Ordinary | Committed ordinary | Matrices only | Empty |
| --- | ---: | ---: | ---: | ---: |
| Short, canonical | 33/60 | 51/60 | 60/60 | 11/60 |
| Short, trailing space | 34/60 | 46/60 | 60/60 | 11/60 |
| Short, leading space | 36/60 | 50/60 | 60/60 | 13/60 |
| Short, "now" paraphrase | 37/60 | 49/60 | 60/60 | 11/60 |
| Facts then book text, canonical | 22/30 | 22/30 | 22/30 | 5/30 |
| Facts then book text, trailing space | 23/30 | 23/30 | 23/30 | 5/30 |
| Official book interleaving, canonical | 19/60 | 20/60 | 22/60 | 11/60 |
| Official book interleaving, trailing space | 19/60 | 20/60 | 21/60 | 11/60 |

The short-format sensitivity is resolved on these development variants. Ordinary
inference improved but remains weaker, especially when final writes are pending.
The poor official-interleaving result persists after fixing question formatting.
Book contexts during writing and interference from later writes therefore need
direct training coverage; facts-first retention alone is insufficient evidence.

## Book-context curriculum

`frozen-mac-book-curriculum-27-20261129` starts from the query/context checkpoint
with a fixed 1,200-update budget, learning rate 0.00005 and seed 29112028. Every
update includes two questions from one short source and two from one long source,
with different person-location targets within each pair. The long family is a
fair random choice between facts-first book text and complete official 2K book
interleaving. Facts-first suffixes grow through 256/512/1024/2048-token stages of
300 updates each. Every fourth update retains ordinary source context. All eight
question forms and the existing addressing losses remain enabled.

This trains only phi; the MAC algorithm, original Qwen and persistent prefix stay
fixed. The final update is the selected checkpoint. Neither reservation is used
for updates or checkpoint selection. The sampler passed a 1,200-update data audit
covering all four stages, distinct person answers, valid writer positions and no
overlap with development/reserved groups.

The training-only query observer now reads the actual incoming retrieval cursor
for each scheduled block. This handles ordinary questions crossing a MAC boundary
without pretending their convolution history is continuous across a snapshot reset.
Eight two-decoder cases check unchanged answer losses, causal exclusion of teacher
answers, restoration of hooks, and Q/K gradients, including partial source writes
and a boundary-crossing question. The related experiment suite passes 39 tests.

A separate fixed-activation gate comparison constrains one possible explanation
of the previous retention regression. The forget bias alone predicts 2,048-step
survival of 0.97745 before and 0.97703 after query/context training, a small change.
On 178 fixed room-token attention vectors from the earlier ranking checkpoint,
however, mean forget gates rose from 0.00000323 to 0.00001588 and mean momentum
gates fell from 0.161 to 0.059. These are neither current activations nor filler
tokens, so they do not establish the regression's cause. They show why inspecting
the bias alone would miss changes in the learned input-dependent update rule.
Evidence: `validation/frozen_mac/retention-gate-comparison-20261129.json`.

Before the book run finished, two constructed longer development sets were fixed:
20 existing development sources with each non-fact book span repeated eight times,
and five with those spans repeated 32 times. Every movement fact appears exactly
once and in its original order. These are controlled length checks, not official
longer benchmark splits. Actual Qwen lengths are 8,010–13,522 and 32,010–53,248 tokens.
In the 8x set, 12/20 requested facts precede the question by more than 2,048 tokens;
in the 32x set, 3/5 do. The largest requested-fact distances are 13,350 and 15,841
tokens. Context length alone must therefore not be described as retention distance.
The preparation and per-case distances are saved in
`validation/frozen_mac/scaled-development/`.

The book curriculum completed all 1,200 updates in 1,223 seconds. Its fixed final
checkpoint scores 60/60 short development versus 8/60 empty, 72/72 person selection,
72/72 continuous 2,048-token associations, and 72/72 after 2,048 staged filler
writes. Read-only filler also preserves 72/72, while filler without the source facts
scores 12/72. The original full decoder hash remains unchanged and there are zero
trainable Qwen parameters. This recovers the previous 41/72 retention regression;
it is not yet the independent long-context result. The phi adapter and raw short
predictions are saved locally under `frozen-mac-book-curriculum-27-20261129`.

`frozen-mac-book-robustness-27-20261129` evaluates the declared development sets.
For interleaved and scaled sources it additionally copies the actual fast matrices
after the first complete write chunk containing the requested person's final
movement sentence. The full original source trajectory continues unchanged.
Fresh questions then compare that snapshot with the final memory. This diagnostic
uses oracle timing to distinguish weak initial encoding from later interference;
it is not a new inference path or a benchmark score. Two decoder-family tests
confirm the observer leaves full trajectories bitwise unchanged and agrees with
an independently executed causal prefix. Its first test correctly rejected a hook
on an unused imported kernel alias; the observer now wraps the actual eager
`titans.methods.titans.chunk_update` call. Production memory code is unchanged.

The completed robustness evaluation scores 56/60 on official 2K interleaving
(52/60 ordinary, 8/60 empty). Longer expansions score 2/20 at 8–13K and 0/5 at
32–53K. Snapshots taken just after the requested fact score only 5/20 and 0/5,
respectively. Most failures therefore already occur before subsequent distractors
could erase a successful answer. All 60 short memory-only answers remain correct
under the four measured question forms.

Ordinary short inference has a separate boundary limitation. The last requested
room token lies in an uncommitted write chunk in 31/60 cases. Those cases score
14/31 ordinarily and 29/31 after committing the final chunk; the other cases score
25/29 and 26/29. These observations do not justify changing MAC's within-segment
read schedule. They do explain much of the ordinary-versus-committed gap. Raw
counts are in `ordinary-pending-analysis-20261129.json`.

## Long-stream forgetting diagnosis

`frozen-mac-feedback-27-20261129` completed all 25 long development sources.
Resetting only source context reads to initial memory did not rescue retrieval:
full-source scores were 0/20 and 0/5, versus 2/20 and 0/5 normally. Source writes
and post-write fusion stayed active, and questions used normal stored-memory
reads. All 50 original after-fact/full-source answer strings reproduced exactly;
both Qwen and phi hashes were unchanged. This ablation is not an inference fix.

The passive trajectories reveal a more specific issue. Initial matrix norms are
14.44 and 14.38. After 8–13K tokens, their average norms are 3.39 and 2.62; after
32–53K they average 3.19 and 1.60. Book-token forgetting is much stronger than the
zero-input bias suggests. The recurrence's direct coefficient on old weights is
the product of `(1-alpha)`, bounded above by `exp(-sum(alpha))`. The median bound
at the end is 0.143 in the 8x set and 0.0389 in the 32x set. This is a bound on
the direct old-weight term, not on retained information: gradients and momentum
also change the matrices. The recorded gate sums and per-source bounds are in
`forgetting-analysis-20261129.json`.

The next predeclared test, `frozen-mac-forgetting-27-20261129`, compares unchanged
execution, a forgetting-logit bias shift of `-log(100)`, and zero forgetting. The
bias shift divides forgetting odds by 100 while retaining positive, input-dependent
forgetting and the original MAC equations. Zero forgetting is a diagnostic only.
Both controls retain context reads, attention-driven writes, momentum, and fusion.
They run on all 25 existing long development sources, with exact original-answer
reproduction and restoration of shared parameters. Six offline decoder-family
tests cover gate isolation, restoration on errors, passive snapshot composition,
and continued writes with alpha zero. No new reserved case has been evaluated.

That test completed with 50/50 exact baseline-string reproductions. Reducing
forgetting odds raises the 8x score from 2/20 to 16/20 and the 32x score from 0/5
to 3/5. Zero forgetting gives the same scores. The bias change preserves average
final matrix norms of 13.93/13.88 at 8x and 12.82/12.70 at 32x. In the 8x set,
all 16 initially correct snapshot answers survive later writes; at 32x, four
snapshots are correct and three survive. This identifies excessive learned
forgetting as a causal contributor, while leaving both encoding failures and one
later-write failure. The results do not establish that norm shrinkage is the only
mechanism. Raw predictions and the per-case analysis are in
`frozen-mac-forgetting-27-20261129/`.

`frozen-mac-calibrated-27-20261129` saves the nonzero-forgetting candidate. It changes
only element zero of `memories.27.gates.bias` by `-log(100)`, performs zero gradient
updates, and verifies every other phi element and every Qwen tensor unchanged.
For a fixed source activation, the exact new gate is
`alpha_new = alpha / (100 - 99 * alpha)`. Its measured short recall is 60/60;
person selection, continuous 2K associations and staged 2K written-filler retention
are all 72/72. No-facts filler scores 14/72. Its adapter SHA-256 is
`7aea3ba8e6f1ab5c3a63f16d8338257a605b12f39ac89b66e5a7a6d7a0033080`.
This is a usable experimental artifact, not the final verified model.

## Longer training after the forgetting calibration

`frozen-mac-long-curriculum-27-20261129` starts from that calibrated candidate with
600 fixed phi updates, learning rate 0.00002 and seed 29112029. Each update pairs
two short questions with two questions about a full book-interleaved source.
The three 200-update stages use original, 4x and 16x non-fact book spans. Every
movement fact remains present exactly once and in order; no source is cropped
and no source gradient history is truncated. Ordinary context is retained every
fourth update, and the eight question variants and addressing losses remain.

The training data use the same 544 eligible groups per length, with 1,754 queries
each. An independent CPU audit verifies all 5,262 query addresses, preserved fact
order/count, both distinct-answer pairs in all 600 sampled updates, and no overlap
with development or either reservation. The sampled stages range over 865–2,015,
3,747–7,767 and 17,688–33,788 source tokens. Before any optimizer update, the GPU
run performs a full forward/backward pass on the longest prepared pair and checks
finite gradients, unchanged phi and absent Qwen gradients. The final update is
the declared checkpoint; intermediate development scores do not select it.

The capacity check passed on the full 33,788-token source pair with a peak of
18.95 GiB allocated GPU memory. It performed no optimizer update and left phi
unchanged. The restored candidate reproduced 60/60 short answers before training.

A review of the pending native-verification job found that its newly added book
control was named `swapped` without enabling the swap flag. That branch had not
been executed or reported as evidence. It now explicitly swaps matched differing-
answer memories, and control reports include the actual count of swapped sources.
The earlier association-swap evidence already used the correct flag and is
unaffected. Seven offline control/public-inference tests pass after the correction.

The next robustness evaluation also observes the actual room-token key and value,
the matrices before and after that token's complete write chunk, and the final
pre-answer context query. For canonical fresh-memory questions it records query/
key cosine and value-fit errors immediately after writing and at question time.
These compare reads with the writer's learned target, not with answer-label
embeddings; they are diagnostic measurements rather than accuracy scores. Four
offline decoder-family tests check untouched trajectories, exact projected token
operands, independent causal-prefix snapshots and unchanged native answers.
The existing full-source, after-fact and empty-memory answer comparisons remain
the behavioral evidence. No reserved case is used by this diagnostic.

The long curriculum exited with status 1 after its update-400 checkpoint, when
`clip_gradients` rejected a nonfinite gradient. Its forward loss passed the finite
check, and the optimizer did not apply the failing update. The precise failed
step was not logged by that run. The saved update-400 adapter, AdamW state and
sampler RNG have been retrieved locally; the original 600-update result does not
exist and must not be reported as complete. Short development at update 400 was
60/60, and addressing accuracy was 54/54.

The replay restored that exact state and sampler/augmentation order, with the
original zero-dropout decoder. Updates 401 to 417 were finite; update 418 reproduced
the failure on a 26,371-token book source. Its forward loss was 3.8973074 and
addressing accuracy was 1.0. Passive observations found backward adjoints growing
from norm 19.6 near the end of the source to 2.44e35 at chunk 699, then becoming
nonfinite at chunk 698. Three offline tests verify that this observer preserves
every phi gradient exactly in both decoder families. No rejected optimizer update
was applied, and the diagnostic left phi and Qwen unchanged.

Multiplying only the backward loss by 2^-16 recovered finite gradients with an
unscaled global norm of 2.6619123e40. The largest reconstructed parameter-gradient
component was 1.3798977e40, beyond FP32's maximum 3.4028235e38. Repeating at 2^-17
produced the identical normalized direction. The scalar norm alone would not
establish component overflow; both component magnitudes and the observed backward
intermediates support this diagnosis. Artifacts are in
`frozen-mac-gradient-replay-20261129/`, including the rejected state, exact examples,
backward trace, recovered direction and `numerical-analysis.json`.

For scaled gradients `g_s = s*g`, the clipped original gradient is
`g_s * min(1/s, C/||g_s||)`. The implementation computes this through division by
the largest scaled component and FP64 norm reductions, avoiding an overflowing
unscaled tensor or an underflowing clipping coefficient. Ordinary finite passes
retain the existing clipping path. A retry rebuilds the complete graph on the
same examples and requires an identical unscaled forward loss. Four offline tests
include a full-horizon recurrence whose true gradient exceeds FP32: the recovered
clipped direction matches an independent FP64 calculation. Forward MAC, the
objective and the source gradient horizon are unchanged.

`frozen-mac-long-resumed-27-20261129` restores the safe state before update 418,
including AdamW and the pre-sampling RNG. It retains the original endpoint of
600 updates, leaving 183 updates to execute. Before applying update 418 it verified
the exact source IDs and forward loss, then matched the saved normalized direction
with relative L2 error 2.37e-8. It has passed that update using scale 2^-16.
This repairs the reproduced numerical failure; longer-context recall and the final
checkpoint's native inference still require evaluation.

The resumed worker completed all 183 remaining optimizer updates and exited with
status 0. Only update 418 needed downscaling. Mean loss over successive reporting
intervals fell from 0.8873 to 0.3997, 0.1751 and 0.1357. Final short recall is
60/60 versus 10/60 with empty memory; association, continuous 2K and staged 2K
written-filler recall are all 72/72. The no-facts filler control is 14/72. The
complete original-Qwen hash remains
`3d7471509fd774a655f15380125471758da7328025c4a2fae4767a6d5351cd49`.
There are zero trainable Qwen parameters and 3,284,739 trainable phi parameters.
The fixed final checkpoint is now being evaluated in
`frozen-mac-long-robustness-27-20261129`; no reserved case has been read.

The next evaluation also closes a reporting gap: all earlier `ordinary` and
`matrices_only` scores used `AnswerConfig(memory_policy='read_only')`. The public
API defaults to temporary writes on the disposable question branch. Its default
policy has not been established by those scores. The forthcoming robustness and
native-verification jobs report `ordinary_temporary` and
`matrices_only_temporary` separately, with the same generation limit. Neither
policy updates Qwen or phi, and source memory must remain unchanged. This extends
the evaluation; it does not change the running training job or inference code.

The overflow also has a mathematical interpretation that limits the numerical
repair's claim. Hold a chunk's keys, values and gates fixed, flatten its fast
weights to `w`, and write its incoming momentum as `s`. The implemented chunk
map has the form `w' = B*w + C*s - sum(a_i*grad(loss_i(w)))` and
`s' = E*s - sum(b_i*grad(loss_i(w)))`. Here `B` and `E` are the products of the
forget-retention and momentum gates, while `C`, `a_i` and `b_i` are the existing
scan coefficients. Its weight/momentum Jacobian is therefore
`[[B*I - sum(a_i*H_i), C*I], [-sum(b_i*H_i), E*I]]`, where `H_i` is each memory
loss's Hessian. Gates in [0,1] alone do not make this Jacobian contractive. Negative
curvature or a large positive eigenvalue can amplify backward signals across
many chunks even when every forward value is finite. In the complete MAC source
pass, keys, values and gates can also depend on earlier memory reads; the formula
conditions on them and does not identify which path caused this run's growth.
The passive trace establishes the growth, while downscaling preserves its clipped
direction. It does not establish that optimization has become well conditioned
or that the final model will retain facts better.

## Final long-curriculum development results

`frozen-mac-long-robustness-27-20261129` completed with all Qwen and phi tensors
unchanged. The source adapter SHA-256 is
`a4f33c5f8eca9a579766ad281eb27c7223026cbe96296ec02a3cd05b4109713b`.
All 60 saved canonical short answers were reproduced exactly. The table uses
canonical questions; `ordinary default` retains source context and uses temporary
question writes, while `stored matrices` starts fresh context and reads only the
committed source matrices.

| Development presentation | Stored matrices | Empty memory | Ordinary default | After requested fact |
| --- | ---: | ---: | ---: | ---: |
| Short | 60/60 | 10/60 | 57/60 | n/a |
| Facts-first distant, prepared tokens | 29/30 | 4/30 | 29/30 | n/a |
| Official 2K book interleaving | 54/60 | 10/60 | 46/60 | 55/60 |
| Constructed 8 to 13K book context | 17/20 | 2/20 | 16/20 | 16/20 |
| Constructed 32 to 53K book context | 5/5 | 0/5 | 4/5 | 4/5 |

The longest contexts remain constructed development cases, not an official
long-benchmark score. Their maximum requested-fact distances are 13,350 and
15,841 tokens; a 53K source is not evidence of 53K fact retention. Public text
retokenization of the facts-first distant set scores 27/30, reported separately
from its prepared-token result. Temporary question writes preserve all short
matrix-only scores at 60/60 and the two scaled scores at 17/20 and 5/5; they give
55/60 on 2K interleaving. The short formatting variants remain 60/60 in both
matrix-only policies, while ordinary default scores range from 56/60 to 59/60.

Compared with the calibrated predecessor, the new length training raises the
scaled scores from 16/20 and 3/5 to 17/20 and 5/5. Compared with the earlier book
candidate, it gives up one facts-first distant answer and two 2K interleaved
answers. These tradeoffs and the ordinary-inference gap remain visible; the model
has not become a perfect QA system.

The after-fact controls lose one correct answer after later writes in the 2K
set, and lose none in either scaled set. Later writes recover one answer in each
scaled set. Passive value-fit observations cover all 85 interleaved/scaled
sources. Failed answers still have closely matched query/key vectors (median
cosines 0.9961 at 2K and 0.9979 at 8 to 13K). Their learned-target fit errors are not
consistently larger than those of correct answers, so that error cannot be used
as an answer-quality proxy. The observed mean-preserving memory identity remains
consistent with FP32 rounding. Raw generations, exact operands' diagnostics and
the transition analysis are saved in `predictions.jsonl` and
`value-fit-analysis.json` under the completed robustness directory.

The fixed final checkpoint proceeded to `frozen-mac-long-verified-27-20261129`.
Its protocol records this development review before opening the 18 reserved
story groups. The manifest selects 69 length-specific presentations. Reload and
public-decoder parity, association read-path controls and actual book-memory swaps
ran before reserved generation.

## Native verification and reserved results

The verification worker completed successfully and exited. Native save/reload
preserved every Qwen and phi tensor, the MAC connection class, configuration and
persistent prefix. All 60 short development answer strings reproduced exactly;
12 public/private source-ingestion and decoding comparisons also passed. The
full Qwen hash remains the original value recorded above. Phi is unchanged by
evaluation, with tensor hash
`af0a5ce77002de3693ab6c25433aa61c4e42436525de5ff819ee4f2ba154ec8a`.

The causal association controls score 72/72 with stored memory, 14/72 with empty
memory, 69/72 with initial context-read matrices, 72/72 with initial gate-read
matrices, and 14/72 when both read paths use initial matrices. Swapping all 72
memories gives 72 donor-following answers and zero original-target answers. These
controls show that either read path can support many answers; together, removing
their source information eliminates most of the gain. For the actual 2K book
development sources, stored/empty scores are 54/60 and 10/60. All 60 memories were
swapped with differing-answer donors sharing the same question; 57/60 answers
follow the donor and none match the original target.

The reserved results use the manifest's original fixed allocation:

| Context label | Stored matrices, read-only question | Stored matrices, temporary writes | Ordinary default inference | Empty memory | Source writes disabled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0K | 18/18 | 18/18 | 18/18 | 0/18 | 8/18 |
| 2K | 16/18 | 17/18 | 16/18 | 0/18 | 2/18 |
| 4K | 14/18 | 14/18 | 12/18 | 0/18 | 1/18 |
| 16K | 9/10 | 9/10 | 7/10 | 0/10 | 0/10 |
| 64K | 3/5 | 3/5 | 3/5 | 0/5 | 1/5 |

`Ordinary default` uses the API's default temporary memory writes on a disposable
question branch, with a common 24-token generation limit. The source-writes-disabled
control preserves source attention and answers read-only, so it is distinct from
empty memory. All conditions keep Qwen and phi frozen. The independent local
audit matches every generated answer to its prepared source, checks the exact
manifest order, and recomputes every count from the raw strings. It confirms 69
presentations of 18 distinct story groups. The reservation was not used to choose
the checkpoint or update its parameters; historical use outside the inspected
experiment artifacts has not been exhaustively audited.

Context labels are the dataset's labels. The 16K sources contain 14,752 to 15,762
tokens, with requested facts 74 to 14,252 tokens before the end. The five 64K
sources contain 59,855 to 63,172 tokens, with requested-fact distances from 15,891
to 56,904. These are bounded QA1 results, and five long examples cannot establish
a reliable long-context benchmark average. The imperfect 4K and 64K scores,
ordinary-inference gap and 2K development regression remain limitations.

The native checkpoint is retained in Modal volume `titans-babilong-runs`,
environment `testing`, at
`frozen-mac-long-verified-27-20261129/checkpoint`. The phi-only adapter is also
available locally at
`validation/frozen_mac/frozen-mac-long-resumed-27-20261129/adapter.pt`.
The completed verification directory contains the result, raw reserved and causal
predictions, launch/source/protocol hashes and `independent-prediction-audit.json`.
No experiment GPU remains running.

## Balanced ordinary-inference rerun, November 29

The earlier table allocated fewer examples to longer contexts to limit compute.
At the user's request, `frozen-mac-balanced-ordinary-18-20261129` reran ordinary
inference on all 90 prepared presentations: the same 18 stories and questions
at each of the five lengths. The original reservation and results are preserved.
The new `reserved-balanced18-20261129` manifest changes only the evaluation
allocation; its `cases.pt` is byte-identical to the original prepared artifact.

| BABILong context label | Correct | Accuracy |
| --- | ---: | ---: |
| 0K, short stories | 18/18 | 100.0% |
| 2K | 16/18 | 88.9% |
| 4K | 12/18 | 66.7% |
| 16K | 14/18 | 77.8% |
| 64K | 9/18 | 50.0% |

The worker loads the same native checkpoint from
`frozen-mac-long-verified-27-20261129/checkpoint`. Qwen and the learned memory
parameters stay fixed; test-time memory writes remain enabled. Each independent
story starts a fresh stream. Public `ingest()` processes the document, then
`answer()` uses its complete running state with `memory_policy='temporary'`.
The answer branch preserves the source attention, memory and pending writes.
There is no extra padding, forced write flush or memory-only reset at the
document/question boundary. Greedy decoding has the same 24-token limit at every
length, and scoring compares the complete normalized answer with the target.

All 69 previously measured ordinary answer strings reproduced exactly. The
21 additional presentations account for the changed long-context scores:
7/8 additional answers are correct at 16K, and 6/13 at 64K. There was no
retraining or checkpoint selection. Full decoder and memory-parameter hashes
match before and after evaluation, and the persistent prefix is unchanged.

An independent local audit recomputed the scores from the 90 raw answers and
checked unique presentation IDs, identical ordered story groups, token counts,
prior-answer reproduction and source archives against launch provenance. Eleven
focused CPU tests passed before launch, including public-inference parity with
the earlier evaluator and rejection of mismatched paired allocations. Ruff also
passed. The single H100 sandbox completed with exit code zero; a separate SDK
poll confirmed it had exited.

These are matched QA1 subset results, not a full BABILong benchmark score. The
18 stories are reused across lengths, and 69 presentations had already been
evaluated. The context labels are the dataset's labels: actual source lengths
range from 14,521 to 15,909 Qwen tokens at 16K and from 57,409 to 63,467 at 64K.
The longer documents are streamed through the configured 512-token MAC segments
and attention window.

The protocol, raw predictions, result, source archives and independent audit are
under `validation/frozen_mac/frozen-mac-balanced-ordinary-18-20261129/`.
The run used:

```sh
python -m checks.run_frozen_mac_sandbox \
  --name frozen-mac-balanced-ordinary-18-20261129 \
  --job balanced-ordinary \
  --source frozen-mac-long-verified-27-20261129 \
  --reservation reserved-balanced18-20261129
```

Use a new run name for another execution; the launcher refuses to overwrite an
existing sandbox handle.
