# What failed in frozen-Qwen BABILong post-training

The [November 28 continuation](memory_read_investigation.md) now demonstrates
memory-dependent answers after adapting the decoder and training with document
attention removed. It substantially repairs the controlled 2,048-token retention
failure; accuracy at much longer contexts remains limited. The experiments below
describe the earlier frozen-Qwen checkpoints.

The original 18,000-step checkpoint scored **0/250**. A memory read near zero was muting layer-zero attention in the pretrained decoder. Bypassing that multiplier recovered answers on the very same checkpoint. Restoring attention fixed the collapse on short stories. The evidence for retaining distant facts is much weaker.

## Isolating the gate

The neural memory is a small MLP whose weights change while an individual story is read. Writing updates those weights. Reading evaluates the MLP and sends its output into the decoder. The pretrained Qwen weights stay fixed at inference. MAC uses one read as extra attention context and another to scale the attention output.

The 30 development examples below use the same archived adapter, prompts, greedy decoder and attention layout.

| Retrieved context | Attention multiplier | Writes | Correct |
| --- | --- | --- | ---: |
| On | Original, `silu(read)` | On | 0/30 |
| Zero | Original | On | 0/30 |
| On | 1 | On | 11/30 |
| Zero | 1 | On | 10/30 |
| Zero | 1 | Off | 10/30 |
| On | Repaired, `1 + tanh(read)` | On | 11/30 |

The original multiplier reduced the RMS magnitude of the attention output from 0.315 to 0.025 in the first sampled document block. The repaired multiplier is one at a zero read and still has a gradient there. With both read paths bypassed, all 30 decoded strings were identical with writes enabled and disabled. Ordinary attention still sees the recent text in either case. [H100 interventions](https://modal.com/apps/abundant-ai/testing/ap-ZNKxUb5GDMtuej4TIglfRG)

## What post-training recovered

Both repair runs used the same seed, frozen Qwen2.5-1.5B-Instruct, 600 training stories, 541,883 forwarded tokens, learning rate of 0.0001, and fixed final step. Training covered QA1–QA5 at 0K and 2K. The full test set reuses 50 task/index pairs at five lengths. One QA3 index has a different question and target in its distractor variants. Each presentation uses the question and target in its own source file. The 250 presentations share source stories.

With the repaired gate and original forgetting, development accuracy was 34/100 before training, 38/100 at step 200, and 37/100 at step 600. Mean answer loss fell from 5.08 over the first 100 steps to 1.92 over the last 100.

| Held-out condition | 0K | 2K | 4K | 16K | 64K | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reads and writes enabled | 26/50 | 16/50 | 8/50 | 5/50 | 3/50 | 58/250 |
| Reads enabled, writes off from the start | 26/50 | 17/50 | 11/50 | 4/50 | 3/50 | 61/250 |

Writing changed 155 generated strings, gained five correct answers, and lost eight. With writes off the network can still read its learned initial weights. On the separate 75-case paired read ablation, the same checkpoint scored 21/75 with reads and 18/75 without them.

QA1 asks where one person is. We matched that person's final movement sentence to its exact position in the tokenized document. The model answered 14/19 correctly with the fact within 512 tokens of the answer and 0/31 beyond 512 tokens. This measures distance on each example rather than using the document's advertised length as a proxy. [Gate-repair training and evaluation](https://modal.com/apps/abundant-ai/testing/ap-UUbcLqXyp6IYeYBL6s5WHb)

## Slower forgetting

For the new 600-step run, we set the initial forget half-life to 65,536 tokens, the largest nominal context in this benchmark slice. Development accuracy rose from the gate-only run's 37/100 to 43/100. Final-100-step mean answer loss fell from 1.92 to 1.14. On the same 50 held-out presentations, both models scored 15/50 with writes enabled. The new checkpoint gained two answers at 4K and lost one each at 0K and 2K. Both scored 0/20 across the 16K and 64K cases in this subset. [Calibrated training run](https://modal.com/apps/abundant-ai/testing/ap-BUgKVUkg80EQgHxZXtxXSC)

Retiming only the forget bias on the existing gate-only checkpoint also scored 15/50, gaining one answer and losing one. With writes disabled, the newly trained checkpoint still got 15/50. All 50 correctness decisions were identical and just three generated strings changed.

### Did memory store a fact that Qwen could use?

We made 2,048-token stories containing one location fact for one of four people. Six room names tokenized to equal length. The fact appeared either at the end or before a common distractor suffix. After reading the story, we kept the recipient's attention cache, prompt, convolution history and positions fixed, replaced only its committed fast matrices, and disabled further writes. Qwen chose among the six room names.

| Position of fact | Qwen accuracy with the original weights | Recipient cases where swapping weights changed Qwen's choice | Rooms recovered by an independent readout |
| --- | ---: | ---: | ---: |
| End of story | 24/24 | 0/24 | 24/24 |
| Start of story | 4/24 | 0/24 | 24/24 |

The independent readout classified a held-out person's room from the fast matrices using room centroids from the other three people. It centered each person's six unlabeled variants and scored cosine similarity. For the distant fact, the correct donor room was Qwen's top choice on 24 of 144 swaps, the balanced chance count. Changing the donor shifted the target log odds by less than 0.001 on average. This isolates a readout failure in these single-fact stories. Decoding the only changed room token from a set of matched variants leaves open whether the weights support multi-person reasoning.

## Checking the algorithm

A separate implementation differentiated each token's squared key–value error with PyTorch autograd, applied momentum and forgetting sequentially, then queried the resulting memory. It used the archived weights at full adapter width, two write commits and deliberately uneven input splits. Maximum read error against the optimized path was 1.3e-15 in FP64 and 8.95e-7 in FP32. The test suite also compares outer gradients and checks that future tokens cannot change earlier predictions. [Executable oracle](../checks/babilong_memory_oracle.py) · [Numerical results](../validation/babilong_memory_oracle.json)

Repeated writes exposed a separate conditioning problem. On a 63,098-token story, projected reads in FP32 and FP64 differed by more than 1% at token 864. The original forget gate halved an old weight's *direct contribution* roughly every 103 tokens. The 65,536-token initial half-life delayed the first 1% discrepancy to token 44,816. Peak relative error still reached 1.23 before the end. Restarting FP32 from the same FP64 state every write chunk held the maximum relative error below 0.000003 with the new setting. These are errors in retrieved vectors with fixed input activations. The forget half-life alone does not give the lifetime of a stored fact.

The magnitude of the stored values also matters. In a recorded 4,096-token story, the desired residual in the associative write usually had norm 2.2. The normalized MLP residual had norm 11.3. As a diagnostic, we multiplied that residual by 0.1875 in **both** the write objective and the read. On the second half of three fixed traces, mean squared key–value prediction error before each chunk's update fell from 85.4–85.7 to 0.30–0.32. With the rescaled memory held at its initial weights, the same error was 6.44–6.50. These values measure the ability to predict projected features inside the model. For the generation test, we estimated the gain independently from the first 20 training documents, without their questions or answers. This gave 0.18444. Applying it to the final checkpoint changed three generated strings and zero correctness decisions across 50 held-out presentations. The scaled variant stays in the experiment harness. [Residual-scale intervention](https://modal.com/apps/abundant-ai/testing/ap-lN3CVHfGErVE0Qvqh79ppn)

## Training and evaluation changes

- Independent BABILong stories now start with fresh fast weights, attention caches, momentum and pending writes. Shared model parameters and the optimizer continue across stories.
- Checkpoint selection uses the published single-label scorer and includes the initial model. Strict whole-string exact match remains available. On the archived run, disabling reads scored 54/250 by the published rule and 0/250 by strict match. Native Qwen often included the correct room in a sentence. [BABILong metric](https://github.com/booydar/babilong/blob/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/babilong/metrics.py)
- A tensor-by-tensor audit matched all 338 archived Qwen tensors to the pinned pretrained weights. An independent check recovered the exact answer-free prompt from all 3,350 prepared examples. The training, development and held-out story-prefix groups were disjoint.
- New pretrained Qwen models use the identity-centered gate and configurable forget half-life. Scratch models retain their original defaults. Normal loading preserves archived behavior. With migration, the original 18,000-step checkpoint got 7/10 on the ten short prompts used for the native Qwen control. Native Qwen also got 7/10, with five successes in common. To migrate a built-in Qwen MAC archive, use `TitansModel.load_pretrained(path, upgrade_pretrained_mac=True)` and save to a new directory. [Architecture and conversion](architecture.md)

The published method trains its decoder and memory together. Its chunk and segment lengths match ours, but memory-token layout, gate dimensionality, local window and training regime differ. The conference paper and preprint also disagree on the printed order of the memory tokens in MAC. [Paper comparison](paper_alignment.md) · [Published Titans paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf)

## Checkpoints and measurements

The four completed accelerator measurements took 57.6 minutes on one H100, used sequentially. The timer covers each function body. Provisioning, CPU-only diagnostics and one pre-model import failure are outside that figure. The library suite passed 325 tests and the focused benchmark suite passed seven.

The training jobs saved both checkpoints in the Modal volume `titans-babilong-runs` in the `testing` environment. With that volume mounted at `/runs`, the call below loads the same calibrated checkpoint used for the held-out answers and weight swaps.

```python
from titans import TitansModel

model = TitansModel.load_pretrained(
    "/runs/calibrated-qwen-mac-20261127/checkpoint",
    device="cuda",
)
```

The gate-only checkpoint is at `/runs/repaired-qwen-mac-20261127/checkpoint`. Each run directory contains its generation files and timing. The [paired experiment data](../validation/babilong_mac_repair.json) include case counts, accuracy by length, swap results, training-source hashes and generation-file hashes.
