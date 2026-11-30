# Manual GPU inference checks

Run from the repository root when GPU verification is needed:

```bash
uvx modal run --env testing -m checks.modal_inference --output validation/gpu_inference.json
```

The suite runs on one Modal L4, or one H100 with `--hopper`. Both use the same
PyTorch and Liger environment. The checks cover Llama and Qwen2, native streaming,
answer isolation, checkpoint restoration, Liger kernel outputs, and compiled memory
updates. They use small offline models and run outside CI and default pytest discovery.

Memory checks cover both legacy SiLU and residual GELU/LayerNorm networks.
The full memory path is compared in FP32 and BF16. BF16 projections can round
differently between eager and compiled kernels, and those differences accumulate
in fast memory. Both BF16 paths are also checked against an FP32 calculation
using the same stored weights and inputs, with a 2% relative L2 error budget.
Separate fixed-operand checks retain tighter tolerances on the update itself.

No training loop, backward pass, `fit`, `learn` or optimizer step is invoked.
Document ingestion still executes each method's test-time memory transition.
Shared model parameters remain unchanged. CPU tests exercise the training and
gradient protocols separately.

`gpu_inference.json` records the actual device, package versions, source hashes,
check counts and complete output. A failed or skipped GPU check makes the command
fail after saving the report. These checks do not measure QA quality or throughput.

## H100 streaming and gradient check

`uvx modal run --env testing -m checks.modal_pretraining` runs fixed inputs
through the historical 24-layer, 1,024-wide scratch decoder. It compares eager and compiled/Liger
gradients under BF16 autocast and measures tokenwise and block SDPA prefill. The job runs
outside CI. Optimizer-step tests run on CPU. See [pretraining](../docs/pretraining.md).

## Larger model and Qwen post-training

After preparing the Qwen-tokenized task data, run:

```bash
TITANS_DATA_DIR=/path/to/data-qwen uvx --from modal modal run --env testing \
  -m checks.modal_posttraining --output validation/h100_posttraining.json
```

The data root supplies `tokenizer/` and `public/pg19/00.npy`. The check uses the
current 1,225,139,784-parameter default (memory in all 24 blocks) and 4,096 forwarded tokens, including one
formatted QA. It compares native PyTorch and Liger SwiGLU/fused cross-entropy.
Add `--include-compiled` to diagnose the optional compiled path, which failed
the larger model's long-unroll parity check. New models disable compilation by default.
All execution is FP32 with TF32 disabled. No optimizer
is constructed or stepped. It reports raw and norm-1-clipped gradient differences,
peak allocated VRAM, and single-pass forward/backward throughput. The compiled
measurement includes compilation; it is not a steady-state speed benchmark.
Run this manually outside CI. Earlier `modal_liger_*` and `stream_pretraining`
scripts retain their original smaller architecture for historical comparisons.

## Paper-alignment fixes on one H100

`run_paper_fixes_sandbox` validates the read-history, rotary, forgetting, placement and
starting-weight changes. Like `run_frozen_mac_sandbox`, it attaches one bounded H100
sandbox to the existing `__harbor__` app in the `testing` environment, so it creates
no new Modal app. Run jobs one at a time, each under a new name:

```bash
uvx --from modal python -m checks.run_paper_fixes_sandbox --name NEW_NAME --job gpu-regression
uvx --from modal python -m checks.run_paper_fixes_sandbox --name NEW_NAME --job scratch-check
uvx --from modal python -m checks.run_paper_fixes_sandbox --name NEW_NAME --job rotary-shift
uvx --from modal python -m checks.run_paper_fixes_sandbox --name NEW_NAME --job layer-study \
  --placements '27;7,14,21,27' --forget-target zero --timeout 5400
uvx --from modal python -m checks.run_paper_fixes_sandbox --name NEW_NAME --job scratch-pretrain \
  --blocks 24 --gate identity
```

| Job | What it measures |
| --- | --- |
| `gpu-regression` | `checks/gpu_inference.py` on CUDA, including the anchored compiled kernel, rotary tables at large positions and MAC read history |
| `scratch-check` | Native and Liger forward/backward of 4,096 tokens through the default scratch model with memory in every block; peak memory and throughput |
| `rotary-shift` | KL divergence of stock Qwen and of the library runtime when every position is shifted by a constant |
| `layer-study` | The frozen-Qwen placement study with `--forget-target zero` or `initial`, followed by stored and empty recall and matrix norms on the 8x and 32x development streams |
| `scratch-pretrain` | A few blocks of every-block scratch pretraining under either gate: loss per block and the gate multiplier per block |

Each run writes its handle, provenance hashes, logs, exit status and `result.json` to
`validation/paper_fixes/NEW_NAME/`. No job reads a reserved evaluation set.
