# Current connection default

Fresh models use causal MAC with 512-token segments, one shared causal retrieval per
arriving token and 16-token memory writes. Fresh scratch models place memory in every
decoder block, following the paper's replacement of attention in each block; pretrained
Qwen defaults to block zero. Memory matrices are trained only by the inner write rule,
from a fixed random start; the outer loop trains the other parameters, as in section 2.1. MAG and the historical
residual retrofit remain available. See [architecture contracts](architecture.md)
for the precise operation order, segmentation limits and compatibility behavior.
The historical retrofit discussion below describes the residual connection.

## The published MAC and the Qwen retrofit

Sections 2 and 3.1 of the conference paper give the two operations. A write updates
the weights of a small neural network by fitting a key to a value. A read queries
those weights. MAC reads the previous segment's memory into attention, writes
using the attention output, and uses a second read to gate that output.
The December 2024 preprint numbers these operations differently.
[NeurIPS paper, equations 2–3 and 7–10](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf)
and [preprint, equations 12–15 and 21–25](https://arxiv.org/html/2501.00663v1#S4.SS1).

| Design choice | NeurIPS paper | Frozen-Qwen experiment |
| --- | --- | --- |
| Memory network | Two-layer residual GELU MLP, fourfold expansion, LayerNorm (§3.3) | Same form, 128 → 512 → 128 |
| Gradient evaluation | Chunk-start weights, 16-token write chunks, 512-token MAC segments (§3.1 and Appendix E.1) | Same chunk and segment lengths |
| Attention layout | Equation 7 lists persistent, real, retrieved blocks. Figure 4a puts the long-term tokens immediately after the persistent prefix. Preprint equation 22 puts retrievals before the real block. | Four persistent tokens followed by interleaved retrieval and real-token pairs. Each real token can see only retrievals computed from inputs received so far. |
| Context sizes | 128 persistent tokens, 256 memory tokens, 2,048-token sliding window where used (Appendix E.1) | Four persistent tokens, one retrieved token per real token, ordinary decoder window of 512 |
| Memory updates | Width-four causal convolution (§3.3), input-dependent per-layer parameters and channel-wise forgetting (Appendices B and F, equation 3) | Width-three convolution, scalar forgetting, momentum and step-size gates shared by both matrices |
| Training | Train the decoder and neural memory together, then fine-tune MAC on BABILong (Appendix G.1) | Freeze the pretrained Qwen2.5-1.5B-Instruct decoder and fit one memory adapter at layer zero |
| Memory placement | Titans replaces attention in every block (§3.3) | Every block for fresh scratch models; chosen layers for Qwen |
| Starting memory | Not specified; memory weights are optimized in the inner loop (§2.1) | Fixed random matrices, stored and never outer-trained |

The published gate combines attention with a memory read. The identity-centered
multiplier in the Qwen retrofit preserves pretrained attention at a zero read.
The paper does not specify the forget gate's starting value. Scratch models use the same
65,536-token half-life, because faster initial forgetting made gradients overflow over a
4,096-token block (see [architecture](architecture.md)).
Both that multiplier and the initial forget half-life are engineering choices for
this frozen decoder. The architecture differences above have not been isolated
as causes of the benchmark scores.

## Associative update implementation

The equation numbers in the following table refer to the December 2024 preprint.
The operations live in [the Titans method](../titans/methods/titans.py).

| Paper component | Implementation | Evidence |
| --- | --- | --- |
| Associative squared-error objective, eq. 12 | Residual GELU MLP with internal LayerNorm, **summed** squared error | Independent autograd oracle and finite differences |
| Forgetting and momentum, eqs. 13–14 | Input-dependent alpha, eta and theta; independent fast weights and momentum per stream | Final matrices and outer derivatives compared with literal recurrence |
| Chunk-start gradients, §3.2 | All gradients in a write chunk evaluated at its initial weights | Oracle evaluates each token's gradient separately at those weights |
| Retrieval, eq. 15 | Forward pass through committed fast weights | Read-only policy and source-preservation tests |
| Persistent inputs, §3.3 | Learned prefix embeddings with retained attention KV | Bounded-cache, checkpoint and causality tests |
| Gated memory, §4.2 | Add a normalized, projected memory branch to the host's attention residual | Explicit retrofit choice; stock Llama/Qwen2 equivalence when disabled |

Explicit QA feedback updates through `learn` are an optional extension. They
change the active memory or shared parameters according to the supplied update
policy and are not part of the paper-aligned associative recurrence below.

## Exact recurrence and optimized chunks

For each token, the core rule is

```text
loss_i = ||MLP(M_start, key_i) - value_i||²
S_i    = eta_i * S_(i-1) - theta_i * gradient(loss_i)
M_i    = (1 - alpha_i) * M_(i-1) + S_i
```

With `chunk_size=1`, `M_start` is the preceding token's updated memory.
With larger chunks, `M_start` stays fixed through that chunk, following §3.2.
The two settings are different learning trajectories. Increasing chunk size
is an algorithmic choice as well as a performance setting.

`chunk_update` reduces the gradients with two scalar coefficient sequences.
Writing `b_i = 1 - alpha_i` and `g_i = gradient(loss_i)`, the final state is

```text
S_n = product(eta) * S_0 - sum_i theta_i * product_(j>i)(eta_j) * g_i
M_n = product(b) * M_0 + eta_0 * h_0 * S_0 - sum_i theta_i * h_i * g_i
h_(n-1) = 1
h_i = product_(j>i)(b_j) + eta_(i+1) * h_(i+1)
```

The implementation computes suffix products without division, so gates equal to
zero remain valid. A parallel affine scan computes `h`. Analytic MLP derivatives
then reduce the two weighted gradient sums with batched matrix multiplications.
It never allocates a `[batch, tokens, number_of_memory_parameters]` gradient tensor.
Ordinary differentiation through these expressions preserves outer gradients.
The squared-error gradient includes the factor of two from eq. 12; the learning
rate is consequently calibrated to that convention.

## Forgetting under LayerNorm, and the optional anchored rule

The paper's forgetting multiplies the memory matrices by `1 - alpha` (eq. 13), and its
memory ends in LayerNorm. LayerNorm ignores the scale of its input, so a uniform shrink
by `c` leaves reads almost unchanged while the write gradient grows by `1/c`. A later
write then acts like a step of size `theta / c²`. In a controlled check with 64 stored
pairs, shrinking both matrices to half kept the stored error at 9.4 (blank memory: 250),
but one further 16-token write raised it to 72, against 16 without the shrink. The
paper's channel-wise, per-layer forget gates are not implemented here; a scalar gate is
the worst case, because uniform shrinking is exactly the direction LayerNorm ignores.

`TitansConfig(forget_target="initial")` selects a different rule, which is **not** in
the paper and is off by default:

```text
M_i = (1 - alpha_i) * M_(i-1) + alpha_i * M_init + S_i
```

`M_init` is the fixed starting memory. Over a chunk the retained part becomes
`c * M + (1 - c) * M_init` with `c = product(1 - alpha)`. The matrices keep their scale,
so later writes are not amplified, and the function fades toward the starting one.

## Retrieval and integration choices

Reads use the last **completed** write chunk. A partial chunk retains keys, values
and gates across calls and document boundaries. Questions can therefore arrive
while a chunk is incomplete. `read_only` reads the committed memory; `temporary`
can complete the pending chunk on its disposable branch. Neither policy modifies
the source stream. The local attention window covers recent tokens independently.

The host uses Llama/Qwen MLP, normalization and rotary embedding operations.
Their parameters can train jointly in scratch pretraining. A sigmoid gate controls the added memory residual. Memory QKV uses
causal depthwise convolution, SiLU, and L2-normalized queries and keys. Persistent
prefix tokens do not write into fast memory. These choices define this retrofit;
they should be held fixed when comparing memory-update algorithms.

`prefill_chunk_size` controls host-model work blocks independently of memory
`chunk_size`. Changing prefill splitting preserves the computation within floating
point tolerance; changing the memory chunk size changes the update rule.

## What verification establishes

The CPU suite compares depths 1–3, ordinary and extreme gates, nonzero momentum,
outer derivatives, causality, arbitrary input splits, deep cloning, training
budgets and checkpoint round trips. Compiled kernels are checked separately
against the same autograd oracle. A CPU test compares cached SDPA outputs and gradients with an explicit per-query
softmax over the visible keys. GPU checks compare Liger losses and gradients with PyTorch. The streaming tests cover
state isolation and the write and segment boundaries.

These checks establish numerical and API contracts for the tested configurations.
They do not establish learned long-document recall. That requires post-training
and held-out streams containing new facts, conflicting updates, distractors and
unanswerable questions. Score each question against the documents available at
its checkpoint. Keep answers out of the committed stream and report ingestion
cost, generation cost and memory use alongside accuracy. Local attention across
multiple layers can carry information beyond one layer's window, so a single
window-length distractor gap does not by itself isolate neural memory.


## Memory network used by fresh models

Fresh built-in memories use the network described in the published paper's
[section 3.3](https://proceedings.neurips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf).

```text
M(x) = x + LayerNorm(W_out GELU(W_in x))
```

The default has two matrices and fourfold hidden expansion, giving
128 -> 512 -> 128 at the default memory width. An explicit
`memory_hidden_dim` or `memory_depth` still selects the requested dimensions.
LayerNorm is non-affine with epsilon 1e-5, an explicit implementation choice
where the paper leaves those details unspecified. The existing projected,
normalized and gated readout remains outside this fast-memory function.

Both retrieval and the associative write loss use this same network.
The analytic write derivative includes exact GELU and LayerNorm derivatives;
outer differentiation passes through the resulting write. Eager and compiled
kernels share this definition. The query/key/value preprocessing still uses its
causal convolution and SiLU activation.

New checkpoints record `memory_variant="paper"` in each built-in memory config.
Historical checkpoints missing this field load as `"legacy"` and retain their
saved dimensions and SiLU network. Selecting `memory_variant="legacy"` explicitly
also supports controlled comparisons. The low-level numerical kernels retain
their historical default and select the new network with `paper=True`.

The published training lengths do not establish our gradient-cut policy. The
library's unroll, prefix-refresh and episode reset/carry rules are documented in
[pretraining](pretraining.md).
