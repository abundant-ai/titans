"""Manually invoked CUDA inference checks; excluded from default pytest and CI."""

import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from examples.linear_memory import LinearMemory
from tests.support.memory import case
from titans import (
    AnswerConfig,
    ConnectionFactory,
    ContinualModel,
    Document,
    Question,
    RuntimeConfig,
    TitansConfig,
    TitansModel,
    residual_connection,
    titans,
    titans_mac_connection,
)
from titans.methods.titans import NeuralMemory, chunk_update
from titans.optim.gpu_ops import liger_norm, liger_rotary
from titans.optim.kernels import compiled_anchored_chunk_update, compiled_chunk_update
from titans.runtime.model import ROTARY_FLOAT32_LIMIT

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA GPU")


@pytest.mark.parametrize("connection", [titans_mac_connection, residual_connection], ids=["mac", "residual"])
@pytest.mark.parametrize("method", ["titans", "linear"])
@torch.no_grad()
def test_generic_cuda_inference_and_restore(
    tiny_model: TitansModel, method: str, connection: ConnectionFactory, tmp_path: Path,
) -> None:
    """Exercise both method protocols with streaming, isolated QA and checkpoint restore.

    Args:
        tiny_model: Offline Llama/Qwen architecture and tokenizer fixture.
        method: Titans or a structurally independent linear memory method.
        connection: Built-in wiring used by both the original and restored stream.
        tmp_path: Temporary directory for an untrained checkpoint round trip.
    """
    backbone = type(tiny_model.backbone)(type(tiny_model.backbone.config)(
        vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, eos_token_id=2,
    )).to(device="cuda", dtype=torch.bfloat16)
    settings = RuntimeConfig(memory_layers=(0, 1), attention_window=16, persistent_tokens=2,
                             compile_kernels=False, use_liger=True, prefill_chunk_size=16)
    factory = (titans(TitansConfig(memory_dim=8, memory_hidden_dim=16, chunk_size=4,
                                  compile_kernels=False)) if method == "titans" else LinearMemory)
    model = ContinualModel(backbone, tiny_model.tokenizer, settings, memory_factory=factory,
                           connection_factory=connection)
    parameters = [parameter.clone() for parameter in model.parameters()]
    state = model.start_stream()
    for index in range(3):
        model.ingest(Document(str(index), "Alice lives in Paris " * 8), state)
    assert state.documents_seen == 3 and state.tokens_processed > settings.attention_window
    source = model.clone_state(state)
    prediction = model.answer(Question("q", "Where Alice lives ?"), state,
                              AnswerConfig(max_new_tokens=3))
    assert isinstance(prediction.text, str)
    assert state.tokens_processed == source.tokens_processed
    for layer, component in state.memory.items():
        for actual, expected in zip(component.tensors(), source.memory[layer].tensors(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert bool(torch.isfinite(actual).all().item())
    for layer, cache in state._attention.items():
        retained = (2 * (state.tokens_processed % settings.mac_segment_length)
                    if connection is titans_mac_connection else settings.attention_window - 1)
        assert cache.keys.shape[2] == settings.persistent_tokens + retained
        torch.testing.assert_close(cache.keys, source._attention[layer].keys, rtol=0, atol=0)
    fork = model.clone_state(state)
    model.ingest(Document("new", "Alice lives in Rome"), fork)
    assert fork.documents_seen == 4 and state.documents_seen == 3
    assert any(not torch.equal(actual, old)
               for layer, component in fork.memory.items()
               for actual, old in zip(component.tensors(), state.memory[layer].tensors(), strict=True))
    for actual, expected in zip(model.parameters(), parameters, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    checkpoint = model.save_pretrained(tmp_path / "untrained")
    restored = ContinualModel.load_pretrained(checkpoint, memory_factory=factory,
                                              device="cuda", dtype=torch.bfloat16)
    expected = model._forward_tokens([7, 10, 13], model.start_stream())
    actual = restored._forward_tokens([7, 10, 13], restored.start_stream())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_liger_norm_preserves_output_and_input() -> None:
    """The Liger normalization path must not modify shared residual storage."""
    hidden = torch.randn(1, 7, 128, device="cuda", dtype=torch.float32)
    weight = torch.randn(128, device="cuda")
    original = hidden.detach().clone()
    actual = liger_norm(hidden, weight, 1e-5)
    expected = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + 1e-5) * weight
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(hidden, original, rtol=0, atol=0)


@torch.no_grad()
def test_liger_rotary_matches_llama() -> None:
    """Fused grouped-query rotary outputs must match the host operation."""
    query = torch.randn(1, 4, 7, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 7, 64, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(1, 7, 32, device="cuda")
    angles = torch.cat((angles, angles), -1)
    cosine, sine = angles.cos().bfloat16(), angles.sin().bfloat16()
    expected = apply_rotary_pos_emb(query.clone(), key.clone(), cosine, sine)
    actual = liger_rotary(query, key, cosine, sine)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("paper", [False, True], ids=["legacy", "paper"])
@torch.no_grad()
def test_cuda_compiled_memory_matches_eager(paper: bool) -> None:
    """Compare compiled test-time transitions for both supported memory networks.

    Args:
        paper: Use the residual GELU/LayerNorm network instead of legacy SiLU.
    """
    raw = case(2, 7)
    weights = tuple(w.detach().float().cuda() for w in raw[0])
    momentum = tuple(w.detach().float().cuda() for w in raw[1])
    operands = tuple(t.detach().float().cuda() for t in raw[2:])
    actual = compiled_chunk_update(weights, momentum, *operands, paper=paper)
    expected = chunk_update(weights, momentum, *operands, paper=paper)
    for got, want in zip(actual[0] + actual[1], expected[0] + expected[1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("variant", ["legacy", "paper"])
@torch.no_grad()
def test_qwen_memory_jit_matches_eager(dtype: torch.dtype, variant: str) -> None:
    """Compare Qwen-width prefill and decode against eager and an FP32 reference.

    BF16 projection kernels can round differently before their outputs enter the
    FP32 memory update. The residual LayerNorm network amplifies those differences
    over repeated writes. Keep strict FP32 checks and compare both BF16 paths to
    the same full-precision calculation with identical stored weights and inputs.

    Args:
        dtype: Projection storage and input dtype; fast weights remain FP32.
        variant: Legacy SiLU or paper residual GELU/LayerNorm memory network.
    """
    torch.compiler.reset()
    torch.manual_seed(38)
    settings = TitansConfig(memory_dim=64, memory_hidden_dim=128, compile_kernels=True,
                            memory_variant=variant)
    actual = NeuralMemory(1536, settings).to(device="cuda", dtype=dtype)
    expected = NeuralMemory(1536, replace(settings, compile_kernels=False)).to(
        device="cuda", dtype=dtype,
    )
    actual.gates.weight.normal_(std=0.01)
    actual.mix_gate.weight.normal_(std=0.01)
    expected.load_state_dict(actual.state_dict())
    reference = copy.deepcopy(expected).float()
    try:
        first, second, third = actual.initial_state(), expected.initial_state(), reference.initial_state()
        for count in (4, 256, 1, 1):
            hidden = torch.randn(1, count, 1536, device="cuda", dtype=dtype)
            got, want = actual(hidden, first), expected(hidden, second)
            exact = reference(hidden.float(), third)
            if dtype == torch.float32:
                torch.testing.assert_close(got, want, rtol=0.002, atol=0.0002)
                for a, b in zip(first.tensors(), second.tensors(), strict=True):
                    torch.testing.assert_close(a, b, rtol=0.002, atol=0.0002)
            else:
                torch.testing.assert_close(got, want, rtol=0.04, atol=0.002)
                # Two percent is a norm-wise BF16 error budget, not a per-element
                # relative error at near-zero weights. The FP32 and fixed-operand
                # checks above separately constrain the transition mathematics.
                for output in (got, want):
                    assert (output.float() - exact).norm() <= 0.02 * exact.norm().clamp_min(1e-12)
                for state in (first, second):
                    for a, b in zip(state.tensors(), third.tensors(), strict=True):
                        assert a.isfinite().all()
                        assert (a.float() - b).norm() <= 0.02 * b.norm().clamp_min(1e-12)
                for a, b in zip(first.weights, second.weights, strict=True):
                    assert (a - b).abs().max() < 0.001
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("paper", [False, True], ids=["legacy", "paper"])
@torch.no_grad()
def test_cuda_anchored_compiled_memory_matches_eager(paper: bool) -> None:
    """Compare the compiled anchored forgetting kernel with eager execution on CUDA.

    Args:
        paper: Use the residual GELU/LayerNorm network instead of legacy SiLU.
    """
    raw = case(2, 7)
    weights = tuple(w.detach().float().cuda() for w in raw[0])
    momentum = tuple(w.detach().float().cuda() for w in raw[1])
    operands = tuple(t.detach().float().cuda() for t in raw[2:])
    generator = torch.Generator().manual_seed(11)
    anchor = tuple(torch.randn(1, *w.shape[1:], generator=generator).cuda() for w in weights)
    try:
        actual = compiled_anchored_chunk_update(weights, momentum, *operands, paper=paper,
                                                anchor=anchor)
        expected = chunk_update(weights, momentum, *operands, paper=paper, anchor=anchor)
        for got, want in zip(actual[0] + actual[1], expected[0] + expected[1], strict=True):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
        plain = chunk_update(weights, momentum, *operands, paper=paper)
        assert any(not torch.allclose(a, b) for a, b in zip(expected[0], plain[0], strict=True))
    finally:
        torch.compiler.reset()


def _cuda_mac_model(tiny_model: TitansModel, **options: object) -> TitansModel:
    """Build a small FP32 MAC model on CUDA with one ordinary sliding-attention layer.

    Args:
        tiny_model: Offline architecture and tokenizer fixture.
        options: Configuration overrides.

    Returns:
        A two-layer decoder with memory at layer zero and eight-token MAC segments.
    """
    torch.manual_seed(5)
    backbone = type(tiny_model.backbone)(type(tiny_model.backbone.config)(
        vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, eos_token_id=2,
    )).to(device="cuda", dtype=torch.float32)
    settings = {"memory_dim": 8, "memory_hidden_dim": 16, "chunk_size": 4, "memory_layers": (0,),
                "attention_window": 16, "persistent_tokens": 2, "mac_segment_length": 8,
                "compile_kernels": False, **options}
    return TitansModel(backbone, tiny_model.tokenizer, TitansConfig(**settings))


@torch.no_grad()
def test_cuda_rotary_is_exact_and_offset_independent(tiny_model: TitansModel) -> None:
    """Rotary tables stay exact at any stream position, so a constant shift is invisible.

    Args:
        tiny_model: Offline architecture and tokenizer fixture.
    """
    model = _cuda_mac_model(tiny_model, persistent_tokens=0)
    rope = model.backbone.model.rotary_emb
    reference = torch.zeros(1, 1, 4, device="cuda")
    cos, sin = model._rotary(reference, 1000, 64)
    host = rope(reference, torch.arange(1000, 1064, device="cuda")[None])
    torch.testing.assert_close(cos, host[0], rtol=0, atol=0)
    torch.testing.assert_close(sin, host[1], rtol=0, atol=0)
    frequencies = rope.inv_freq.float().double()
    worst_host = worst_fixed = 0.0
    for position in (ROTARY_FLOAT32_LIMIT, 10_000_001, 2**24 + 1, 2**30 + 3):
        angles = (torch.tensor([position, position + 1], dtype=torch.float64, device="cuda")[:, None]
                  * frequencies)
        expected = torch.cat((angles, angles), dim=-1)[None]
        cos, sin = model._rotary(reference, position, 2)
        worst_fixed = max(worst_fixed, (cos.double() - expected.cos()).abs().max().item(),
                          (sin.double() - expected.sin()).abs().max().item())
        stock = rope(reference, torch.tensor([[position, position + 1]], device="cuda"))
        worst_host = max(worst_host, (stock[0].double() - expected.cos()).abs().max().item())
        assert not torch.equal(cos[0, 0], cos[0, 1])
    print(f"rotary table error: host float32 {worst_host:.3e}, float64 path {worst_fixed:.3e}")
    assert worst_fixed < 1e-6 < worst_host
    tokens = [7 + (5 * index) % 100 for index in range(24)]

    def run(offset: int) -> torch.Tensor:
        state = model._new_state()
        state._position = offset
        return model._forward_tokens(tokens, state)

    base = run(0)
    for offset in (8000, 2**26, 2**40):
        torch.testing.assert_close(run(offset), base, rtol=0, atol=1e-5)


@torch.no_grad()
def test_cuda_segment_reads_continue_their_own_history(
    tiny_model: TitansModel, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On CUDA a new MAC segment's retrieval reads continue earlier layer inputs.

    Args:
        tiny_model: Offline architecture and tokenizer fixture.
        monkeypatch: Records each projection call.
    """
    import titans.optim.kernels as kernels

    model = _cuda_mac_model(tiny_model)
    memory = model.memories["0"]
    calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    original = kernels.project_tokens

    def spy(hidden: torch.Tensor, tail: torch.Tensor, *rest: object) -> tuple[torch.Tensor, ...]:
        calls.append((hidden.clone(), tail.clone()))
        return original(hidden, tail, *rest)

    monkeypatch.setattr(kernels, "project_tokens", spy)
    state = model._new_state()
    calls.clear()
    tokens = [7 + (5 * index) % 100 for index in range(20)]
    whole = model._forward_tokens(tokens, state)
    assert [hidden.shape[1] for hidden, _ in calls] == [8, 8, 8, 8, 4, 4]
    for segment in (1, 2):
        earlier_inputs = memory.qkv(calls[2 * segment - 2][0]).transpose(1, 2)[..., -2:]
        earlier_attention = memory.qkv(calls[2 * segment - 1][0]).transpose(1, 2)[..., -2:]
        torch.testing.assert_close(calls[2 * segment][1], earlier_inputs, rtol=0, atol=0)
        assert not torch.allclose(calls[2 * segment][1], earlier_attention)
    monkeypatch.setattr(kernels, "project_tokens", original)
    split = model._new_state()
    pieces = torch.cat([model._forward_tokens(tokens[a:b], split)
                        for a, b in ((0, 5), (5, 12), (12, 20))], dim=1)
    torch.testing.assert_close(pieces, whole, rtol=1e-4, atol=1e-5)
