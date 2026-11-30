"""Regression tests for the paper-alignment fixes.

Covered here: retrieval read history across MAC segments, rotary precision at large
stream positions, forgetting toward the starting weights, memory in every scratch
block, and starting weights that only the inner write rule shapes.
"""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import LlamaForCausalLM

import titans.optim.kernels as kernels
import titans.runtime.model as runtime
from tests.support.memory import case
from tests.support.reference import reference_chunk
from titans import (
    Document,
    Question,
    RuntimeConfig,
    TitansConfig,
    TitansModel,
    TrainingConfig,
    TrainingEpisode,
    TrainingQuestion,
)
from titans.methods.titans import (
    NeuralMemory,
    PretrainedMACConnection,
    TitansMACConnection,
    chunk_update,
    mlp,
    titans_mac_connection,
)
from titans.optim.kernels import compiled_anchored_chunk_update
from titans.runtime.backbones import scratch_config, validate_backbone
from titans.runtime.model import ROTARY_FLOAT32_LIMIT
from titans.training.pretraining import _prepare_next_block

# Twenty ids inside the fixture's 26-word vocabulary.
TOKENS = [3 + (5 * index) % 23 for index in range(20)]


def mac_model(tiny_model: TitansModel, **options: object) -> TitansModel:
    """Build a one-layer MAC model with eight-token segments on the offline decoder.

    Args:
        tiny_model: Fixture supplying the backbone and tokenizer.
        options: Configuration overrides.

    Returns:
        A model whose second decoder layer is ordinary sliding attention.
    """
    settings = {"mac_segment_length": 8, "chunk_size": 4, "memory_layers": (0,), **options}
    return TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                       replace(tiny_model.config, **settings))


# ---------------------------------------------------------------- read history (A)


@pytest.mark.parametrize("history", ["cursor", "live"])
def test_segment_reads_continue_their_own_history(
    tiny_model: TitansModel, monkeypatch: pytest.MonkeyPatch, history: str,
) -> None:
    """A new segment's retrieval reads see earlier layer inputs, not attention outputs.

    Args:
        tiny_model: Offline decoder and tokenizer.
        monkeypatch: Records every projection call.
        history: Read-history mode; "live" must reproduce the earlier behavior.
    """
    model = mac_model(tiny_model, mac_read_history=history)
    memory = model.memories["0"]
    calls: list[tuple[Tensor, Tensor]] = []
    original = kernels.project_tokens

    def spy(hidden: Tensor, tail: Tensor, *rest: object) -> tuple[Tensor, ...]:
        calls.append((hidden.detach().clone(), tail.detach().clone()))
        return original(hidden, tail, *rest)

    monkeypatch.setattr(kernels, "project_tokens", spy)
    with torch.no_grad():
        state = model._new_state()
        calls.clear()
        model._forward_tokens(TOKENS, state)
    # Blocks of 8, 8 and 4 tokens; each makes one read call, then one write call.
    assert [hidden.shape[1] for hidden, _ in calls] == [8, 8, 8, 8, 4, 4]
    assert torch.count_nonzero(calls[0][1]) == 0

    def projected(hidden: Tensor) -> Tensor:
        return memory.qkv(hidden).transpose(1, 2)[..., -2:]

    for segment in (1, 2):
        read_tail = calls[2 * segment][1]
        earlier_inputs = projected(calls[2 * segment - 2][0])
        earlier_attention = projected(calls[2 * segment - 1][0])
        expected, other = ((earlier_inputs, earlier_attention) if history == "cursor"
                           else (earlier_attention, earlier_inputs))
        torch.testing.assert_close(read_tail, expected, rtol=0, atol=0)
        assert not torch.allclose(read_tail, other)


def test_retired_cursor_survives_branching_and_truncation(tiny_model: TitansModel) -> None:
    """A stream cut or branched exactly at a segment boundary keeps its read history.

    Args:
        tiny_model: Offline decoder and tokenizer.
    """
    model = mac_model(tiny_model)
    for parameter in model.shared_parameters():
        parameter.requires_grad_(True)
    state = model._new_state()
    first = model._forward_tokens(list(range(7, 15)), state)
    assert not state._retrieval and set(state._retired) == {0}
    assert state._retired[0].conv_tail.requires_grad
    first.sum().backward()
    # The next block must not reach back into the freed graph of the finished segment.
    state._detach()
    assert not any(t.requires_grad for t in state._retired[0].tensors())
    branch = model.clone_state(state)
    assert branch._retired[0].conv_tail is not state._retired[0].conv_tail
    torch.testing.assert_close(branch._retired[0].conv_tail, state._retired[0].conv_tail,
                               rtol=0, atol=0)
    model.zero_grad(set_to_none=True)
    second = model._forward_tokens(list(range(15, 23)), state)
    second.sum().backward()
    assert model.memories["0"].qkv.weight.grad is not None
    with torch.no_grad():
        again = model._forward_tokens(list(range(15, 23)), branch)
    torch.testing.assert_close(again, second.detach(), rtol=1e-5, atol=1e-6)


def test_read_history_checkpoint_gate(tiny_model: TitansModel, tmp_path: Path) -> None:
    """New checkpoints record cursor history; files without the key keep live history.

    Args:
        tiny_model: Offline decoder and tokenizer.
        tmp_path: Temporary checkpoint directory.
    """
    model = mac_model(tiny_model)
    path = model.save_pretrained(tmp_path / "new")
    metadata = json.loads((path / "titans.json").read_text())
    assert metadata["format_version"] == 6
    assert metadata["config"]["mac_read_history"] == "cursor"
    restored = TitansModel.load_pretrained(path)
    assert restored.config.mac_read_history == "cursor"
    assert restored.memories["0"].config.mac_read_history == "cursor"

    metadata["format_version"] = 5
    for options in (metadata["config"], *metadata["builtin_memory_configs"].values()):
        options.pop("mac_read_history")
    (path / "titans.json").write_text(json.dumps(metadata))
    older = TitansModel.load_pretrained(path)
    assert older.config.mac_read_history == "live"
    assert older.memories["0"].config.mac_read_history == "live"
    override = TitansModel.load_pretrained(path).config
    assert TitansModel.load_pretrained(
        path).config == override  # deterministic restoration
    explicit = runtime.ContinualModel.load_pretrained(
        path, config=replace(tiny_model.config, memory_layers=(0,), mac_read_history="cursor"))
    assert explicit.config.mac_read_history == "live"
    with pytest.raises(ValueError, match="mac_read_history"):
        RuntimeConfig(mac_read_history="segment")


# ------------------------------------------------------------- rotary precision (B)


def test_rotary_tables_match_host_below_limit_and_stay_exact_above(
    tiny_model: TitansModel,
) -> None:
    """The helper equals the host module below the limit and float64 phases above it.

    Args:
        tiny_model: Offline decoder supplying the rotary module.
    """
    rope = tiny_model.backbone.model.rotary_emb
    reference = torch.zeros(1, 1, 4)
    cos, sin = tiny_model._rotary(reference, 1000, 64)
    host_cos, host_sin = rope(reference, torch.arange(1000, 1064)[None])
    torch.testing.assert_close(cos, host_cos, rtol=0, atol=0)
    torch.testing.assert_close(sin, host_sin, rtol=0, atol=0)

    # A block that straddles the limit equals the two halves computed separately.
    start = ROTARY_FLOAT32_LIMIT - 5
    whole = tiny_model._rotary(reference, start, 12)
    left = tiny_model._rotary(reference, start, 5)
    right = tiny_model._rotary(reference, ROTARY_FLOAT32_LIMIT, 7)
    for table, low, high in zip(whole, left, right, strict=True):
        torch.testing.assert_close(table, torch.cat((low, high), dim=1), rtol=0, atol=0)
    torch.testing.assert_close(left[0], rope(reference, torch.arange(start, start + 5)[None])[0],
                               rtol=0, atol=0)

    frequencies = rope.inv_freq.float().double()
    for position in (ROTARY_FLOAT32_LIMIT, 10_000_001, 2**24 + 1, 2**30 + 3):
        cos, sin = tiny_model._rotary(reference, position, 2)
        angles = torch.tensor([position, position + 1], dtype=torch.float64)[:, None] * frequencies
        expected = torch.cat((angles, angles), dim=-1)[None]
        torch.testing.assert_close(cos.double(), expected.cos(), rtol=0, atol=1e-6)
        torch.testing.assert_close(sin.double(), expected.sin(), rtol=0, atol=1e-6)
        # Neighbouring tokens stay distinguishable; float32 positions merge past 2**24.
        assert not torch.equal(cos[0, 0], cos[0, 1])
    assert cos.dtype == reference.dtype and cos.shape == (1, 2, 4)


def test_predictions_do_not_depend_on_stream_offset(tiny_model: TitansModel) -> None:
    """Without a prefix, shifting every position by a constant leaves logits unchanged.

    Args:
        tiny_model: Offline decoder and tokenizer.
    """
    model = mac_model(tiny_model, persistent_tokens=0)
    tokens = list(range(7, 26)) + [7, 9, 11, 13, 8]

    @torch.no_grad()
    def run(offset: int) -> Tensor:
        state = model._new_state()
        state._position = offset
        return model._forward_tokens(tokens, state)

    reference = run(0)
    for offset in (8 * 1000, ROTARY_FLOAT32_LIMIT - 8, 2**26, 2**40):
        torch.testing.assert_close(run(offset), reference, rtol=0, atol=2e-6)


# --------------------------------------------------- forgetting toward the start (C)


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("extreme_gates", [False, True])
def test_anchored_update_matches_literal_recurrence(
    paper: bool, depth: int, extreme_gates: bool,
) -> None:
    """Optimized anchored forgetting equals the tokenwise rule, including outer gradients.

    Args:
        paper: Whether to use the residual GELU/LayerNorm memory.
        depth: Number of matrices in the memory network.
        extreme_gates: Whether gates include exact zeros and ones.
    """
    inputs = case(depth, 7, extreme_gates=extreme_gates)
    generator = torch.Generator().manual_seed(depth)
    anchor = tuple(torch.randn(1, *w.shape[1:], generator=generator, dtype=w.dtype)
                   .requires_grad_() for w in inputs[0])
    leaves = inputs[0] + inputs[1] + inputs[2:] + anchor
    actual = chunk_update(*inputs, paper=paper, anchor=anchor)
    expected = reference_chunk(*inputs, paper=paper, anchor=anchor)
    for got, want in zip(actual[0] + actual[1], expected[0] + expected[1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)
    actual_gradients = torch.autograd.grad(
        sum(t.square().sum() for t in actual[0] + actual[1]), leaves, retain_graph=True)
    expected_gradients = torch.autograd.grad(
        sum(t.square().sum() for t in expected[0] + expected[1]), leaves)
    for got, want in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-8)
    # Without an anchor the kernel is the original rule, bit for bit.
    plain = chunk_update(*inputs, paper=paper)
    for got, want in zip(plain[0], reference_chunk(*inputs, paper=paper)[0], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)


def test_anchor_is_an_exact_fixed_point_and_compiles() -> None:
    """Weights equal to the anchor stay there without writes; compiled matches eager."""
    weights, momentum, keys, values, alpha, eta, theta = case(2, 7)
    anchor = tuple(w.detach().clone() for w in weights)
    still = tuple(torch.zeros_like(m) for m in momentum)
    result, _ = chunk_update(weights, still, keys, values, alpha, eta, torch.zeros_like(theta),
                             paper=True, anchor=anchor)
    for got, want in zip(result, anchor, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)

    inputs = case(2, 7)
    eager = chunk_update(*inputs, paper=True, anchor=anchor)
    compiled = compiled_anchored_chunk_update(*inputs, paper=True, anchor=anchor)
    for got, want in zip(compiled[0] + compiled[1], eager[0] + eager[1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-9)


def test_forgetting_toward_start_forgets_in_function_space(tmp_path: Path) -> None:
    """Shrinking toward zero keeps stored pairs; fading toward the start releases them.

    Args:
        tmp_path: Unused; keeps the signature uniform with checkpoint tests.
    """
    torch.manual_seed(0)
    memory = NeuralMemory(32, TitansConfig(memory_dim=16, memory_layers=(0,))).double()
    start = memory._starting_weights()
    keys = F.normalize(torch.randn(1, 32, 16, dtype=torch.float64), dim=-1)
    targets = torch.randn(1, 32, 16, dtype=torch.float64)
    values = keys + targets - targets.mean(-1, keepdim=True)
    weights = tuple(w.clone() for w in start)
    zero = torch.zeros(1, 16, dtype=torch.float64)
    for _ in range(40):
        for chunk in (slice(0, 16), slice(16, 32)):
            weights, _ = chunk_update(weights, tuple(torch.zeros_like(w) for w in weights),
                                      keys[:, chunk], values[:, chunk], zero, zero,
                                      torch.full_like(zero, 0.002), paper=True)

    def loss(matrices: tuple[Tensor, ...]) -> float:
        return (mlp(matrices, keys, paper=True) - values).square().sum(-1).mean().item()

    blank, stored = loss(start), loss(weights)
    assert stored < 0.5 * blank
    halved = tuple(0.5 * w for w in weights)
    faded = tuple(0.5 * w + 0.5 * s for w, s in zip(weights, start, strict=True))
    gap = blank - stored
    # Decay toward zero leaves most of the stored function in place.
    assert loss(halved) < stored + 0.15 * gap
    # Decay toward the start gives up a real share of what was stored.
    assert loss(faded) > stored + 0.3 * gap
    assert loss(faded) - stored > 3 * (loss(halved) - stored)

    # The module applies the same rule: a full forget gate returns to the start.
    for target, expected in (("initial", start), ("zero", tuple(torch.zeros_like(w) for w in start))):
        module = NeuralMemory(32, TitansConfig(memory_dim=16, memory_layers=(0,),
                                               forget_target=target)).double()
        module.load_state_dict(memory.state_dict())
        with torch.no_grad():
            module.gates.bias.copy_(torch.tensor([40.0, -40.0, -40.0], dtype=torch.float64))
            state = module.initial_state()
            module.transition(torch.randn(1, 16, 32, dtype=torch.float64), state)
        for got, want in zip(state.weights, expected, strict=True):
            torch.testing.assert_close(got, want.expand_as(got), rtol=0, atol=1e-9)
    assert math.isfinite(stored)


def test_forget_target_is_validated_and_persisted(tiny_model: TitansModel, tmp_path: Path) -> None:
    """The option round-trips through a checkpoint and defaults to the paper's rule.

    Args:
        tiny_model: Offline decoder and tokenizer.
        tmp_path: Temporary checkpoint directory.
    """
    assert TitansConfig().forget_target == "zero"
    with pytest.raises(ValueError, match="forget_target"):
        TitansConfig(forget_target="start")
    model = mac_model(tiny_model, forget_target="initial")
    with torch.no_grad():
        # A visible forget gate; the pretrained default forgets too slowly to notice here.
        model.memories["0"].gates.bias[0] = 1.0
    path = model.save_pretrained(tmp_path / "anchored")
    restored = TitansModel.load_pretrained(path)
    assert restored.memories["0"].config.forget_target == "initial"
    tokens = TOKENS
    with torch.no_grad():
        expected = model._forward_tokens(tokens, model._new_state())
        actual = restored._forward_tokens(tokens, restored._new_state())
        plain = mac_model(tiny_model)
        plain.load_state_dict(model.state_dict())
        different = plain._forward_tokens(tokens, plain._new_state())
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(different, expected, rtol=1e-5, atol=1e-6)


# ------------------------------------------------------ memory in every block (D)


def test_scratch_default_places_memory_in_every_block(
    tiny_model: TitansModel, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A default scratch model has memory and the identity-centered gate in all blocks.

    Args:
        tiny_model: Supplies a local tokenizer; its small architecture is not reused.
        monkeypatch: Restores the real backbone validation that the fixture replaces.
    """
    monkeypatch.setattr(runtime, "validate_backbone", validate_backbone)
    with torch.device("meta"):
        model = TitansModel(LlamaForCausalLM(scratch_config()), tiny_model.tokenizer)
    assert model.backbone_kind == "scratch"
    assert model.config.memory_layers == tuple(range(24))
    assert all(memory.config.memory_layers == tuple(range(24))
               for memory in model.memories.values())
    assert all(type(connection) is PretrainedMACConnection
               for connection in model.connections.values())
    # Slow initial forgetting keeps the matrices' scale through a 4,096-token block.
    assert model.config.initial_forget_half_life == 65_536
    assert all(memory.config.initial_forget_half_life == 65_536
               for memory in model.memories.values())
    assert model.parameter_counts() == {
        "decoder": 679552512, "input_embeddings": 233373696, "output_head": 233373696,
        "neural_memory": 24 * 3284739, "persistent_memory": 6144, "connections": 0,
        "total": 1225139784,
    }
    with torch.device("meta"):
        chosen = TitansModel(LlamaForCausalLM(scratch_config()), tiny_model.tokenizer,
                             TitansConfig(memory_layers=(3, 5)),
                             connection_factory=titans_mac_connection)
    assert chosen.config.memory_layers == (3, 5)
    assert chosen.config.initial_forget_half_life == 65_536
    with torch.device("meta"):
        explicit = TitansModel(LlamaForCausalLM(scratch_config()), tiny_model.tokenizer,
                               TitansConfig(memory_layers=(0,), initial_forget_half_life=500))
    assert explicit.memories["0"].config.initial_forget_half_life == 500
    assert all(type(connection) is TitansMACConnection
               for connection in chosen.connections.values())


def test_pretrained_default_keeps_one_layer_and_checkpoints_are_explicit(
    tiny_model: TitansModel, tmp_path: Path,
) -> None:
    """The Qwen-kind default stays at block zero and saved layers are never implicit.

    Args:
        tiny_model: Offline decoder whose kind the fixture reports as pretrained.
        tmp_path: Temporary checkpoint directory.
    """
    assert RuntimeConfig().memory_layers is None and TitansConfig().memory_layers is None
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        TitansConfig(memory_dim=4, memory_hidden_dim=6, chunk_size=4,
                                     attention_window=8, persistent_tokens=2))
    assert model.config.memory_layers == (0,)
    assert set(model.memories) == {"0"}
    path = model.save_pretrained(tmp_path / "default")
    metadata = json.loads((path / "titans.json").read_text())
    assert metadata["config"]["memory_layers"] == [0]
    assert metadata["builtin_memory_configs"]["0"]["memory_layers"] == [0]
    assert TitansModel.load_pretrained(path).config.memory_layers == (0,)
    with pytest.raises(ValueError, match="outside the backbone"):
        TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                    replace(tiny_model.config, memory_layers=(2,)))


# ------------------------------------------- starting weights stay untrained (E)


def test_starting_weights_are_outside_every_outer_optimizer(
    tiny_model: TitansModel, tmp_path: Path,
) -> None:
    """Training updates projections and gates but never the memory's starting weights.

    Args:
        tiny_model: Offline decoder and tokenizer with two memory layers.
        tmp_path: Temporary checkpoint directory.
    """
    starting = {id(p) for memory in tiny_model.memories.values() for p in memory.initial_weights}
    assert starting and not starting & {id(p) for p in tiny_model.shared_parameters()}
    assert not starting & {id(p) for p in tiny_model.outer_parameters(train_backbone=True)}
    # Even a blanket request for gradients leaves new streams cut from the parameter.
    tiny_model.requires_grad_(True)
    state = tiny_model._new_state()
    assert not any(w.requires_grad for w in state.memory[0].weights)
    tiny_model._forward_tokens([7, 8, 9, 10, 11, 12, 13, 14], state).sum().backward()
    assert all(p.grad is None for memory in tiny_model.memories.values()
               for p in memory.initial_weights)
    assert tiny_model.memories["0"].qkv.weight.grad is not None
    tiny_model.zero_grad(set_to_none=True)

    before = {name: value.detach().clone() for name, value in tiny_model.memories.state_dict().items()}
    keys_before = list(tiny_model.memories.state_dict())
    episode = TrainingEpisode("one", (Document("a", "Alice lives in Paris " * 6),), (
        TrainingQuestion(1, Question("q", "Where Alice lives ?"), "Paris"),
    ))
    for objective in ("language_modeling", "mixed"):
        tiny_model.fit([episode] * 2, TrainingConfig(
            tmp_path / objective, max_tokens=120, sequence_length=32, tokens_per_step=20,
            objective=objective, learning_rate=1e-2,
        ))
    after = tiny_model.memories.state_dict()
    assert list(after) == keys_before
    changed = [name for name in after if not torch.equal(after[name], before[name])]
    assert changed and not any("initial_weights" in name for name in changed)
    for name in after:
        if "initial_weights" in name:
            torch.testing.assert_close(after[name], before[name], rtol=0, atol=0)


def test_saved_starting_weights_load_unchanged(tiny_model: TitansModel, tmp_path: Path) -> None:
    """A checkpoint's starting weights, however obtained, are restored exactly.

    Args:
        tiny_model: Offline decoder and tokenizer.
        tmp_path: Temporary checkpoint directory.
    """
    with torch.no_grad():
        for memory in tiny_model.memories.values():
            for parameter in memory.initial_weights:
                parameter.add_(torch.randn_like(parameter))
    counts = tiny_model.parameter_counts()
    path = tiny_model.save_pretrained(tmp_path / "trained-start")
    restored = TitansModel.load_pretrained(path)
    assert restored.parameter_counts() == counts
    for key, memory in restored.memories.items():
        for got, want in zip(memory.initial_weights, tiny_model.memories[key].initial_weights,
                             strict=True):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
            assert not got.requires_grad


def test_pretraining_blocks_never_reach_the_starting_weights(tiny_model: TitansModel) -> None:
    """Across block boundaries the starting weights have no gradient and do not move.

    Args:
        tiny_model: Offline decoder and tokenizer.
    """
    model = mac_model(tiny_model)
    parameters = model.outer_parameters(train_backbone=True)
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=1e-2)
    start = tuple(p.detach().clone() for p in model.memories["0"].initial_weights)
    state = model._new_state(prefix_hidden_only=True)
    generator = torch.Generator().manual_seed(4)
    for step in range(3):
        if step:
            _prepare_next_block(model, state)
        optimizer.zero_grad(set_to_none=True)
        tokens = torch.randint(3, 26, (1, 17), generator=generator)
        logits = model._forward_embeddings(model.backbone.model.embed_tokens(tokens[:, :-1]), state)
        F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten()).backward()
        assert all(p.grad is None for p in model.memories["0"].initial_weights)
        optimizer.step()
        state._detach()
    for got, want in zip(model.memories["0"].initial_weights, start, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_scratch_gradients_stay_bounded_over_a_long_block(
    tiny_model: TitansModel, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the default slow forgetting, a 2,048-token block keeps finite, moderate gradients.

    With the historical 103-token half-life the same block gave gradient norms above
    1e3 on this model, rising to about 1e12 at 4,096 tokens.

    Args:
        tiny_model: Supplies the offline tokenizer.
        monkeypatch: Reports the small Llama decoder as a scratch backbone.
    """
    from transformers import LlamaConfig

    monkeypatch.setattr(runtime, "validate_backbone", lambda config: "scratch")
    torch.manual_seed(0)
    backbone = LlamaForCausalLM(LlamaConfig(
        vocab_size=26, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
        eos_token_id=2, pad_token_id=0))
    norms = {}
    for half_life in (None, 103):
        torch.manual_seed(1)
        model = TitansModel(backbone, tiny_model.tokenizer, TitansConfig(
            memory_dim=32, persistent_tokens=2, compile_kernels=False,
            initial_forget_half_life=half_life))
        model.train()
        for parameter in model.outer_parameters(train_backbone=True):
            parameter.requires_grad_(True)
        tokens = torch.randint(3, 26, (1, 2049), generator=torch.Generator().manual_seed(2))
        state = model._new_state(prefix_hidden_only=True)
        logits = model._forward_embeddings(model.backbone.model.embed_tokens(tokens[:, :-1]), state)
        F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten()).backward()
        norms[half_life] = sum(p.grad.double().square().sum() for p in model.parameters()
                               if p.grad is not None).sqrt().item()
        backbone.zero_grad(set_to_none=True)
    assert math.isfinite(norms[None]) and norms[None] < 100
    assert norms[103] > 10 * norms[None]
