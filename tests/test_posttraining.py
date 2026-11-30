"""Answer-only masking, continuous memory and fixed FP32 block optimization."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import LlamaForCausalLM

from examples.linear_memory import LinearMemory
from titans import (
    AnswerTokens,
    ContinualModel,
    Document,
    GradientUpdate,
    Observe,
    PostTrainingBlock,
    Question,
    TitansModel,
    TrainingConfig,
    TrainingEpisode,
    TrainingQuestion,
    pack_posttraining,
    posttraining_blocks,
    prepare_answer,
    residual_connection,
    titans_mac_connection,
)
from titans.data.chat import ASSISTANT_TEMPLATE, question_tokens, tokenizer_fingerprint
from titans.runtime.backbones import legacy_scratch_config, scratch_config, validate_backbone
from titans.training.posttraining import answer_loss, forward_tokens
from titans.training.precision import clip_gradients


@pytest.fixture
def chat_model(tiny_model: TitansModel) -> TitansModel:
    """Give an offline model real role delimiters without downloading a tokenizer.

    Args:
        tiny_model: Offline decoder fixture.

    Returns:
        Model with Qwen-style formatting and newly allocated special-token embeddings.
    """
    tokenizer = tiny_model.tokenizer
    tokenizer.add_special_tokens({"additional_special_tokens":
                                  ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]})
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = ASSISTANT_TEMPLATE.replace("{% generation %}", "").replace("{% endgeneration %}", "")
    tiny_model.backbone.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    tiny_model.prompt_format = "qwen_chat_v1"
    return tiny_model


def test_architecture_parameter_counts(tiny_model: TitansModel) -> None:
    """Count the complete proposed default on meta tensors without allocating weights.

    Args:
        tiny_model: Supplies a local tokenizer; its small architecture is not reused.
    """
    assert validate_backbone(legacy_scratch_config()) == "scratch"
    with torch.device("meta"):
        model = TitansModel(LlamaForCausalLM(scratch_config()), tiny_model.tokenizer)
    assert not model.config.compile_kernels
    assert model.parameter_counts() == {
        "decoder": 679552512, "input_embeddings": 233373696, "output_head": 233373696,
        "neural_memory": 3284739, "persistent_memory": 6144, "connections": 0,
        "total": 1149590787,
    }


def test_chat_targets_and_inference_prefix(chat_model: TitansModel) -> None:
    """The last header predicts the first answer; user text never becomes a target.

    Args:
        chat_model: Offline model with explicit role boundaries.
    """
    event = prepare_answer(chat_model.tokenizer, "Where Alice lives ?", "Rome")
    prefix = question_tokens(chat_model.tokenizer, "Where Alice lives ?", "qwen_chat_v1")
    selected = event.next_token_labels[0] != -100
    first = int(selected.nonzero()[0])
    assert first == len(prefix) - 1
    assert event.input_ids[0, :len(prefix)].tolist() == prefix
    assert event.next_token_labels[0, first].item() == chat_model.tokenizer.convert_tokens_to_ids("Rome")
    assert event.next_token_labels[0, selected][-1].item() == chat_model.tokenizer.eos_token_id
    assert selected.sum() == 2
    assert "Answer:" not in chat_model.tokenizer.decode(prefix)


def test_packing_preserves_documents_and_atomic_answers(chat_model: TitansModel) -> None:
    """Split long documents, retaining only their final end marker and a whole QA.

    Args:
        chat_model: Supplies the chat tokenizer.
    """
    ids = torch.full((1, 4100), 10, dtype=torch.long)
    qa = prepare_answer(chat_model.tokenizer, "Where ?", "Paris")
    blocks = list(pack_posttraining([Observe(ids), qa]))
    assert len(blocks) == 2
    assert blocks[0].events[0].token_ids.shape == (1, 4096)
    assert not blocks[0].events[0].document_end
    assert blocks[1].events[0].document_end
    assert blocks[1].events[1] is qa
    with pytest.raises(ValueError, match="complete QA"):
        list(pack_posttraining([AnswerTokens(ids, ids)]))


def test_answer_gradient_reaches_document_writes(chat_model: TitansModel) -> None:
    """Frozen-backbone answer loss reaches earlier writes while QA leaves documents alone.

    Args:
        chat_model: Frozen offline backbone and trainable neural memory.
    """
    chat_model.backbone.requires_grad_(False)
    state = chat_model._new_state()
    forward_tokens(chat_model, torch.tensor([[10, 11, 12, 13] * 2]), state)
    before = [t.detach().clone() for m in state.memory.values() for t in m.tensors()]
    event = prepare_answer(chat_model.tokenizer, "Where Alice lives ?", "Rome")
    # No QA writes: any update-gate gradient must come from document writes.
    loss = answer_loss(chat_model, event, state._copy(), write=False)
    gradient, = torch.autograd.grad(loss.value, chat_model.memories["0"].gates.weight)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    after = [t for m in state.memory.values() for t in m.tensors()]
    for actual, expected in zip(after, before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert state.tokens_processed == 8


@pytest.mark.parametrize("architecture", ["residual", "mac", "linear"])
@pytest.mark.parametrize("train_backbone", [False, True])
def test_fit_blocks_matches_manual_adamw(chat_model: TitansModel, tmp_path: Path,
                                       architecture: str, train_backbone: bool,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Check averaged loss, actual clipping and parameter updates for independent memories.

    Args:
        chat_model: Offline model with chat tokenizer.
        tmp_path: Checkpoint root.
        architecture: Select MAC, residual Titans or an independent recurrent memory.
        train_backbone: Exercise joint training as well as a frozen decoder.
        monkeypatch: Observe the real optimizer step and prohibit runtime tokenization.
    """
    model = chat_model
    if architecture == "linear":
        model = ContinualModel(model.backbone, model.tokenizer, model.config,
                               memory_architecture=LinearMemory, connection_factory=residual_connection)
    elif architecture == "mac":
        model = TitansModel(model.backbone, model.tokenizer,
                            replace(model.config, memory_layers=(0,), mac_segment_length=8),
                            connection_factory=titans_mac_connection)
    reference = copy.deepcopy(model)
    qa = prepare_answer(model.tokenizer, "Where ?", "Rome")
    block = PostTrainingBlock((Observe(torch.tensor([[10, 11, 12, 13] * 2])), qa, qa))
    reference.train()
    reference.backbone.requires_grad_(train_backbone)
    params = reference.outer_parameters(train_backbone=train_backbone)
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    state = reference._new_state(prefix_hidden_only=True)
    forward_tokens(reference, block.events[0].token_ids, state)
    values = []
    for _ in range(2):
        hidden = forward_tokens(reference, qa.input_ids, state._copy())
        logits = reference.backbone.lm_head(hidden).flatten(0, 1)
        values.append(torch.nn.functional.cross_entropy(
            logits, qa.next_token_labels.flatten(), ignore_index=-100, reduction="sum"))
    expected_loss = sum(values) / (2 * (qa.next_token_labels != -100).sum())
    expected_loss.backward()
    clip_gradients(params)
    optimizer.step()
    steps = 0
    step = torch.optim.AdamW.step

    def checked_step(optimizer: torch.optim.AdamW, closure: object = None) -> None:
        """Check that actual gradients are globally clipped before the update."""
        nonlocal steps
        gradients = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        assert torch.stack([g.norm() for g in gradients]).norm() <= 1.000001
        assert all(g.dtype == torch.float32 for g in gradients)
        steps += 1
        step(optimizer)

    def no_encoding(*args: object, **kwargs: object) -> None:
        """Reject any on-the-fly tokenization of pretokenized blocks."""
        raise AssertionError("Training must not tokenize")

    monkeypatch.setattr(torch.optim.AdamW, "step", checked_step)
    monkeypatch.setattr(model.tokenizer, "encode", no_encoding)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model.fit([block], TrainingConfig(tmp_path / "trained", 200,
                           sequence_length=1, tokens_per_step=1, activation_checkpointing=False,
                           freeze_backbone=not train_backbone))
    assert steps == result.optimizer_steps == 1
    assert result.mean_loss == pytest.approx(expected_loss.item(), rel=1e-6)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    assert result.final_state.tokens_processed == 8
    assert result.final_state._documents == 1


def test_no_target_block_and_partial_budget(chat_model: TitansModel, tmp_path: Path) -> None:
    """No-target blocks carry pending writes, without weight decay or partial QA.

    Args:
        chat_model: Offline model.
        tmp_path: Output checkpoint directory.
    """
    before = [p.detach().clone() for p in chat_model.parameters()]
    qa = prepare_answer(chat_model.tokenizer, "Where ?", "Rome")
    blocks = [PostTrainingBlock((Observe(torch.tensor([[10, 11]])),)),
              PostTrainingBlock((Observe(torch.tensor([[12]])), qa))]
    result = chat_model.fit(blocks, TrainingConfig(tmp_path / "none", 4))
    assert result.optimizer_steps == 0 and result.mean_loss is None
    assert result.tokens_processed == 3 and result.stop_reason == "token_budget"
    assert result.final_state.memory[0].pending.shape[1] == 3
    for actual, expected in zip(chat_model.parameters(), before, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_raw_qa_adapter_and_checkpoint_format(chat_model: TitansModel, tmp_path: Path) -> None:
    """Raw episodes share offline preprocessing and checkpointed inference formatting.

    Args:
        chat_model: Offline chat model.
        tmp_path: Checkpoint root.
    """
    chat_model.tokenizer.init_kwargs.update(titans_tokenizer_id="offline/tokenizer", revision="fixed-revision")
    episodes = [TrainingEpisode("one", (Document("d", "Alice lives in Paris"),),
                                (TrainingQuestion(1, Question("q", "Where ?"), "Paris"),))]
    blocks = list(posttraining_blocks(episodes, chat_model.tokenizer))
    assert blocks[0].tokenizer_fingerprint
    result = chat_model.fit(episodes, TrainingConfig(tmp_path / "chat", 200, objective="document_qa"))
    assert result.optimizer_steps == 1
    restored = TitansModel.load_pretrained(result.checkpoint_path)
    assert restored.prompt_format == "qwen_chat_v1"
    assert restored._question_tokens(Question("q", "Where ?")) == chat_model._question_tokens(Question("q", "Where ?"))
    metadata = json.loads((result.checkpoint_path / "titans.json").read_text())
    assert metadata["parameter_counts"] == chat_model.parameter_counts()
    second = restored.save_pretrained(tmp_path / "resaved")
    second_metadata = json.loads((second / "titans.json").read_text())
    assert second_metadata["formatting"] == metadata["formatting"]
    metadata["format_version"] = 4
    metadata.pop("formatting")
    (result.checkpoint_path / "titans.json").write_text(json.dumps(metadata))
    assert TitansModel.load_pretrained(result.checkpoint_path).prompt_format == "legacy"


def test_explicit_update_owns_memory(chat_model: TitansModel, tmp_path: Path) -> None:
    """A caller-owned W update runs per complete QA without constructing AdamW.

    Args:
        chat_model: Offline model.
        tmp_path: Checkpoint destination.
    """
    qa = prepare_answer(chat_model.tokenizer, "Where ?", "Rome")
    result = chat_model.fit([PostTrainingBlock((Observe(torch.tensor([[10, 11, 12, 13]])), qa, qa))],
                            TrainingConfig(tmp_path / "custom", 200),
                            update=GradientUpdate(targets="memory"))
    assert result.optimizer_steps == 2
    assert result.final_state.tokens_processed == 4


def test_overflow_resistant_clipping() -> None:
    """Clip finite gradients whose squared sum overflows native FP32 norm reduction."""
    parameter = torch.nn.Parameter(torch.ones(4))
    parameter.grad = torch.full_like(parameter, 2e30)
    norm = clip_gradients([parameter])
    assert norm == pytest.approx(4e30)
    assert parameter.grad.norm() == pytest.approx(1.0)


@pytest.mark.parametrize("size", [0, 2])
def test_reject_multiple_or_empty_instances(chat_model: TitansModel, tmp_path: Path, size: int) -> None:
    """Reject invalid leading dimensions before processing a block.

    Args:
        chat_model: Offline model.
        tmp_path: Output root.
        size: Invalid instance count.
    """
    with pytest.raises(ValueError, match="int64"):
        chat_model.fit([PostTrainingBlock((Observe(torch.ones(size, 3, dtype=torch.long)),))],
                       TrainingConfig(tmp_path / "bad", 100))


def test_reject_tokenizer_or_causal_label_mismatch(chat_model: TitansModel, tmp_path: Path) -> None:
    """Reject another tokenizer's data and labels that score the current input.

    Args:
        chat_model: Offline model with role tokens.
        tmp_path: Unused checkpoint destinations for invalid inputs.
    """
    event = prepare_answer(chat_model.tokenizer, "Where ?", "Rome")
    with pytest.raises(ValueError, match="tokenizer"):
        chat_model.fit([PostTrainingBlock((event,), "another-tokenizer")],
                       TrainingConfig(tmp_path / "tokenizer", 100))
    labels = event.next_token_labels.clone()
    first = int((labels[0] != -100).nonzero()[0])
    labels[0, first] = event.input_ids[0, first]
    invalid = AnswerTokens(event.input_ids, labels)
    with pytest.raises(ValueError, match="shifted next-token"):
        chat_model.fit([PostTrainingBlock((invalid,), tokenizer_fingerprint(chat_model.tokenizer))],
                       TrainingConfig(tmp_path / "causal", 100))


def test_mac_carries_document_memory_across_supervised_blocks(chat_model: TitansModel,
                                                             tmp_path: Path) -> None:
    """Keep partial writes/segments across steps while discarding teacher branches.

    Args:
        chat_model: Supplies small decoder parameters and role-aware tokenizer.
        tmp_path: Output checkpoint root.
    """
    model = TitansModel(chat_model.backbone, chat_model.tokenizer,
                        replace(chat_model.config, memory_layers=(0,), mac_segment_length=8),
                        connection_factory=titans_mac_connection)
    qa = prepare_answer(model.tokenizer, "Where ?", "Rome")
    blocks = [PostTrainingBlock((Observe(torch.tensor([[10, 11, 12]])), qa)),
              PostTrainingBlock((Observe(torch.tensor([[13, 12, 11]])), qa))]
    result = model.fit(blocks, TrainingConfig(tmp_path / "mac", 200,
                       sequence_length=1, tokens_per_step=10000, max_grad_norm=100,
                       episode_memory="reset", freeze_backbone=True))
    assert result.optimizer_steps == 2
    assert result.final_state.tokens_processed == 6
    assert result.final_state.documents_seen == 2
    assert result.final_state.memory[0].pending.shape[1] == 2
    assert result.final_state._attention[1].keys.shape[2] == model.config.persistent_tokens
    assert all(t.grad_fn is None for m in result.final_state.memory.values() for t in m.tensors())
    # Continuing at this partial segment uses detached old values without a stale-graph error.
    model.ingest(Document("third", "Alice lives in Paris"), result.final_state)


def test_independent_story_starts_with_fresh_state(chat_model: TitansModel, tmp_path: Path) -> None:
    """An observation-only prefix cannot leak fast state into an independent story's QA update.

    Args:
        chat_model: Small decoder with the production chat formatter.
        tmp_path: Separate temporary destinations for both fitted models.
    """
    first = TitansModel(chat_model.backbone, chat_model.tokenizer, chat_model.config)
    second = copy.deepcopy(first)
    answer = prepare_answer(first.tokenizer, "Where ?", "Rome")
    story = PostTrainingBlock((Observe(torch.tensor([[13, 12, 11, 10, 11]])), answer),
                              starts_new_stream=True)
    # The unrelated prefix commits writes and changes KV, without changing shared weights.
    unrelated = PostTrainingBlock((Observe(torch.tensor([[10, 13, 12, 13, 12, 11, 10]])),))
    with_prefix = first.fit([unrelated, story], TrainingConfig(tmp_path / "prefix", 200))
    alone = second.fit([story], TrainingConfig(tmp_path / "alone", 200))
    assert with_prefix.optimizer_steps == alone.optimizer_steps == 1
    assert with_prefix.tokens_processed == alone.tokens_processed + 7
    assert with_prefix.final_state.tokens_processed == alone.final_state.tokens_processed == 5
    assert with_prefix.mean_loss == alone.mean_loss
    for actual, expected in zip(first.shared_parameters(), second.shared_parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
