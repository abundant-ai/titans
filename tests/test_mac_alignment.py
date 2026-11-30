"""Validate causal query/key supervision without changing the underlying MAC forward."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from checks.frozen_mac.alignment import FactAddress, alignment_batch, new_batch
from titans import TitansModel
from titans.methods.titans import pretrained_mac_connection
from titans.training.posttraining import forward_tokens


@pytest.mark.parametrize(('preserve_context', 'document_length'),
                         [(False, 8), (True, 8), (True, 7), (True, 15)])
def test_alignment_preserves_forward_and_excludes_teacher_answer(tiny_model: TitansModel,
                                                                preserve_context: bool,
                                                                document_length: int) -> None:
    """Compare ordinary loss and prove auxiliary queries precede teacher answer tokens.

    Args:
        tiny_model: Offline Llama/Qwen fixture with frozen backbone parameters.
        preserve_context: Exercise ordinary continuation as well as matrix-only QA.
        document_length: Exercise partial writes and a question crossing a segment boundary.
    """
    model = TitansModel(tiny_model.backbone, tiny_model.tokenizer,
                        replace(tiny_model.config, gate_bias=0., mac_segment_length=16),
                        connection_factory=pretrained_mac_connection)
    model.persistent.requires_grad_(False)
    model.eval()
    documents = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17],
                              [17, 10, 16, 15, 14, 13, 12, 11]])
    documents = documents.repeat(1, 2)[:, :document_length]
    questions = torch.tensor([[18, 19, 20, 21], [18, 17, 20, 22]])
    labels = torch.tensor([[-100, -100, 21, 22], [-100, -100, 22, 21]])
    addresses = [FactAddress((2, 6), 0, 2), FactAddress((2, 6), 1, 2)]
    methods = {key: connection.finish for key, connection in model.connections.items()}
    prepares = {key: connection.prepare_block for key, connection in model.connections.items()}
    observations = []
    answer, auxiliary, _ = alignment_batch(model, documents, questions, labels, addresses,
                                           positive_weight=4., observations=observations,
                                           preserve_context=preserve_context)
    _, ranking_only, _ = alignment_batch(model, documents, questions, labels, addresses,
                                         preserve_context=preserve_context)
    cosine = torch.tensor([row['positive_cosine'] for row in observations]).reshape(-1, 2).mean(0)
    torch.testing.assert_close(auxiliary, ranking_only+4*(1-cosine), rtol=1e-6, atol=1e-6)
    source = new_batch(model, 2)
    forward_tokens(model, documents, source, last_only=True)
    branch = source._copy() if preserve_context else new_batch(model, 2)
    if not preserve_context:
        for layer, state in source.memory.items():
            branch.memory[layer].weights = tuple(weight.clone() for weight in state.weights)
    hidden = forward_tokens(model, questions, branch, write=False)
    logits = model.backbone.lm_head(hidden[:, 2:])
    reference = F.cross_entropy(logits.flatten(0, 1), labels[:, 2:].flatten(), reduction='none').reshape(2, 2).mean(1)
    torch.testing.assert_close(answer, reference, rtol=0, atol=0)
    changed = questions.clone()
    changed[:, 3] = torch.tensor([23, 24])
    _, changed_auxiliary, _ = alignment_batch(model, documents, changed, labels, addresses,
                                             positive_weight=4., preserve_context=preserve_context)
    torch.testing.assert_close(auxiliary, changed_auxiliary, rtol=0, atol=0)
    parameters = [memory.qkv.weight for memory in model.memories.values()]
    gradients = torch.autograd.grad(auxiliary.sum(), parameters)
    for memory, gradient in zip(model.memories.values(), gradients, strict=True):
        width = memory.config.memory_dim
        assert gradient[:width].norm() > 0
        assert gradient[width:2*width].norm() > 0
    assert all(parameter.grad is None for parameter in model.backbone.parameters())
    for key, connection in model.connections.items():
        assert connection.finish == methods[key]
        assert connection.prepare_block == prepares[key]
