"""Check public inference parity and scoring-label isolation before reserved evaluation."""

from dataclasses import replace

import torch

from checks.frozen_mac.balanced_ordinary import ordinary_answer
from checks.frozen_mac.checkpoint import answer_document
from checks.frozen_mac.verification import public_case
from titans import AnswerConfig, Document, Question, TitansModel
from titans.data.chat import ASSISTANT_TEMPLATE
from titans.methods.titans import pretrained_mac_connection


def test_public_case_commits_partial_source_without_reading_gold(tiny_model: TitansModel) -> None:
    """Check scheduler parity, both question-write policies and scoring-label isolation.

    Args:
        tiny_model: Offline Llama/Qwen fixture using real decoder operations.
    """
    tokenizer = tiny_model.tokenizer
    tokenizer.add_special_tokens({'additional_special_tokens':
                                  ['<|im_start|>', '<|im_end|>', '<|endoftext|>']})
    tokenizer.eos_token = '<|im_end|>'
    tokenizer.pad_token = '<|endoftext|>'
    tokenizer.chat_template = ASSISTANT_TEMPLATE.replace('{% generation %}', '').replace('{% endgeneration %}', '')
    tiny_model.backbone.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    tiny_model.backbone.generation_config.eos_token_id = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    model = TitansModel(tiny_model.backbone, tokenizer,
                        replace(tiny_model.config, gate_bias=0., mac_segment_length=8),
                        connection_factory=pretrained_mac_connection)
    model.persistent.requires_grad_(False)
    model.eval()
    assert model.prompt_format == 'qwen_chat_v1'
    document = Document('source', 'Alice lives in Paris')
    question = Question('question', 'Where Alice lives ?')
    ids = torch.tensor([model._document_tokens(document)])
    assert ids.shape[1] % model.config.chunk_size != 0
    # Deliberately omit the scoring target: inference must not access that field.
    row = {'id': 'probe', 'question': question.text, 'document_ids': ids,
           'prompt_ids': torch.tensor([model._question_tokens(question)])}
    before = {key: value.clone() for key, value in model.state_dict().items()}
    actual = public_case(model, row, parity=True, max_tokens=4)
    changed_gold = public_case(model, {**row, 'target': 'an unrelated room'}, parity=True, max_tokens=4)
    assert actual == changed_gold
    assert answer_document(model, document.text, question.text, max_tokens=4) == actual['matrices_only']
    assert answer_document(model, document.text, question.text, matrices_only=False,
                           max_tokens=4) == actual['ordinary']
    expected_default = model.answer(question, model.ingest(document), AnswerConfig(max_new_tokens=4)).text
    assert actual['ordinary_temporary'] == expected_default
    assert ordinary_answer(model, row, max_tokens=4).text == expected_default
    assert set(actual) == {'ordinary', 'ordinary_temporary', 'matrices_only',
                           'matrices_only_temporary', 'empty', 'source_writes_disabled'}
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
