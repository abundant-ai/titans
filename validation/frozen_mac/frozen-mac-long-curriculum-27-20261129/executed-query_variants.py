"""Augment training questions while keeping source facts and answer boundaries fixed."""

import re
from dataclasses import replace

import torch
from transformers import PreTrainedTokenizerBase

from checks.frozen_mac.alignment import FactAddress, fact_address
from checks.frozen_mac.person_questions import TrainingCase
from titans import prepare_answer
from titans.data.chat import PromptFormat, question_tokens

VARIANTS = ('canonical', 'trailing_space', 'leading_space', 'trailing_newline',
            'now', 'which_room', 'what_room', 'please')


def variant_question(canonical: str, variant: str) -> str:
    """Express the same QA1 person question using a declared training-only variant.

    Args:
        canonical: Original question in the verified "Where is NAME?" form.
        variant: One of VARIANTS; punctuation and whitespace remain literal.

    Returns:
        A question about the same person, without its answer or any source facts.
        Unknown names, grammar or variant names raise rather than changing intent.
    """
    match = re.fullmatch(r'Where is (Mary|John|Sandra|Daniel)\?', canonical)
    if match is None or variant not in VARIANTS:
        raise ValueError('Question augmentation requires a canonical QA1 query and declared variant')
    person = match[1]
    return {'canonical': canonical, 'trailing_space': canonical+' ',
            'leading_space': ' '+canonical, 'trailing_newline': canonical+'\n',
            'now': f'Where is {person} now?', 'which_room': f'Which room is {person} in?',
            'what_room': f'What room is {person} in?',
            'please': f'Please tell me where {person} is.'}[variant]


def augment_query(row: TrainingCase, variant: str, tokenizer: PreTrainedTokenizerBase,
                  addresses: dict[str, FactAddress], prompt_format: PromptFormat) -> TrainingCase:
    """Rebuild a teacher sequence and update only its pre-answer address position.

    The original source determines the person-to-fact mapping before augmentation.
    Its document tensor is preserved. The new question is formatted without the
    answer, and its final token becomes the auxiliary query position. The source
    mapping and new query boundary are cached under a distinct variant ID.

    Args:
        row: Verified short training example with a canonical question.
        variant: Declared wording or whitespace transformation.
        tokenizer: Original Qwen tokenizer and versioned chat formatter.
        addresses: Caller-owned metadata cache; no auxiliary labels enter inference.
        prompt_format: Model's already resolved formatter; avoids copying the full
            tokenizer vocabulary for each question in a large training dataset.

    Returns:
        A new prepared row with the same document, person, answer and story group.
        The original row is not mutated. Teacher labels remain causally after the
        selected query, as checked independently by alignment_batch.
    """
    if row['id'] not in addresses:
        addresses[row['id']] = fact_address(row, tokenizer)
    question = variant_question(row['question'], variant)
    teacher = prepare_answer(tokenizer, question, row['target'], prompt_format=prompt_format)
    prompt = torch.tensor([question_tokens(tokenizer, question, prompt_format)])
    identifier = row['id']+'/variant/'+variant
    addresses[identifier] = replace(addresses[row['id']], query_position=prompt.shape[1]-1)
    return {**row, 'id': identifier, 'question': question, 'prompt_ids': prompt,
            'qa_input_ids': teacher.input_ids, 'qa_labels': teacher.next_token_labels}
