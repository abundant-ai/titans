"""Versioned chat formatting shared by preprocessing, feedback and inference."""

import hashlib
import json
from typing import Literal

from transformers import PreTrainedTokenizerBase, PreTrainedTokenizerFast

PromptFormat = Literal["legacy", "qwen_chat_v1"]
SYSTEM_MESSAGE = "You are a helpful assistant."
# Generation tags identify targets; they emit no characters or token IDs.
ASSISTANT_TEMPLATE = """{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\n' -}}
{%- if message['role'] == 'assistant' -%}
{% generation %}{{- message['content'] + '<|im_end|>' -}}{% endgeneration %}
{%- else -%}{{- message['content'] + '<|im_end|>' -}}{%- endif -%}
{{- '\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"""


def default_format(tokenizer: PreTrainedTokenizerBase) -> PromptFormat:
    """Select native Qwen formatting when its template and control tokens exist.

    Args:
        tokenizer: Tokenizer paired with the backbone.

    Returns:
        Qwen format for new compatible models, otherwise historical formatting.
    """
    vocabulary = tokenizer.get_vocab()
    return ("qwen_chat_v1" if tokenizer.chat_template and all(
        token in vocabulary for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
    ) else "legacy")


def tokenizer_fingerprint(tokenizer: PreTrainedTokenizerBase) -> str:
    """Hash tokenization and formatting semantics independently of local paths.

    Args:
        tokenizer: Saved fast tokenizer, or a slow tokenizer with a fixed vocabulary.

    Returns:
        SHA-256 of vocabulary/backend, special tokens and the chat template.
    """
    backend = (json.loads(tokenizer.backend_tokenizer.to_str())
               if isinstance(tokenizer, PreTrainedTokenizerFast) else tokenizer.get_vocab())
    backend.pop("padding", None)
    backend.pop("truncation", None)
    payload = {"backend": backend, "special_tokens": tokenizer.special_tokens_map,
               "chat_template": tokenizer.chat_template}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def document_separator(tokenizer: PreTrainedTokenizerBase) -> int:
    """Return the raw-document separator without confusing it with chat turn end.

    Args:
        tokenizer: Model tokenizer.

    Returns:
        Qwen end-of-text ID, or the legacy tokenizer's EOS ID.

    Raises:
        ValueError: Neither document separator nor EOS is available.
    """
    token = tokenizer.get_vocab().get("<|endoftext|>", tokenizer.eos_token_id)
    if token is None:
        raise ValueError("The tokenizer requires a document separator")
    return token


def question_tokens(tokenizer: PreTrainedTokenizerBase, question: str,
                    prompt_format: PromptFormat) -> list[int]:
    """Encode the exact inference prefix, including the assistant opening.

    Args:
        tokenizer: Checkpoint tokenizer and native template.
        question: User message without role markers.
        prompt_format: Explicit checkpoint prompt version.

    Returns:
        IDs ending immediately before the assistant's first answer token.
    """
    if prompt_format == "legacy":
        return tokenizer.encode(f"\nQuestion: {question}\nAnswer:", add_special_tokens=False)
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": question}],
        tokenize=True, add_generation_prompt=True,
    )


def answer_tokens(tokenizer: PreTrainedTokenizerBase, question: str, answer: str,
                  prompt_format: PromptFormat) -> tuple[list[int], list[int]]:
    """Render a complete turn and identify assistant targets using template spans.

    Args:
        tokenizer: Tokenizer whose native rendering must be preserved.
        question: User question.
        answer: Nonempty teacher answer without added role markers.
        prompt_format: Version saved by the model.

    Returns:
        Full token IDs and same-length zero/one target mask.

    Raises:
        ValueError: Empty answer, incompatible template or misaligned generation span.
    """
    if not answer.strip():
        raise ValueError("Training answers must be nonempty")
    prefix = question_tokens(tokenizer, question, prompt_format)
    if prompt_format == "legacy":
        target = tokenizer.encode(answer, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            target.append(tokenizer.eos_token_id)
        return prefix + target, [0] * len(prefix) + [1] * len(target)
    messages = [{"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    native = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    rendered = tokenizer.apply_chat_template(
        messages, chat_template=ASSISTANT_TEMPLATE, tokenize=True, add_generation_prompt=False,
        return_dict=True, return_assistant_tokens_mask=True,
    )
    ids, mask = rendered["input_ids"], rendered["assistant_masks"]
    if ids != native or ids[:len(prefix)] != prefix or not any(mask):
        raise ValueError("Chat template does not preserve native rendering and inference prefix")
    first, last = mask.index(1), len(mask) - 1 - mask[::-1].index(1)
    if (first != len(prefix) or ids[last] != tokenizer.convert_tokens_to_ids("<|im_end|>")
            or not all(mask[first:last + 1])):
        raise ValueError("Assistant generation span must include content and its closing marker")
    return ids, mask


def generation_stop_ids(tokenizer: PreTrainedTokenizerBase, prompt_format: PromptFormat) -> list[int]:
    """Return generation stops without serializing the tokenizer vocabulary.

    Args:
        tokenizer: Tokenizer paired with the model.
        prompt_format: Versioned chat or historical prompting policy.

    Returns:
        Assistant closing and end-of-text IDs for chat, or legacy EOS.
    """
    stops = ([tokenizer.convert_tokens_to_ids("<|im_end|>"), document_separator(tokenizer)]
             if prompt_format == "qwen_chat_v1" else [tokenizer.eos_token_id])
    return [value for value in stops if value is not None]


def format_metadata(tokenizer: PreTrainedTokenizerBase, prompt_format: PromptFormat
                    ) -> dict[str, object]:
    """Describe tokenization and stop rules for a versioned checkpoint.

    Args:
        tokenizer: Tokenizer saved alongside the backbone.
        prompt_format: Selected prompt format, including legacy compatibility.

    Returns:
        JSON-serializable formatting metadata and semantic fingerprint.
    """
    return {"version": prompt_format,
            "tokenizer_id": tokenizer.init_kwargs.get("titans_tokenizer_id", tokenizer.name_or_path),
            "tokenizer_revision": tokenizer.init_kwargs.get("_commit_hash") or tokenizer.init_kwargs.get("revision"),
            "fingerprint": tokenizer_fingerprint(tokenizer), "chat_template": tokenizer.chat_template,
            "document_separator": document_separator(tokenizer),
            "stop_token_ids": generation_stop_ids(tokenizer, prompt_format)}
