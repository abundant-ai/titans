"""Load a phi-only frozen-Qwen MAC artifact and answer without training helpers or labels."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.study import tensor_digest
from titans import AnswerConfig, Document, Question, TitansConfig, TitansModel
from titans.methods.titans import PretrainedMACConnection, pretrained_mac_connection
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution


def load_adapter(source: Path, *, device: str = 'cuda', local_files_only: bool = True
                 ) -> tuple[TitansModel, dict[str, object]]:
    """Restore complete phi onto the pinned original decoder and verify its identity.

    Args:
        source: Directory containing adapter.pt and its completed experiment result.json.
        device: Single destination device; training workers use their one H100.
        local_files_only: Require an existing base-model cache instead of downloading it.

    Returns:
        Evaluation model with frozen decoder/prefix and the source report. All phi
        tensors must restore, no decoder tensor may appear in the adapter, and the
        complete decoder hash must match the original report. A local artifact
        manifest, when present, additionally pins adapter and report bytes.
    """
    report_path, adapter_path = source/'result.json', source/'adapter.pt'
    report = json.loads(report_path.read_text())
    if (report['connection'] != 'PretrainedMACConnection' or not report['decoder_unchanged']
            or report['decoder_trainable_parameters'] != 0):
        raise ValueError('Source is not a verified frozen-Qwen MAC experiment')
    manifest_path = source/'adapter-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for path, key in ((adapter_path, 'adapter_sha256'), (report_path, 'source_report_sha256')):
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
                raise ValueError(f'Artifact digest mismatch: {path.name}')
    options = dict(report['titans_config'])
    options['memory_layers'] = tuple(options['memory_layers'])
    model = TitansModel.from_pretrained(config=TitansConfig(**options), device=device,
                                        dtype=torch.float32, local_files_only=local_files_only,
                                        connection_factory=pretrained_mac_connection)
    adapter = torch.load(adapter_path, weights_only=True, map_location='cpu')
    if any(key.startswith('backbone.') for key in adapter):
        raise ValueError('Phi adapter contains decoder tensors')
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Artifact did not restore every phi tensor')
    if tensor_digest(model.backbone) != report['decoder_sha256_before']:
        raise ValueError('Restored decoder differs from the original frozen Qwen')
    if any(type(connection) is not PretrainedMACConnection for connection in model.connections.values()):
        raise AssertionError('Artifact does not retain MAC')
    model.backbone.requires_grad_(False)
    model.persistent.requires_grad_(False)
    model.eval()
    return model, report


@torch.no_grad()
def answer_document(model: TitansModel, text: str, question: str, *,
                    matrices_only: bool = True, max_tokens: int = 24) -> str:
    """Ingest user text and generate a read-only answer with the selected context policy.

    Args:
        model: Loaded frozen-Qwen MAC candidate in evaluation mode.
        text: Source document; no answer or auxiliary-training metadata is required.
        question: User's exact question, preserving its whitespace and wording.
        matrices_only: Commit the final write chunk using separator padding and
            carry only fast matrices into a fresh question. False uses ordinary
            public ingestion/answering, retaining local attention and partial writes.
        max_tokens: Greedy generation limit.

    Returns:
        Decoded answer. Shared parameters never change, and question/answer tokens
        never write to fast memory. Only source ingestion performs memory updates.
    """
    with fp32_execution(model.backbone.device):
        document = Document('input', text)
        state = model.ingest(document)
        if matrices_only:
            ids = torch.tensor([model._document_tokens(document)])
            padded = committed_document(model, ids)
            if padded.shape[1] != ids.shape[1]:
                forward_tokens(model, padded[:, ids.shape[1]:], state, last_only=True)
            state = memory_question(model, state)
        result = model.answer(Question('query', question), state,
                              AnswerConfig(max_new_tokens=max_tokens, memory_policy='read_only'))
    return result.text


def main() -> None:
    """Run a local adapter on a document file without any experiment scoring labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--document', type=Path, required=True)
    parser.add_argument('--question', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--ordinary', action='store_true')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    model, _ = load_adapter(args.adapter, device=args.device, local_files_only=args.offline)
    print(answer_document(model, args.document.read_text(), args.question, matrices_only=not args.ordinary))


if __name__ == '__main__':
    main()
