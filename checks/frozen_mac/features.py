"""Test which entity and room information survives the frozen MAC writer interface."""

import json
import random
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from checks.frozen_mac.alignment import capture_finish, fact_address
from checks.frozen_mac.episodes import committed_document, memory_question
from checks.frozen_mac.person_questions import TrainingCase, final_locations
from checks.frozen_mac.study import StudyConfig, make_model, tensor_digest
from titans import ConnectionContext, ConnectionPlan, TitansModel
from titans.core.protocols import MemoryModule, MemoryState
from titans.methods.titans import combine_read, mlp, project_tokens
from titans.training.posttraining import forward_tokens
from titans.training.pretraining import fp32_execution

PEOPLE = ('Mary', 'John', 'Sandra', 'Daniel')
ROOMS = ('bathroom', 'bedroom', 'garden', 'hallway', 'kitchen', 'office')


def capture_prepare(original: Callable[..., ConnectionPlan], reads: list[Tensor]) -> Callable[..., ConnectionPlan]:
    """Observe the actual pre-attention memory output for a projection-replay check.

    Args:
        original: Owned connection's unmodified prepare_block method.
        reads: Destination for the exact retrieved host vectors passed to attention.

    Returns:
        A wrapper preserving the plan and every normal state transition.
    """
    def prepare(context: ConnectionContext, memory: MemoryModule, state: MemoryState, *,
                retrieval: MemoryState | None, write: bool) -> ConnectionPlan:
        """Record a real memory read without substituting any activation.

        Args:
            context: Original normalized input and residual.
            memory: Current neural memory.
            state: Owned live memory state.
            retrieval: Original segment-start retrieval cursor.
            write: Original policy passed to the connection.

        Returns:
            The unchanged attention plan produced by the original method.
        """
        plan = original(context, memory, state, retrieval=retrieval, write=write)
        reads.append(plan.memory_output)
        return plan
    return prepare


@torch.no_grad()
def collect_features(model: TitansModel, rows: list[TrainingCase]) -> dict[str, dict[str, object]]:
    """Record real source and target-free query features without modifying the model.

    Args:
        model: Verified frozen-Qwen MAC checkpoint, in evaluation mode.
        rows: A fixed training or development source list. Only source text and
            the question define feature positions; answer tokens are never executed.

    Returns:
        CPU features at source, projected value, stored/empty memory read and
        projected host-read stages, with person/room labels for separate diagnostic
        classifiers. These heads cannot affect the model or its generation.
    """
    collected: dict[str, dict[str, list[object]]] = {}
    for index, row in enumerate(rows):
        address = fact_address(row, model.tokenizer)
        text = model.tokenizer.decode(row['document_ids'][0], skip_special_tokens=True)
        locations = final_locations(text)
        people = tuple(locations)
        person = people[address.target]
        name_ids = model.tokenizer.encode(' '+person, add_special_tokens=False)
        prompt_ids = row['prompt_ids'][0].tolist()
        matches = [start+len(name_ids)-1 for start in range(len(prompt_ids)-len(name_ids)+1)
                   if prompt_ids[start:start+len(name_ids)] == name_ids]
        if len(matches) != 1:
            raise ValueError('Question must contain exactly one tokenized requested name')
        period_positions = []
        for position in address.positions:
            following = model.tokenizer.decode(row['document_ids'][0, position+1:position+2])
            if following != '.':
                raise ValueError('Period probe requires the verified Qwen room/period token boundary')
            period_positions.append(position+1)
        source_inputs = {layer: [] for layer in model.config.memory_layers}
        writer_outputs = {layer: [] for layer in model.config.memory_layers}
        query_inputs = {layer: [] for layer in model.config.memory_layers}
        actual_reads = {layer: [] for layer in model.config.memory_layers}
        with ExitStack() as stack:
            for layer in model.config.memory_layers:
                connection = model.connections[str(layer)]
                stack.enter_context(patch.object(connection, 'finish', capture_finish(
                    connection.finish, source_inputs[layer], writer_outputs[layer])))
            source = model._new_state(prefix_hidden_only=True)
            source_tails = {layer: state.conv_tail.clone() for layer, state in source.memory.items()}
            forward_tokens(model, committed_document(model, row['document_ids']), source, last_only=True)
        with ExitStack() as stack:
            for layer in model.config.memory_layers:
                connection = model.connections[str(layer)]
                stack.enter_context(patch.object(connection, 'finish', capture_finish(
                    connection.finish, query_inputs[layer], [])))
                stack.enter_context(patch.object(connection, 'prepare_block', capture_prepare(
                    connection.prepare_block, actual_reads[layer])))
            branch = memory_question(model, source)
            query_tails = {layer: state.conv_tail.clone() for layer, state in branch.memory.items()}
            forward_tokens(model, row['prompt_ids'], branch, write=False, last_only=True)
        for layer in model.config.memory_layers:
            source_x = torch.cat(source_inputs[layer], 1)[0]
            source_y = torch.cat(writer_outputs[layer], 1)[0]
            query_x = torch.cat(query_inputs[layer], 1)[0]
            memory = model.memories[str(layer)]
            arguments = (memory.qkv.weight, memory.conv.weight, memory.conv.bias,
                         memory.gates.weight, memory.gates.bias, memory.config.max_inner_learning_rate)
            _, keys, values, _, _ = project_tokens(source_y[None], source_tails[layer], *arguments)
            queries, _, _, _, _ = project_tokens(query_x[None], query_tails[layer], *arguments)
            initial = memory.initial_state()
            key_reads = mlp(source.memory[layer].weights, keys, paper=True)[0]
            empty_key_reads = mlp(initial.weights, keys, paper=True)[0]
            query_reads = mlp(source.memory[layer].weights, queries, paper=True)[0]
            empty_query_reads = mlp(initial.weights, queries, paper=True)[0]
            host_reads = combine_read(query_reads, query_x, memory.read_norm.weight,
                                      memory.read_norm.bias, memory.output.weight,
                                      memory.mix_gate.weight, memory.mix_gate.bias, memory.read_norm.eps)
            torch.testing.assert_close(host_reads, torch.cat(actual_reads[layer], 1)[0],
                                       rtol=1e-5, atol=1e-6)
            points = {f'{layer}/source-input-room': source_x[list(address.positions)],
                      f'{layer}/source-attention-room': source_y[list(address.positions)],
                      f'{layer}/source-input-period': source_x[period_positions],
                      f'{layer}/source-attention-period': source_y[period_positions],
                      f'{layer}/source-projected-value': values[0, list(address.positions)],
                      f'{layer}/source-key-stored-read': key_reads[list(address.positions)],
                      f'{layer}/source-key-empty-read': empty_key_reads[list(address.positions)],
                      f'{layer}/query-name': query_x[matches],
                      f'{layer}/query-final': query_x[[address.query_position]],
                      f'{layer}/query-stored-read': query_reads[[address.query_position]],
                      f'{layer}/query-empty-read': empty_query_reads[[address.query_position]],
                      f'{layer}/query-memory-delta': (query_reads-empty_query_reads)[[address.query_position]],
                      f'{layer}/query-host-read': host_reads[[address.query_position]]}
            for name, features in points.items():
                is_query = '/query-' in name
                names = (person,) if is_query else people
                entry = collected.setdefault(name, {'features': [], 'person': [], 'room': [], 'source_id': []})
                entry['features'].append(features.cpu())
                entry['person'].extend(PEOPLE.index(value) for value in names)
                entry['room'].extend(ROOMS.index(locations[value]) for value in names)
                entry['source_id'].extend([row['id']]*len(names))
        if (index+1) % 64 == 0:
            print('collected feature sources', index+1, len(rows), flush=True)
    return {name: {'features': torch.cat(entry['features']),
                   'person': torch.tensor(entry['person']), 'room': torch.tensor(entry['room']),
                   'source_id': entry['source_id']} for name, entry in collected.items()}


def fit_ridge(features: Tensor, labels: Tensor, classes: int, penalty: float) -> dict[str, Tensor]:
    """Fit a centered, standardized linear probe using training observations only.

    Args:
        features: Training feature matrix [examples, dimensions].
        labels: Integer training classes, one per feature row.
        classes: Total person or room classes, including any absent training class.
        penalty: Positive coefficient in mean squared error plus ridge penalty.

    Returns:
        CPU float64 centering, scaling, linear coefficients and class priors.
        The smaller primal/dual system is solved directly; no development data
        chooses parameters, normalization statistics or the regularization value.
    """
    if penalty <= 0:
        raise ValueError('Ridge penalty must be positive')
    values = features.double().cpu()
    mean = values.mean(0)
    scale = values.std(0, correction=0).clamp_min(1e-6)
    values = (values-mean)/scale
    target = F.one_hot(labels.cpu(), classes).double()
    prior = target.mean(0)
    target = target-prior
    rows, columns = values.shape
    if rows < columns:
        system = values@values.T + penalty*rows*torch.eye(rows, dtype=torch.float64)
        weight = values.T@torch.linalg.solve(system, target)
    else:
        system = values.T@values + penalty*rows*torch.eye(columns, dtype=torch.float64)
        weight = torch.linalg.solve(system, values.T@target)
    return {'mean': mean, 'scale': scale, 'weight': weight, 'prior': prior}


def score_ridge(head: dict[str, Tensor], features: Tensor, labels: Tensor) -> dict[str, object]:
    """Score one fixed probe and report every class-confusion count.

    Args:
        head: Training-only coefficients and normalization returned by fit_ridge.
        features: Training or separate development feature rows.
        labels: Scoring-only labels that never enter the linear predictions.

    Returns:
        Exact accuracy, count and true-by-predicted confusion matrix.
    """
    logits = ((features.double().cpu()-head['mean'])/head['scale'])@head['weight']+head['prior']
    prediction = logits.argmax(-1)
    classes = head['prior'].numel()
    confusion = torch.bincount(labels.cpu()*classes+prediction, minlength=classes**2).reshape(classes, classes)
    return {'correct': int((prediction == labels.cpu()).sum()), 'n': len(labels),
            'confusion': confusion.tolist()}


def run_feature_probe(name: str, source: str, count: int = 512) -> dict[str, object]:
    """Export frozen-MAC features and test linear entity/room information at its interfaces.

    Args:
        name: New /runs-relative experiment directory.
        source: Verified frozen-Qwen MAC adapter and report directory.
        count: Fixed number of original training sources, sampled with seed 29112026.

    Returns:
        Training/development probe scores, immutable decoder hashes, and source IDs.
        Fixed penalties 1 and 10 are both reported; neither selects a new model.
        Query-room prediction is a negative control because prompts contain no room.
    """
    root = Path('/runs')/name
    root.mkdir()
    origin = Path('/runs')/source
    previous = json.loads((origin/'result.json').read_text())
    if previous['connection'] != 'PretrainedMACConnection' or not previous['decoder_unchanged']:
        raise ValueError('Source must be a verified frozen-Qwen MAC checkpoint')
    model = make_model(tuple(previous['layers']), StudyConfig(**previous['settings']))
    adapter = torch.load(origin/'adapter.pt', weights_only=True)
    if any(key.startswith('backbone.') for key in adapter):
        raise ValueError('Adapter cannot contain decoder parameters')
    missing, unexpected = model.load_state_dict(adapter, strict=False)
    if unexpected or any(not key.startswith('backbone.') for key in missing):
        raise ValueError('Adapter did not restore every phi tensor')
    before = tensor_digest(model.backbone)
    phi_before = tensor_digest(model.memories)
    if before != previous['decoder_sha256_before']:
        raise ValueError('Decoder is not the original Qwen')
    model.eval()
    training = torch.load('/data/train-qa1-expanded.pt', weights_only=True)
    development = torch.load('/data/development-qa1-expanded.pt', weights_only=True)
    selected = random.Random(29112026).sample(training, count)
    if {row['group'] for row in selected} & {row['group'] for row in development}:
        raise ValueError('Training and development source groups overlap')
    with fp32_execution(model.backbone.device):
        train = collect_features(model, selected)
        dev = collect_features(model, development)
    torch.save({'train': train, 'development': dev}, root/'features.pt')
    scores, heads = {}, {}
    torch.set_num_threads(4)
    for point, observations in train.items():
        scores[point] = {}
        for target, classes in (('person', 4), ('room', 6)):
            for penalty in (1., 10.):
                key = f'{target}/ridge-{penalty:g}'
                head = fit_ridge(observations['features'], observations[target], classes, penalty)
                heads[f'{point}/{key}'] = head
                scores[point][key] = {
                    'train': score_ridge(head, observations['features'], observations[target]),
                    'development': score_ridge(head, dev[point]['features'], dev[point][target])}
        print('feature probe', point, {key: value['development'] for key, value in scores[point].items()}, flush=True)
    torch.save(heads, root/'heads.pt')
    after = tensor_digest(model.backbone)
    phi_after = tensor_digest(model.memories)
    if before != after or phi_before != phi_after:
        raise AssertionError('Model parameters changed during the observational probe')
    report = {'source': source, 'train_sources': count, 'development_sources': len(development),
              'train_ids': [row['id'] for row in selected], 'scores': scores,
              'decoder_sha256_before': before, 'decoder_sha256_after': after,
              'phi_sha256_before': phi_before, 'phi_sha256_after': phi_after,
              'decoder_unchanged': True, 'inference_unchanged': True,
              'non_claims': ['Linear information does not establish end-to-end memory use',
                             'No probe head is part of inference', 'No penalty selected on development']}
    (root/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
