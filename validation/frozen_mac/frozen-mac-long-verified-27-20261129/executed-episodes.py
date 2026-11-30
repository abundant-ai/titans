"""Isolate stored matrices from the other state of a document episode."""

import math

from torch import Tensor
from torch.nn import functional as F

from titans import TitansModel
from titans.runtime.state import StreamState


def memory_question(model: TitansModel, document: StreamState) -> StreamState:
    """Create a fresh question branch carrying only committed document matrices.

    Args:
        model: Model supplying fresh attention, convolution and persistent state.
        document: Source state whose committed matrices retain their gradient graph.

    Returns:
        A new owned branch with cloned fast matrices. Source attention, retrieval
        snapshots, momentum, pending writes and convolution history are excluded.
        The caller must execute its question with writes disabled.
    """
    branch = model._new_state(prefix_hidden_only=True)
    for layer, source in document.memory.items():
        branch.memory[layer].weights = tuple(weight.clone() for weight in source.weights)
    return branch


def committed_document(model: TitansModel, ids: Tensor) -> Tensor:
    """Pad one source with its final separator until every memory can commit it.

    Args:
        model: Model with at least one memory layer and positive write chunk sizes.
        ids: Nonempty tokenized source, including its actual separator, in one row.

    Returns:
        Source tokens padded to a common write boundary. This equals the original
        experiment helper when all layers use the same chunk size.
    """
    boundary = math.lcm(*(memory.config.chunk_size for memory in model.memories.values()))
    extra = (-ids.shape[1]) % boundary
    return F.pad(ids, (0, extra), value=int(ids[0, -1]))
