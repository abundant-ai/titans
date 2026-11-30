"""Joint scratch pretraining and Qwen continual learning with pluggable memory."""

from titans.core.protocols import (
    BackboneConnection,
    ConnectionContext,
    ConnectionExecution,
    ConnectionFactory,
    ConnectionPlan,
    DataGenerator,
    LossContext,
    LossValue,
    MemoryArchitecture,
    MemoryFactory,
    MemoryModule,
    MemoryState,
    Objective,
    UpdateContext,
    UpdateResult,
    UpdateRule,
)
from titans.core.types import (
    Answer,
    AnswerConfig,
    AnswerTokens,
    Document,
    LearningResult,
    Observe,
    PostTrainingBlock,
    Question,
    RuntimeConfig,
    TrainingConfig,
    TrainingEpisode,
    TrainingQuestion,
    TrainingResult,
)
from titans.data.posttraining import pack_posttraining, posttraining_blocks, prepare_answer
from titans.methods.titans import (
    PretrainedMACConnection,
    TitansArchitecture,
    TitansConfig,
    TitansMACConnection,
    TitansMAGConnection,
    TitansModel,
    pretrained_mac_connection,
    titans,
    titans_mac_connection,
    titans_mag_connection,
)
from titans.runtime.connections import ResidualConnection, residual_connection
from titans.runtime.model import ContinualModel
from titans.runtime.state import StreamState
from titans.training.learning import GradientUpdate, cross_entropy
from titans.training.pretraining import pretraining_batches

__all__ = [
    "AnswerTokens", "Observe", "PostTrainingBlock", "pack_posttraining", "posttraining_blocks", "prepare_answer",
    "pretraining_batches",
    "PretrainedMACConnection", "pretrained_mac_connection",
    "TitansMACConnection", "titans_mac_connection",
    "BackboneConnection", "ConnectionContext", "ConnectionExecution", "ConnectionFactory", "ConnectionPlan",
    "MemoryArchitecture", "TitansArchitecture", "TitansMAGConnection", "ResidualConnection",
    "residual_connection", "titans_mag_connection",
    "GradientUpdate", "cross_entropy", "DataGenerator", "LossContext", "LossValue",
    "MemoryFactory", "MemoryModule", "MemoryState", "Objective", "UpdateContext",
    "UpdateResult", "UpdateRule",
    "Answer", "AnswerConfig", "Document", "Question", "StreamState", "TitansConfig",
    "ContinualModel", "RuntimeConfig", "LearningResult", "titans", "TitansModel", "TrainingConfig", "TrainingEpisode", "TrainingQuestion", "TrainingResult",
]
