"""Public facade for SQLite WAL polar epoch rules, commits, and escort checkpoints."""

from .facade import (
    DEFAULT_INITIAL_RULE,
    BatchRetractedError,
    PolarEpochStore,
    RetractionUnavailableError,
)
from .schemas import (
    ConvoyCommitRecord,
    EpochNotFoundError,
    EscortCheckpoint,
    PolarEpochRule,
    RetractedLegKey,
    StoreError,
    StoreSnapshot,
    VersionConflictError,
)

__all__ = [
    "BatchRetractedError",
    "ConvoyCommitRecord",
    "DEFAULT_INITIAL_RULE",
    "EpochNotFoundError",
    "EscortCheckpoint",
    "PolarEpochRule",
    "PolarEpochStore",
    "RetractedLegKey",
    "RetractionUnavailableError",
    "StoreError",
    "StoreSnapshot",
    "VersionConflictError",
]
