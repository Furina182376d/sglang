"""Decision-only interfaces for adaptive HiCache eviction and restoration."""

from dataclasses import dataclass
from enum import Enum, auto


class EvictionAction(Enum):
    NATIVE = auto()
    OFFLOAD = auto()
    DROP = auto()


class RestoreAction(Enum):
    NATIVE = auto()
    RESTORE = auto()
    RECOMPUTE = auto()


@dataclass(frozen=True, slots=True)
class EvictionFeatures:
    candidate_tokens: int
    expected_reuse_count: float | None = None
    visible_d2h_seconds: float | None = None
    expected_restore_savings_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class RestoreFeatures:
    input_tokens: int
    gpu_prefix_tokens: int
    host_hit_tokens: int
    visible_h2d_seconds: float | None = None
    saved_prefill_seconds: float | None = None


def choose_eviction(features: EvictionFeatures) -> EvictionAction:
    """Choose for an unbacked, safely droppable FULL leaf under write-back."""
    return EvictionAction.NATIVE


def choose_restore(features: RestoreFeatures) -> RestoreAction:
    """Choose before pricing a FULL Host hit into prefill admission."""
    return RestoreAction.NATIVE
