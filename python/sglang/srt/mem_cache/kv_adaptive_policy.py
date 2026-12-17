"""Decision-only interfaces for adaptive HiCache eviction and restoration."""

from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite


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
    """Candidate size and two eviction-time estimates, both in seconds.

    D2H is the exposed critical-path cost over dropping. Future net savings
    are incremental over dropping within the prediction window, after future
    H2D but before this backup's D2H. None denotes an unknown estimate.
    """

    candidate_tokens: int
    visible_d2h_seconds: float | None = None
    expected_future_restore_net_savings_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class RestoreFeatures:
    """Prefix shape and two pre-load estimates, both in seconds.

    Host hit tokens are not already on the GPU. Visible H2D counts only time
    exposed on the target request's critical path, including exposed queueing.
    Saved prefill is recompute minus restore forward time with the same GPU
    prefix; it excludes transfer time and may be negative. None denotes an
    unknown estimate.
    """

    input_tokens: int
    gpu_prefix_tokens: int
    host_hit_tokens: int
    visible_h2d_seconds: float | None = None
    saved_prefill_seconds: float | None = None


def choose_eviction(features: EvictionFeatures) -> EvictionAction:
    """Choose for an unbacked, safely droppable FULL leaf under write-back."""
    cost = features.visible_d2h_seconds
    savings = features.expected_future_restore_net_savings_seconds
    if (
        features.candidate_tokens > 0
        and cost is not None
        and savings is not None
        and isfinite(cost)
        and isfinite(savings)
        and cost > 0
        and cost - savings > 0.002
    ):
        return EvictionAction.DROP
    return EvictionAction.NATIVE


def choose_restore(features: RestoreFeatures) -> RestoreAction:
    """Choose before pricing a FULL Host hit into prefill admission."""
    return RestoreAction.NATIVE
