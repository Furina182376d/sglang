"""Runtime observations and a first calibrated HiCache eviction cost model."""

from collections import deque
from collections.abc import Callable
from math import expm1, isfinite
from typing import TypeVar

from sglang.srt.mem_cache.kv_adaptive_policy import EvictionFeatures


PrefixKey = TypeVar("PrefixKey")


def _valid_cost(value: float | None) -> float | None:
    return value if value is not None and isfinite(value) and value > 0 else None


class EvictionObservations:
    def __init__(self):
        self.requests = deque(maxlen=128)
        self.backups = deque(maxlen=128)
        self.d2h_seconds_per_token = None
        self.h2d_seconds_per_token = None

    def observe_transfer(self, tokens: int, seconds: float, *, h2d: bool) -> None:
        if tokens <= 0 or _valid_cost(seconds) is None:
            return
        sample = seconds / tokens
        previous = self.h2d_seconds_per_token if h2d else self.d2h_seconds_per_token
        updated = sample if previous is None else previous * 0.8 + sample * 0.2
        if h2d:
            self.h2d_seconds_per_token = updated
        else:
            self.d2h_seconds_per_token = updated

    def estimate(
        self,
        *,
        now: float,
        candidate_tokens: int,
        pending_tokens: int,
        host_free_tokens: int,
        matched_tokens: Callable[[PrefixKey], int],
        horizon_s: float,
        calibrated_d2h: float | None,
        calibrated_h2d: float | None,
        calibrated_prefill: float | None,
    ) -> EvictionFeatures:
        """Assume no D2H overlap and at most one extra Host hit after eviction.

        Pending in-flight transfers are charged their full modeled service.
        Future arrivals use a trailing-window rate. Host free space and the
        observed backup rate bound the time available for that first hit.
        """
        d2h = self.d2h_seconds_per_token or _valid_cost(calibrated_d2h)
        h2d = self.h2d_seconds_per_token or _valid_cost(calibrated_h2d)
        prefill = _valid_cost(calibrated_prefill)
        visible = d2h * (pending_tokens + candidate_tokens) if d2h else None
        savings = None
        if host_free_tokens < candidate_tokens:
            return EvictionFeatures(candidate_tokens)
        if isfinite(horizon_s) and horizon_s > 0:
            cutoff = now - horizon_s
            recent = [
                key for timestamp, key in self.requests if cutoff <= timestamp <= now
            ]
            if h2d is not None and prefill is not None and recent and visible is not None:
                reused = [tokens for key in recent if (tokens := matched_tokens(key)) > 0]
                if not reused:
                    return EvictionFeatures(candidate_tokens, visible, 0.0)
                backup_tokens = sum(
                    tokens
                    for timestamp, tokens in self.backups
                    if cutoff <= timestamp <= now
                )
                residency_s = horizon_s
                if backup_tokens:
                    residency_s *= min(
                        1.0, (host_free_tokens - candidate_tokens) / backup_tokens
                    )
                usable_s = max(0.0, residency_s - visible)
                probability = -expm1(-len(reused) * usable_s / horizon_s)
                mean_tokens = sum(reused) / len(reused)
                savings = probability * mean_tokens * max(0.0, prefill - h2d)
        return EvictionFeatures(candidate_tokens, visible, savings)
