"""Runtime observations and a first calibrated HiCache eviction cost model."""

from collections import deque
from collections.abc import Callable, Sequence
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
        queued_tokens: int,
        inflight: Sequence[tuple[int, float | None]],
        blocking_write_back: bool,
        host_free_tokens: int,
        matched_tokens: Callable[[PrefixKey], int],
        horizon_s: float,
        calibrated_d2h: float | None,
        calibrated_h2d: float | None,
        calibrated_prefill: float | None,
    ) -> EvictionFeatures:
        """Estimate a FIFO backup and at most one extra Host hit after eviction.

        Only the first unfinished copy can have made progress. Its timestamp
        comes from a nonblocking observation that its start event was ready.
        Missing progress or a missed modeled deadline is unknown, not zero.
        A stream-fenced copy or a shared write-back batch can have an estimated
        completion but unknown incremental exposure over Drop. The first-hit
        model needs matching history.
        """
        if host_free_tokens < candidate_tokens:
            return EvictionFeatures(candidate_tokens)
        d2h = self.d2h_seconds_per_token or _valid_cost(calibrated_d2h)
        h2d = self.h2d_seconds_per_token or _valid_cost(calibrated_h2d)
        prefill = _valid_cost(calibrated_prefill)
        backup_ready = None
        if d2h is not None:
            if not inflight:
                backup_ready = d2h * (queued_tokens + candidate_tokens)
            else:
                head_tokens, observed_start = inflight[0]
                elapsed = None if observed_start is None else now - observed_start
                if elapsed is not None and 0 <= elapsed < d2h * head_tokens:
                    backup_ready = d2h * (
                        head_tokens
                        + sum(tokens for tokens, _ in inflight[1:])
                        + queued_tokens
                        + candidate_tokens
                    ) - elapsed
        visible = backup_ready if blocking_write_back and not queued_tokens else None
        savings = None
        if isfinite(horizon_s) and horizon_s > 0:
            cutoff = now - horizon_s
            recent = [
                key for timestamp, key in self.requests if cutoff <= timestamp <= now
            ]
            if h2d is not None and prefill is not None and backup_ready is not None:
                reused = [
                    min(tokens, candidate_tokens)
                    for key in recent
                    if (tokens := matched_tokens(key)) > 0
                ]
                if not reused:
                    return EvictionFeatures(candidate_tokens, visible)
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
                usable_s = max(0.0, residency_s - backup_ready)
                probability = -expm1(-len(reused) * usable_s / horizon_s)
                mean_tokens = sum(reused) / len(reused)
                savings = probability * mean_tokens * max(0.0, prefill - h2d)
        return EvictionFeatures(candidate_tokens, visible, savings)
