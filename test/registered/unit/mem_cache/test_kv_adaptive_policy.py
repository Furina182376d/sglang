import unittest

from sglang.srt.mem_cache.kv_adaptive_features import EvictionObservations
from sglang.srt.mem_cache.kv_adaptive_policy import (
    EvictionAction,
    EvictionFeatures,
    RestoreAction,
    RestoreFeatures,
    choose_eviction,
    choose_restore,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestKVAdaptivePolicy(unittest.TestCase):
    def test_unimplemented_eviction_defers_to_native(self):
        features = EvictionFeatures(candidate_tokens=128)
        self.assertIsNone(features.visible_d2h_seconds)
        self.assertIsNone(features.expected_future_restore_net_savings_seconds)
        self.assertIs(choose_eviction(features), EvictionAction.NATIVE)

    def test_unimplemented_restore_defers_to_native(self):
        features = RestoreFeatures(
            input_tokens=256, gpu_prefix_tokens=64, host_hit_tokens=128
        )
        self.assertIsNone(features.visible_h2d_seconds)
        self.assertIs(choose_restore(features), RestoreAction.NATIVE)


class TestEvictionObservations(unittest.TestCase):
    def setUp(self):
        self.observations = EvictionObservations()

    def estimate(self, **overrides):
        params = dict(
            now=100.0,
            candidate_tokens=100,
            queued_tokens=0,
            inflight=(),
            blocking_write_back=True,
            host_free_tokens=1000,
            matched_tokens=lambda key: {"target": 100, "partial": 50}.get(key, 0),
            horizon_s=30.0,
            calibrated_d2h=0.001,
            calibrated_h2d=0.002,
            calibrated_prefill=0.003,
        )
        params.update(overrides)
        return self.observations.estimate(**params)

    def test_candidate_cost_without_reuse_history(self):
        result = self.estimate()
        self.assertEqual(result.candidate_tokens, 100)
        self.assertAlmostEqual(result.visible_d2h_seconds, 0.1)
        self.assertIsNone(result.expected_future_restore_net_savings_seconds)

    def test_completed_transfer_updates_the_cost(self):
        self.observations.observe_transfer(100, 0.2, h2d=False)
        self.assertAlmostEqual(self.estimate().visible_d2h_seconds, 0.2)

    def test_only_the_fifo_head_has_elapsed_service(self):
        result = self.estimate(inflight=((200, 99.9), (300, None)))
        self.assertAlmostEqual(result.visible_d2h_seconds, 0.5)
        later = self.estimate(inflight=((200, 99.81), (300, None)))
        self.assertAlmostEqual(later.visible_d2h_seconds, 0.41)

    def test_unobserved_or_overdue_head_is_unknown(self):
        self.observations.requests.append((99.0, "target"))
        for start in (None, 98.0, 101.0):
            with self.subTest(start=start):
                result = self.estimate(inflight=((200, start),))
                self.assertIsNone(result.visible_d2h_seconds)
                self.assertIsNone(result.expected_future_restore_net_savings_seconds)

    def test_stream_fence_keeps_exposure_unknown_not_completion(self):
        self.observations.requests.append((99.0, "target"))
        fenced = self.estimate(blocking_write_back=False)
        self.assertIsNone(fenced.visible_d2h_seconds)
        self.assertEqual(
            fenced.expected_future_restore_net_savings_seconds,
            self.estimate().expected_future_restore_net_savings_seconds,
        )

    def test_shared_writeback_batch_keeps_incremental_exposure_unknown(self):
        self.observations.requests.append((99.0, "target"))
        shared = self.estimate(queued_tokens=100)
        self.assertIsNone(shared.visible_d2h_seconds)
        self.assertGreater(shared.expected_future_restore_net_savings_seconds, 0)

    def test_past_reuse_and_host_budget_change_expected_savings(self):
        self.observations.requests.extend([(70.1, "other"), (69.0, "target")])
        self.assertIsNone(self.estimate().expected_future_restore_net_savings_seconds)
        self.observations.requests.append((99.0, "target"))
        ample = self.estimate().expected_future_restore_net_savings_seconds
        self.assertGreater(ample, 0)
        self.observations.backups.append((99.0, 300))
        tight = self.estimate(host_free_tokens=200).expected_future_restore_net_savings_seconds
        self.assertGreater(ample, tight)
        self.assertIsNone(self.estimate(host_free_tokens=99).visible_d2h_seconds)

    def test_partial_reuse_credits_only_matched_tokens(self):
        self.observations.requests.append((99.0, "target"))
        full = self.estimate().expected_future_restore_net_savings_seconds
        self.observations.requests.clear()
        self.observations.requests.append((99.0, "partial"))
        partial = self.estimate().expected_future_restore_net_savings_seconds
        self.assertAlmostEqual(partial, full / 2)

    def test_known_nonpositive_path_gain_is_zero(self):
        self.observations.requests.append((99.0, "target"))
        self.assertEqual(
            self.estimate(calibrated_prefill=0.001).expected_future_restore_net_savings_seconds,
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
