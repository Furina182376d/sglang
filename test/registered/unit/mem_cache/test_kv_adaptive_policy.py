import unittest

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
        self.assertIsNone(features.expected_reuse_count)
        self.assertIs(choose_eviction(features), EvictionAction.NATIVE)

    def test_unimplemented_restore_defers_to_native(self):
        features = RestoreFeatures(
            input_tokens=256, gpu_prefix_tokens=64, host_hit_tokens=128
        )
        self.assertIsNone(features.visible_h2d_seconds)
        self.assertIs(choose_restore(features), RestoreAction.NATIVE)


if __name__ == "__main__":
    unittest.main()
