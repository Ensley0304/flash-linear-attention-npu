"""Check centered per-channel gate factors at the C32 strong-decay edge."""

import math
import random
import unittest


class TestCenteredGateFactors(unittest.TestCase):
    def test_causal_scores_match_unscaled_definition(self):
        rng = random.Random(24634)
        rows, channels = 32, 8
        steps = [[-5.0 if k == 0 else -rng.uniform(0.01, 5.0)
                  for k in range(channels)] for _ in range(rows)]
        prefix = []
        running = [0.0] * channels
        for step in steps:
            running = [a + b for a, b in zip(running, step)]
            prefix.append(running)
        anchor = [value / 2 for value in prefix[-1]]
        q = [[rng.uniform(-1, 1) for _ in range(channels)] for _ in range(rows)]
        k = [[rng.uniform(-1, 1) for _ in range(channels)] for _ in range(rows)]
        q_score = [[q[i][c] * math.exp(prefix[i][c] - anchor[c])
                    for c in range(channels)] for i in range(rows)]
        k_minus = [[k[i][c] * math.exp(anchor[c] - prefix[i][c])
                    for c in range(channels)] for i in range(rows)]
        self.assertLessEqual(max(abs(prefix[i][c] - anchor[c])
                                 for i in range(rows) for c in range(channels)), 80)
        for i in range(rows):
            for j in range(i + 1):
                actual = sum(q_score[i][c] * k_minus[j][c]
                             for c in range(channels))
                expected = sum(q[i][c] * k[j][c] *
                               math.exp(prefix[i][c] - prefix[j][c])
                               for c in range(channels))
                self.assertAlmostEqual(actual, expected, delta=2e-12)

    def test_original_kminus_overflows_fp32_domain(self):
        fp32_max = (2 - 2**-23) * 2**127
        self.assertGreater(32 * 5, math.log(fp32_max))
        self.assertLess(32 * 5 / 2, math.log(fp32_max))


if __name__ == "__main__":
    unittest.main()
