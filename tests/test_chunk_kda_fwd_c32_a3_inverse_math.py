"""CPU algebra check for the proposed single-owner C32 S2 forward solve.

This compares the recurrence against an independent Gauss-Jordan inversion;
it does not exercise Ascend C instructions or claim A3 kernel precision.
"""

import random
import unittest


SIZE = 32


def identity():
    return [[float(i == j) for j in range(SIZE)] for i in range(SIZE)]


def forward_solve_unit_lower32(lower):
    inverse = identity()
    for k in range(SIZE - 1):
        for row in range(k + 1, SIZE):
            coefficient = lower[row][k]
            inverse[row] = [a - coefficient * b
                            for a, b in zip(inverse[row], inverse[k])]
    return inverse


def gauss_jordan_inverse(matrix):
    aug = [row[:] + eye for row, eye in zip(matrix, identity())]
    for col in range(SIZE):
        pivot = aug[col][col]
        aug[col] = [value / pivot for value in aug[col]]
        for row in range(SIZE):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [a - factor * b for a, b in zip(aug[row], aug[col])]
    return [row[SIZE:] for row in aug]


class TestChunkKdaC32InverseMath(unittest.TestCase):
    def test_random_strictly_lower_matrices(self):
        rng = random.Random(24632)
        for scale in (0.001, 0.01, 0.05):
            lower = [[rng.gauss(0, scale) if j < i else 0.0
                      for j in range(SIZE)] for i in range(SIZE)]
            matrix = [[float(i == j) + lower[i][j] for j in range(SIZE)]
                      for i in range(SIZE)]
            actual = forward_solve_unit_lower32(lower)
            expected = gauss_jordan_inverse(matrix)
            for row in range(SIZE):
                for col in range(SIZE):
                    self.assertAlmostEqual(actual[row][col], expected[row][col], delta=2e-6)

    def test_beta_row_scaling_and_causal_mask(self):
        rng = random.Random(24633)
        beta = [rng.uniform(0.05, 0.95) for _ in range(SIZE)]
        score = [[rng.gauss(0, 0.02) for _ in range(SIZE)] for _ in range(SIZE)]
        lower = [[beta[i] * score[i][j] if j < i else 0.0
                  for j in range(SIZE)] for i in range(SIZE)]
        matrix = [[float(i == j) + lower[i][j] for j in range(SIZE)]
                  for i in range(SIZE)]
        actual = forward_solve_unit_lower32(lower)
        for row in range(SIZE):
            for col in range(SIZE):
                residual = sum(matrix[row][k] * actual[k][col] for k in range(SIZE))
                self.assertAlmostEqual(residual, float(row == col), delta=2e-6)
                if col > row:
                    self.assertEqual(actual[row][col], 0.0)


if __name__ == "__main__":
    unittest.main()
