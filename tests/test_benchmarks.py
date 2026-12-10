import math
import pickle
import unittest

import numpy as np

from ga_engine import benchmarks
from ga_engine.benchmarks import (
    KnapsackProblem,
    TspProblem,
    ackley,
    onemax,
    rastrigin,
    rosenbrock,
    sphere,
    zdt1,
    zdt1_pareto_front,
)


class KnownOptimaTests(unittest.TestCase):
    def test_minima(self):
        self.assertEqual(sphere(np.zeros(4)), 0.0)
        self.assertEqual(rastrigin(np.zeros(4)), 0.0)
        self.assertEqual(rosenbrock(np.ones(4)), 0.0)
        self.assertAlmostEqual(ackley(np.zeros(4)), 0.0, places=12)
        self.assertEqual(onemax(np.ones(8, dtype=np.int8)), 0.0)

    def test_zdt1_optimal_points_lie_on_the_sampled_front(self):
        x = np.zeros(6)
        for f1 in (0.0, 0.25, 1.0):
            x[0] = f1
            self.assertAlmostEqual(zdt1(x)[1], 1.0 - math.sqrt(f1))
        front = zdt1_pareto_front(5)
        self.assertEqual(front.shape, (5, 2))
        np.testing.assert_allclose(front[:, 1], 1.0 - np.sqrt(front[:, 0]))


class MatrixInputTests(unittest.TestCase):
    """Every vectorisable problem gives, per row, what it gives for that row alone."""

    def test_rows_match_single_genome_calls(self):
        rng = np.random.default_rng(0)
        real = rng.uniform(0.0, 1.0, (7, 5))
        bits = rng.integers(0, 2, (7, 9)).astype(np.int8)
        knapsack = KnapsackProblem.random(9, seed=3)
        cases = {
            "sphere": (sphere, real),
            "rastrigin": (rastrigin, real),
            "rosenbrock": (rosenbrock, real),
            "ackley": (ackley, real),
            "zdt1": (zdt1, real),
            "onemax": (onemax, bits),
            "knapsack.objective": (knapsack.objective, bits),
            "knapsack.constraint": (knapsack.constraint, bits),
        }
        for name, (function, matrix) in cases.items():
            with self.subTest(name):
                batch = np.asarray(function(matrix))
                rows = np.asarray([function(row) for row in matrix])
                self.assertEqual(batch.shape, rows.shape)
                np.testing.assert_allclose(batch, rows, rtol=1e-12, atol=1e-12)

    def test_single_genome_results_are_python_scalars(self):
        x = np.linspace(0.1, 0.9, 4)
        for function in (sphere, rastrigin, rosenbrock, ackley, onemax):
            self.assertIsInstance(function(x), float)
        self.assertIsInstance(zdt1(x), tuple)


class PicklabilityTests(unittest.TestCase):
    def test_problems_survive_pickling(self):
        for problem in (sphere, zdt1, KnapsackProblem.random(5), TspProblem.random(5)):
            self.assertIsNotNone(pickle.loads(pickle.dumps(problem)))
        self.assertTrue(callable(benchmarks.TspProblem.random(4)))


if __name__ == "__main__":
    unittest.main()
