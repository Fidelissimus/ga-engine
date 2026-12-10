import itertools
import unittest

import numpy as np

from ga_engine import ConfigurationError, GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import sphere, zdt1, zdt1_pareto_front
from ga_engine.metrics import gd, hypervolume, igd, objective_matrix
from ga_engine.models import Individual


def monte_carlo_hypervolume(points, reference, samples=200_000, seed=0):
    """Independent estimate: fraction of the reference box dominated by some point."""
    rng = np.random.default_rng(seed)
    low = points.min(axis=0)
    draws = rng.uniform(low, reference, size=(samples, len(reference)))
    dominated = np.zeros(samples, dtype=bool)
    for point in points:
        dominated |= np.all(draws >= point, axis=1)
    return dominated.mean() * np.prod(reference - low)


class HypervolumeTests(unittest.TestCase):
    def test_two_dimensional_values_computed_by_hand(self):
        self.assertAlmostEqual(hypervolume([[1, 1]], [2, 2]), 1.0)
        # Union of [1,3]x[2,3] (2) and [2,3]x[1,3] (2) minus overlap [2,3]x[2,3] (1).
        self.assertAlmostEqual(hypervolume([[1, 2], [2, 1]], [3, 3]), 3.0)

    def test_dominated_duplicate_and_outside_points_change_nothing(self):
        base = hypervolume([[1, 2], [2, 1]], [3, 3])
        noisy = [[1, 2], [2, 1], [2.5, 2.5], [1, 2], [5, 0.5], [0.5, 3.0]]
        self.assertAlmostEqual(hypervolume(noisy, [3, 3]), base)

    def test_one_and_three_dimensions(self):
        self.assertAlmostEqual(hypervolume([[0.25], [0.5]], [1.0]), 0.75)
        self.assertAlmostEqual(hypervolume([[0, 0, 0]], [1, 2, 3]), 6.0)
        # Two unit-cube corners overlapping in a 0.5 x 0.5 x 0.5 box.
        self.assertAlmostEqual(hypervolume([[0, 0, 0], [0.5, 0.5, 0.5]], [1, 1, 1]), 1.0)
        self.assertAlmostEqual(hypervolume([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], [1, 1, 1]), 0.5)

    def test_random_fronts_agree_with_monte_carlo(self):
        rng = np.random.default_rng(3)
        for dims in (2, 3, 4):
            points = rng.random((12, dims))
            reference = np.full(dims, 1.2)
            exact = hypervolume(points, reference)
            estimate = monte_carlo_hypervolume(points, reference)
            with self.subTest(dims=dims):
                self.assertAlmostEqual(exact, estimate, delta=0.01 * np.prod(reference))

    def test_true_zdt1_front_approaches_the_known_value(self):
        # Exact hypervolume of the continuous ZDT1 front for reference (1, 1) is 2/3.
        self.assertAlmostEqual(hypervolume(zdt1_pareto_front(2000), [1.0 + 1e-9, 1.0 + 1e-9]), 2 / 3, places=3)

    def test_invalid_inputs(self):
        self.assertEqual(hypervolume(np.empty((0, 2)), [1, 1]), 0.0)
        with self.assertRaises(ConfigurationError):
            hypervolume([[1, 2]], [3, 3, 3])
        with self.assertRaises(ConfigurationError):
            hypervolume([[1, 2]], [3, float("inf")])
        with self.assertRaises(ConfigurationError):
            hypervolume([1, 2, 3], [3])


class DistanceTests(unittest.TestCase):
    def test_identical_fronts_have_zero_distance(self):
        front = zdt1_pareto_front(50)
        self.assertEqual(igd(front, front), 0.0)
        self.assertEqual(gd(front, front), 0.0)

    def test_igd_penalises_missing_coverage_and_gd_does_not(self):
        reference = zdt1_pareto_front(101)
        half = reference[:51]  # converged, but covers only f1 <= 0.5
        self.assertEqual(gd(half, reference), 0.0)
        self.assertGreater(igd(half, reference), 0.05)

    def test_hand_computed_distances(self):
        self.assertAlmostEqual(gd([[0, 1]], [[0, 0], [3, 4]]), 1.0)
        self.assertAlmostEqual(igd([[0, 0]], [[0, 1], [3, 4]]), (1 + 5) / 2)

    def test_mismatched_or_empty_fronts(self):
        with self.assertRaises(ConfigurationError):
            igd([[0, 0]], [[0, 0, 0]])
        with self.assertRaises(ConfigurationError):
            gd(np.empty((0, 2)), [[0, 0]])


class InputFormTests(unittest.TestCase):
    def test_individuals_and_run_results_are_accepted(self):
        result = GeneticAlgorithm(
            30, RealRepresentation(5, (0, 1)), zdt1, multi_objective=True, rng_seed=1
        ).run(max_generations=10)
        from_result = objective_matrix(result)
        from_individuals = objective_matrix(result.pareto_front)
        np.testing.assert_array_equal(from_result, from_individuals)
        self.assertEqual(from_result.shape, (len(result.pareto_front), 2))
        self.assertGreater(hypervolume(result, [1.1, 11.0]), 0.0)

    def test_single_objective_result_is_rejected(self):
        result = GeneticAlgorithm(10, RealRepresentation(2), sphere, rng_seed=1).run(max_generations=1)
        with self.assertRaises(ConfigurationError):
            objective_matrix(result)

    def test_individual_list_with_tuples(self):
        front = [Individual(np.zeros(1), (float(a), float(b))) for a, b in itertools.product((0, 1), (1, 0))]
        self.assertEqual(objective_matrix(front).shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
