import math
import unittest

import numpy as np

from ga_engine import multiobjective
from ga_engine.fitness import FitnessComparator
from ga_engine.models import Individual
from ga_engine.multiobjective import (
    assign_crowding_distance,
    assign_rank_and_crowding,
    dominance_matrix,
    fronts_from_arrays,
    matrix_fronts,
    non_dominated_fronts,
    nsga2_order,
    sequential_fronts,
)


def make(fitness, violation=0.0):
    return Individual(np.zeros(1), tuple(map(float, fitness)), constraint_violation=violation)


class DominanceMatrixTests(unittest.TestCase):
    def test_matches_scalar_comparator_on_random_data(self):
        """Cross-check the vectorised matrix against the pairwise comparator."""
        rng = np.random.default_rng(0)
        fitness = np.round(rng.random((40, 3)), 1)  # rounding creates ties
        violation = np.where(rng.random(40) < 0.4, np.round(rng.random(40) * 3, 1), 0.0)
        matrix = dominance_matrix(fitness, violation)
        comparator = FitnessComparator(True, 1.0)
        for i in range(40):
            for j in range(40):
                expected = comparator.is_better(
                    tuple(fitness[i]), tuple(fitness[j]), float(violation[i]), float(violation[j])
                )
                self.assertEqual(bool(matrix[i, j]), expected, (i, j))

    def test_irreflexive(self):
        fitness = np.array([[1.0, 2.0], [1.0, 2.0]])
        self.assertFalse(dominance_matrix(fitness, np.zeros(2)).any())


class FrontTests(unittest.TestCase):
    def test_known_fronts(self):
        pop = [make(f) for f in [(1, 5), (2, 3), (4, 1), (3, 4), (5, 2), (6, 6)]]
        fronts = non_dominated_fronts(pop)
        self.assertEqual([sorted(f) for f in fronts], [[0, 1, 2], [3, 4], [5]])

    def test_every_index_appears_exactly_once(self):
        rng = np.random.default_rng(1)
        pop = [make(rng.random(2)) for _ in range(60)]
        flat = sorted(i for f in non_dominated_fronts(pop) for i in f)
        self.assertEqual(flat, list(range(60)))

    def test_infeasible_ranked_behind_feasible(self):
        pop = [make((9, 9), 0.0), make((0, 0), 1.0), make((0, 0), 2.0)]
        self.assertEqual(non_dominated_fronts(pop), [[0], [1], [2]])

    def test_empty(self):
        self.assertEqual(non_dominated_fronts([]), [])


class SequentialSortTests(unittest.TestCase):
    """The memory-light sort must give exactly the matrix sort's fronts."""

    def random_case(self, rng, count, objectives, infeasible_share=0.3):
        fitness = np.round(rng.random((count, objectives)) * 4, 1)  # rounding creates ties/duplicates
        fitness[rng.random((count, objectives)) < 0.02] = np.inf  # failed evaluations
        violation = np.where(
            rng.random(count) < infeasible_share, np.round(rng.random(count) * 3, 1) + 0.1, 0.0
        )
        return fitness, violation

    def test_matches_matrix_sort_on_random_data(self):
        rng = np.random.default_rng(4)
        for objectives in (2, 3, 5):
            for count in (1, 2, 7, 60, 300):
                for share in (0.0, 0.3, 1.0):
                    fitness, violation = self.random_case(rng, count, objectives, share)
                    with self.subTest(m=objectives, n=count, infeasible=share):
                        self.assertEqual(
                            sequential_fronts(fitness, violation), matrix_fronts(fitness, violation)
                        )

    def test_dispatch_threshold(self):
        rng = np.random.default_rng(5)
        fitness, violation = self.random_case(rng, 50, 2)
        original = multiobjective.MATRIX_SORT_LIMIT
        self.addCleanup(setattr, multiobjective, "MATRIX_SORT_LIMIT", original)
        multiobjective.MATRIX_SORT_LIMIT = 10
        self.assertEqual(fronts_from_arrays(fitness, violation), matrix_fronts(fitness, violation))

    def test_large_population_is_sorted_without_the_quadratic_matrix(self):
        rng = np.random.default_rng(6)
        count = 20_000  # the matrix sort would need ~1.2 GB of temporary booleans here
        fitness = rng.random((count, 3))
        fronts = fronts_from_arrays(fitness, np.zeros(count))
        self.assertEqual(sorted(i for front in fronts for i in front), list(range(count)))
        sample = rng.choice(count, 300, replace=False)
        subset_fronts = matrix_fronts(fitness[sample], np.zeros(300))
        rank = {i: r for r, front in enumerate(fronts) for i in front}
        # Within the sample, dominance must agree with the full ranking: a dominator ranks earlier.
        dominates = dominance_matrix(fitness[sample], np.zeros(300))
        for a, b in zip(*np.nonzero(dominates)):
            self.assertLess(rank[int(sample[a])], rank[int(sample[b])])
        self.assertGreater(len(subset_fronts), 1)

    def test_engine_results_do_not_depend_on_the_algorithm(self):
        from ga_engine import GeneticAlgorithm, RealRepresentation
        from ga_engine.benchmarks import zdt1

        def run():
            return GeneticAlgorithm(
                40, RealRepresentation(5, (0, 1)), zdt1, multi_objective=True, rng_seed=3
            ).run(max_generations=15)

        expected = run()
        original = multiobjective.MATRIX_SORT_LIMIT
        self.addCleanup(setattr, multiobjective, "MATRIX_SORT_LIMIT", original)
        multiobjective.MATRIX_SORT_LIMIT = 0
        got = run()
        self.assertEqual([i.fitness for i in got.pareto_front], [i.fitness for i in expected.pareto_front])


class CrowdingTests(unittest.TestCase):
    def test_boundaries_are_infinite_and_interior_finite(self):
        front = [make(f) for f in [(0, 4), (1, 3), (2, 2), (3, 1), (4, 0)]]
        assign_crowding_distance(front)
        self.assertTrue(math.isinf(front[0].crowding_distance))
        self.assertTrue(math.isinf(front[-1].crowding_distance))
        for individual in front[1:-1]:
            self.assertTrue(math.isfinite(individual.crowding_distance))
            # per objective: neighbour gap 2 / span 4 = 0.5; two objectives -> 1.0
            self.assertAlmostEqual(individual.crowding_distance, 1.0)

    def test_small_fronts_are_all_boundary(self):
        front = [make((0, 1)), make((1, 0))]
        assign_crowding_distance(front)
        self.assertTrue(all(math.isinf(i.crowding_distance) for i in front))

    def test_degenerate_span_is_ignored(self):
        front = [make((1, i)) for i in range(4)]
        assign_crowding_distance(front)
        self.assertTrue(all(i.crowding_distance >= 0 for i in front))


class OrderTests(unittest.TestCase):
    def test_order_sets_rank_and_prefers_front_then_crowding(self):
        pop = [make(f) for f in [(0, 4), (1, 3), (1.05, 2.95), (4, 0), (5, 5)]]
        order = nsga2_order(pop)
        self.assertEqual(order[-1], 4)  # dominated point is last
        self.assertEqual(pop[4].rank, 1)
        self.assertEqual({pop[i].rank for i in order[:4]}, {0})
        self.assertEqual(set(order[:2]), {0, 3})  # boundary points have infinite crowding

    def test_assign_rank_and_crowding_returns_fronts(self):
        pop = [make(f) for f in [(1, 2), (2, 1), (3, 3)]]
        fronts = assign_rank_and_crowding(pop)
        self.assertEqual(len(fronts), 2)
        self.assertEqual([i.rank for i in pop], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()
