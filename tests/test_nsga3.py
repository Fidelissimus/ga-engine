"""NSGA-III: reference directions, niching survival and engine integration."""

import functools
import math
import os
import tempfile
import unittest

import numpy as np

from ga_engine import ConfigurationError, GeneticAlgorithm, MultiObjectiveAlgorithm, RealRepresentation
from ga_engine.benchmarks import dtlz2, dtlz2_pareto_front, zdt1
from ga_engine.metrics import igd
from ga_engine.nsga3 import (
    associate,
    default_partitions,
    direction_count,
    normalize,
    nsga3_select,
    reference_directions,
)


def nsga3(population_size, objectives=3, **kwargs):
    return GeneticAlgorithm(
        population_size,
        RealRepresentation(objectives + 4, (0.0, 1.0)),
        functools.partial(dtlz2, objectives=objectives),
        multi_objective=True,
        multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3,
        **kwargs,
    )


class ReferenceDirectionTests(unittest.TestCase):
    def test_das_dennis_lattice(self):
        for m, p in ((2, 4), (3, 12), (5, 3)):
            directions = reference_directions(m, p)
            self.assertEqual(directions.shape, (direction_count(m, p), m))
            np.testing.assert_allclose(directions.sum(axis=1), 1.0)
            self.assertTrue(np.all(directions >= 0.0))
            self.assertEqual(len(np.unique(directions, axis=0)), len(directions))
        self.assertEqual(direction_count(3, 12), 91)
        np.testing.assert_allclose(reference_directions(2, 2), [[1, 0], [0.5, 0.5], [0, 1]])

    def test_invalid_arguments(self):
        for m, p in ((1, 3), (3, 0)):
            with self.assertRaises(ValueError):
                reference_directions(m, p)

    def test_default_partitions_fit_the_population(self):
        self.assertEqual(default_partitions(3, 92), 12)  # 91 directions
        self.assertEqual(default_partitions(3, 90), 11)  # 78 directions
        self.assertEqual(default_partitions(5, 100), 4)  # 70 directions
        self.assertEqual(default_partitions(10, 5), 1)  # never below one partition


class NichingTests(unittest.TestCase):
    def test_normalize_maps_extreme_points_to_unit_intercepts(self):
        fitness = np.array([[2.0, 10.0], [4.0, 6.0], [6.0, 2.0]])
        normalized = normalize(fitness, np.ones(3, dtype=bool))
        np.testing.assert_allclose(normalized.min(axis=0), [0.0, 0.0])
        np.testing.assert_allclose(normalized[0], [0.0, 1.0])
        np.testing.assert_allclose(normalized[2], [1.0, 0.0])

    def test_associate_picks_the_nearest_direction(self):
        directions = reference_directions(2, 2)
        niche, distance = associate(np.array([[1.0, 0.01], [0.5, 0.52], [0.0, 2.0]]), directions)
        self.assertEqual(niche.tolist(), [0, 1, 2])
        self.assertAlmostEqual(distance[2], 0.0)

    def test_last_front_is_filled_one_per_direction(self):
        # A crowded cluster near f1 = 0 and three spread points; all non-dominated.
        cluster = [(0.01 * i, 1.0 - 0.01 * i) for i in range(6)]
        spread = [(0.5, 0.5), (0.75, 0.25), (1.0, 0.0)]
        fitness = np.array(cluster + spread)
        chosen = nsga3_select(fitness, np.zeros(len(fitness)), 4, reference_directions(2, 3),
                              np.random.default_rng(0))
        self.assertEqual(len(chosen), 4)
        self.assertEqual(len(set(chosen)), 4)
        picked = fitness[chosen]
        self.assertEqual(int(np.sum(picked[:, 0] < 0.1)), 1)  # only one from the cluster

    def test_whole_better_fronts_are_kept(self):
        fitness = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
        chosen = nsga3_select(fitness, np.zeros(5), 3, reference_directions(2, 4),
                              np.random.default_rng(1))
        self.assertEqual(sorted(chosen[:2]), [0, 1])
        self.assertIn(chosen[2], (2, 3))

    def test_non_finite_rows_are_admitted_last(self):
        fitness = np.array([[0.0, 1.0], [math.inf, math.inf], [1.0, 0.0], [0.5, 0.5]])
        chosen = nsga3_select(fitness, np.zeros(4), 3, reference_directions(2, 2),
                              np.random.default_rng(2))
        self.assertEqual(sorted(chosen), [0, 2, 3])
        everything = nsga3_select(fitness, np.zeros(4), 4, reference_directions(2, 2),
                                  np.random.default_rng(2))
        self.assertEqual(sorted(everything), [0, 1, 2, 3])


class EngineTests(unittest.TestCase):
    def test_configuration_is_validated(self):
        rep = RealRepresentation(4, (0.0, 1.0))
        with self.assertRaises(ConfigurationError):
            GeneticAlgorithm(20, rep, zdt1, multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3)
        with self.assertRaises(ConfigurationError):
            GeneticAlgorithm(20, rep, zdt1, multi_objective=True, reference_partitions=4)
        for bad in (0, 2.5, True):
            with self.subTest(partitions=bad), self.assertRaises(ConfigurationError):
                nsga3(20, reference_partitions=bad)
        with self.assertRaises(ConfigurationError):
            GeneticAlgorithm(20, rep, zdt1, multi_objective=True, multi_objective_algorithm="nsga3")

    def test_nsga3_spreads_better_than_nsga2_on_three_objectives(self):
        front = dtlz2_pareto_front(3, 12)
        scores = {}
        for algorithm in MultiObjectiveAlgorithm:
            ga = GeneticAlgorithm(
                92, RealRepresentation(7, (0.0, 1.0)), dtlz2, multi_objective=True,
                multi_objective_algorithm=algorithm, rng_seed=4,
            )
            scores[algorithm] = igd(ga.run(max_generations=60), front)
        self.assertLess(scores[MultiObjectiveAlgorithm.NSGA3], scores[MultiObjectiveAlgorithm.NSGA2] / 2)

    def test_explicit_partitions_are_used(self):
        ga = nsga3(30, reference_partitions=3)
        ga.run(max_generations=2)
        self.assertEqual(len(ga.survival.reference_directions(3)), direction_count(3, 3))

    def test_seeded_runs_and_checkpoint_resume_are_deterministic(self):
        straight = nsga3(24, rng_seed=7)
        straight.run(max_generations=8)
        first = nsga3(24, rng_seed=7)
        first.run(max_generations=4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "nsga3.json")
            first.save_checkpoint(path)
            resumed = nsga3(24, rng_seed=99)
            resumed.load_checkpoint(path)
        resumed.run(max_generations=8, resume=True)
        self.assertEqual(
            [ind.fitness for ind in straight.population],
            [ind.fitness for ind in resumed.population],
        )

    def test_dtlz2_true_front_lies_on_the_unit_sphere(self):
        front = dtlz2_pareto_front(4, 5)
        np.testing.assert_allclose(np.linalg.norm(front, axis=1), 1.0)
        optimum = np.concatenate([np.array([0.3, 0.6, 0.9]), np.full(5, 0.5)])
        self.assertAlmostEqual(float(np.linalg.norm(dtlz2(optimum, objectives=4))), 1.0)
        batch = dtlz2(np.stack([optimum, optimum]), objectives=4)
        self.assertEqual(batch.shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
