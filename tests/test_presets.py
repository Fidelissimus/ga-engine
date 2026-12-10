"""recommend_settings: starting settings derived from the problem."""

import functools
import unittest

from ga_engine import (
    BinaryRepresentation,
    ConfigurationError,
    GeneticAlgorithm,
    MultiObjectiveAlgorithm,
    MutationMethod,
    PermutationRepresentation,
    RealRepresentation,
)
from ga_engine.benchmarks import TspProblem, dtlz2, sphere, zdt1
from ga_engine.nsga3 import direction_count
from ga_engine.presets import MAX_POPULATION, MIN_POPULATION, recommend_settings


class RecommendSettingsTests(unittest.TestCase):
    def test_population_scales_with_dimensions_within_limits(self):
        self.assertEqual(recommend_settings(RealRepresentation(2)).engine_kwargs["population_size"], MIN_POPULATION)
        self.assertEqual(recommend_settings(RealRepresentation(8)).engine_kwargs["population_size"], 80)
        self.assertEqual(recommend_settings(BinaryRepresentation(500)).engine_kwargs["population_size"], MAX_POPULATION)

    def test_single_objective_settings_build_and_run(self):
        rep = RealRepresentation(5, (-5.0, 5.0))
        preset = recommend_settings(rep, evaluations=2000, seed=3)
        self.assertEqual(preset.run_kwargs, {"max_generations": 2000 // 50 - 1})
        ga = GeneticAlgorithm(representation=rep, fitness_function=sphere, **preset.engine_kwargs)
        result = ga.run(**preset.run_kwargs)
        self.assertLessEqual(result.evaluations, 2000)
        self.assertTrue(preset.notes)

    def test_permutations_use_inversion(self):
        preset = recommend_settings(PermutationRepresentation(12))
        self.assertEqual(preset.engine_kwargs["mutation_method"], MutationMethod.INVERSION)
        tsp = TspProblem.random(12, seed=1)
        GeneticAlgorithm(representation=PermutationRepresentation(12), fitness_function=tsp,
                         **preset.engine_kwargs).run(max_generations=2)

    def test_two_objectives_use_nsga2_with_duplicate_elimination(self):
        preset = recommend_settings(RealRepresentation(6, (0, 1)), objectives=2)
        kwargs = preset.engine_kwargs
        self.assertTrue(kwargs["multi_objective"] and kwargs["eliminate_duplicates"])
        self.assertNotIn("multi_objective_algorithm", kwargs)
        GeneticAlgorithm(representation=RealRepresentation(6, (0, 1)), fitness_function=zdt1,
                         **kwargs).run(max_generations=2)

    def test_many_objectives_use_nsga3_with_a_covering_population(self):
        # 10 objectives: the lattice fitting 140 individuals has only 55 directions, so the
        # finer 220-direction lattice is chosen and the population grows to cover it.
        many = recommend_settings(RealRepresentation(14, (0.0, 1.0)), objectives=10)
        self.assertEqual(many.engine_kwargs["population_size"], 220)
        self.assertTrue(any("raised to 220" in note for note in many.notes))
        for objectives in (3, 5, 8, 10):
            with self.subTest(objectives=objectives):
                rep = RealRepresentation(objectives + 4, (0.0, 1.0))
                kwargs = recommend_settings(rep, objectives=objectives).engine_kwargs
                self.assertEqual(kwargs["multi_objective_algorithm"], MultiObjectiveAlgorithm.NSGA3)
                directions = direction_count(objectives, kwargs["reference_partitions"])
                self.assertGreaterEqual(kwargs["population_size"], directions)
                self.assertGreaterEqual(directions, kwargs["population_size"] // 2)
        rep = RealRepresentation(7, (0.0, 1.0))
        preset = recommend_settings(rep, objectives=3, evaluations=5000)
        ga = GeneticAlgorithm(representation=rep, fitness_function=functools.partial(dtlz2, objectives=3),
                              **preset.engine_kwargs)
        self.assertLessEqual(ga.run(**preset.run_kwargs).evaluations, 5000)

    def test_invalid_arguments(self):
        rep = RealRepresentation(3)
        for kwargs in ({"objectives": 0}, {"objectives": 1.5}, {"evaluations": 0}, {"evaluations": 40}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ConfigurationError):
                recommend_settings(rep, **kwargs)


if __name__ == "__main__":
    unittest.main()
