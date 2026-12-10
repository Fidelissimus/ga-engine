"""CSV export of statistics and individuals."""

import csv
import io
import math
import os
import tempfile
import unittest

import numpy as np

from ga_engine import GeneticAlgorithm, Individual, IslandModel, RealRepresentation
from ga_engine.benchmarks import sphere, zdt1
from ga_engine.export import individuals_to_csv, read_stats_csv, stats_to_csv


def single_result():
    return GeneticAlgorithm(10, RealRepresentation(3), sphere, rng_seed=1).run(max_generations=4)


def multi_result():
    ga = GeneticAlgorithm(12, RealRepresentation(3, (0.0, 1.0)), zdt1, multi_objective=True, rng_seed=2)
    return ga.run(max_generations=4)


class StatsCsvTests(unittest.TestCase):
    def test_single_objective_round_trip_is_exact(self):
        result = single_result()
        back = read_stats_csv(io.StringIO(stats_to_csv(result)))
        self.assertEqual(list(back), list(result.stats))
        self.assertEqual(back["best_fitness"], result.stats["best_fitness"])
        self.assertEqual(back["generation"], [float(g) for g in result.stats["generation"]])
        # The success ratio is None before any adaptation: an empty cell.
        self.assertEqual(back["mutation_success_ratio"], [None] * 5)

    def test_tuple_statistics_become_one_column_per_objective(self):
        result = multi_result()
        back = read_stats_csv(io.StringIO(stats_to_csv(result.stats)))
        self.assertIn("best_fitness[0]", back)
        self.assertIn("best_fitness[1]", back)
        self.assertNotIn("best_fitness", back)
        self.assertEqual(back["mean_fitness[1]"], [row[1] for row in result.stats["mean_fitness"]])

    def test_writes_to_paths_and_open_files(self):
        result = single_result()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "stats.csv")
            self.assertIsNone(stats_to_csv(result, path))
            with open(path, newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 1 + len(result.stats["generation"]))
        buffer = io.StringIO()
        self.assertIsNone(stats_to_csv(result, buffer))
        self.assertEqual(buffer.getvalue(), stats_to_csv(result))

    def test_island_stats_and_ragged_columns(self):
        islands = [GeneticAlgorithm(10, RealRepresentation(2), sphere, rng_seed=i) for i in range(2)]
        result = IslandModel(islands, migration_interval=2).run(max_generations=3)
        for table in result.island_stats:
            self.assertIn("best_fitness", read_stats_csv(io.StringIO(stats_to_csv(table))))
        ragged = stats_to_csv({"a": [1, 2, 3], "b": [0.5]})
        self.assertEqual(ragged.splitlines(), ["a,b", "1,0.5", "2,", "3,"])

    def test_empty_stats(self):
        self.assertEqual(stats_to_csv({}), "\n")
        self.assertEqual(read_stats_csv(io.StringIO("")), {})


class IndividualsCsvTests(unittest.TestCase):
    def test_pareto_front_columns(self):
        result = multi_result()
        rows = list(csv.DictReader(io.StringIO(individuals_to_csv(result))))
        self.assertEqual(len(rows), len(result.pareto_front))
        self.assertEqual(
            list(rows[0]),
            ["gene_0", "gene_1", "gene_2", "f_0", "f_1", "constraint_violation", "rank",
             "crowding_distance", "age"],
        )
        first = result.pareto_front[0]
        self.assertEqual(float(rows[0]["f_1"]), first.fitness[1])
        self.assertEqual(float(rows[0]["gene_2"]), float(first.genes[2]))

    def test_single_objective_uses_one_fitness_column(self):
        result = single_result()
        rows = list(csv.DictReader(io.StringIO(individuals_to_csv(result))))
        self.assertEqual(len(rows), 1)  # the best individual
        self.assertEqual(float(rows[0]["fitness"]), result.best_fitness)

    def test_infinite_values_and_mismatched_individuals(self):
        failed = Individual(np.zeros(2), math.inf, crowding_distance=math.inf)
        rows = list(csv.DictReader(io.StringIO(individuals_to_csv([failed]))))
        self.assertEqual(float(rows[0]["fitness"]), math.inf)
        with self.assertRaises(ValueError):
            individuals_to_csv([Individual(np.zeros(2), 1.0), Individual(np.zeros(3), 1.0)])
        with self.assertRaises(ValueError):
            individuals_to_csv([Individual(np.zeros(2), 1.0), Individual(np.zeros(2), (1.0, 2.0))])


if __name__ == "__main__":
    unittest.main()
