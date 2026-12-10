"""Duplicate elimination (``eliminate_duplicates=True``)."""

import unittest

import numpy as np

from ga_engine import (
    BinaryRepresentation,
    GeneticAlgorithm,
    Individual,
    PermutationRepresentation,
    RealRepresentation,
    ReplacementMethod,
)
from ga_engine.benchmarks import onemax, sphere, zdt1
from ga_engine.migration import merge_immigrants


def distinct(ga):
    return len({ga.representation.genome_key(ind.genes) for ind in ga.population})


def two_bit_objectives(genes):
    ones = float(np.sum(genes))
    return ones, float(len(genes)) - ones


class GenomeKeyTests(unittest.TestCase):
    def test_equal_genomes_have_equal_keys(self):
        rep = BinaryRepresentation(5)
        a = np.array([1, 0, 1, 1, 0], dtype=np.int8)
        self.assertEqual(rep.genome_key(a), rep.genome_key(a.copy()))
        self.assertNotEqual(rep.genome_key(a), rep.genome_key(1 - a))
        hash(rep.genome_key(a))

    def test_object_genomes_are_keyed_by_value(self):
        rep = RealRepresentation(2)
        a = np.array(["x", 3], dtype=object)
        b = np.array(["x", 3], dtype=object)
        self.assertEqual(rep.genome_key(a), rep.genome_key(b))


class DuplicateEliminationTests(unittest.TestCase):
    def test_initial_population_is_distinct(self):
        # 16 possible genomes, 12 individuals: plain sampling repeats some.
        ga = GeneticAlgorithm(12, BinaryRepresentation(4), onemax, rng_seed=0, eliminate_duplicates=True)
        ga.initialize_population()
        self.assertEqual(distinct(ga), 12)
        plain = GeneticAlgorithm(12, BinaryRepresentation(4), onemax, rng_seed=0)
        plain.initialize_population()
        self.assertLess(distinct(plain), 12)

    def test_a_search_space_smaller_than_the_population_does_not_hang(self):
        ga = GeneticAlgorithm(
            10, BinaryRepresentation(2), onemax, rng_seed=1, eliminate_duplicates=True,
            replacement_method=ReplacementMethod.STEADY_STATE,
        )
        result = ga.run(max_generations=5)
        self.assertEqual(len(ga.population), 10)
        self.assertEqual(result.best_fitness, 0.0)

    def test_steady_state_population_stays_distinct(self):
        kwargs = dict(replacement_method=ReplacementMethod.STEADY_STATE, rng_seed=3)
        ga = GeneticAlgorithm(30, BinaryRepresentation(16), onemax, eliminate_duplicates=True, **kwargs)
        ga.run(max_generations=300)
        self.assertEqual(distinct(ga), 30)
        plain = GeneticAlgorithm(30, BinaryRepresentation(16), onemax, **kwargs)
        plain.run(max_generations=300)
        self.assertLess(distinct(plain), 30)  # converged copies of the optimum

    def test_multi_objective_population_stays_distinct(self):
        ga = GeneticAlgorithm(
            24, BinaryRepresentation(10), two_bit_objectives, multi_objective=True,
            rng_seed=2, eliminate_duplicates=True,
        )
        ga.run(max_generations=40)
        self.assertEqual(distinct(ga), 24)

    def test_generational_children_are_left_alone(self):
        # Real genomes never repeat by chance, so the option changes nothing here.
        def run(flag):
            ga = GeneticAlgorithm(20, RealRepresentation(4), sphere, rng_seed=5, eliminate_duplicates=flag)
            return ga.run(max_generations=15).best_fitness

        self.assertEqual(run(True), run(False))

    def test_permutation_runs_are_reproducible(self):
        def run():
            ga = GeneticAlgorithm(
                16, PermutationRepresentation(5), lambda order: float(order[0]), rng_seed=9,
                replacement_method=ReplacementMethod.STEADY_STATE, eliminate_duplicates=True,
            )
            ga.run(max_generations=30)
            return [ind.genes.tolist() for ind in ga.population]

        self.assertEqual(run(), run())

    def test_zdt1_with_duplicate_elimination_runs(self):
        ga = GeneticAlgorithm(
            20, RealRepresentation(5, (0.0, 1.0)), zdt1, multi_objective=True,
            rng_seed=0, eliminate_duplicates=True,
        )
        self.assertTrue(ga.run(max_generations=5).pareto_front)


class MergeImmigrantsTests(unittest.TestCase):
    def test_duplicate_immigrants_are_dropped_when_a_key_is_given(self):
        rep = BinaryRepresentation(3)
        resident = Individual(np.array([1, 0, 1], dtype=np.int8), 2.0)
        other = Individual(np.array([0, 0, 0], dtype=np.int8), 5.0)
        copy = Individual(np.array([1, 0, 1], dtype=np.int8), 2.0)
        new = Individual(np.array([0, 1, 1], dtype=np.int8), 1.0)
        common = dict(multi_objective=False, score=lambda ind: ind.fitness)
        merged = merge_immigrants([resident, other], [copy, new, new], 2, key=rep.genome_key, **common)
        self.assertEqual(sorted(ind.genes.tolist() for ind in merged), [[0, 1, 1], [1, 0, 1]])
        merged_plain = merge_immigrants([resident, other], [copy], 2, **common)
        self.assertEqual([ind.genes.tolist() for ind in merged_plain], [[1, 0, 1], [1, 0, 1]])


if __name__ == "__main__":
    unittest.main()
