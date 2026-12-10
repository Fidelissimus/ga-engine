"""MixedRepresentation: real, integer and categorical genes in one genome."""

import os
import tempfile
import unittest
from collections import Counter

import numpy as np

from ga_engine import (
    CategoricalGene,
    CheckpointError,
    ConfigurationError,
    CrossoverMethod,
    GeneticAlgorithm,
    IntegerGene,
    MixedRepresentation,
    MutationMethod,
    RealGene,
)

SPECS = {
    "rate": RealGene(-4.0, -1.0),
    "layers": IntegerGene(1, 8),
    "activation": CategoricalGene(["relu", "tanh", "gelu"]),
}


def representation():
    return MixedRepresentation(SPECS)


def cost(genes):
    rate, layers, activation = genes
    return float((rate + 2.5) ** 2 + (layers - 3) ** 2 + (0.0 if activation == 2 else 1.0))


class ConstructionTests(unittest.TestCase):
    def test_invalid_specs(self):
        for genes in (
            [],
            [RealGene(1.0, 1.0)],
            [RealGene(0.0, float("inf"))],
            [IntegerGene(3, 1)],
            [IntegerGene(0.5, 2)],
            [CategoricalGene([])],
            [(0.0, 1.0)],
        ):
            with self.subTest(genes=genes), self.assertRaises(ConfigurationError):
                MixedRepresentation(genes)

    def test_single_value_genes_are_allowed(self):
        rep = MixedRepresentation([IntegerGene(5, 5), CategoricalGene(["only"])])
        genes = rep.random_individual(np.random.default_rng(0))
        self.assertEqual(rep.decode(genes), [5, "only"])
        mutated = rep.mutate(genes, MutationMethod.GAUSSIAN, np.random.default_rng(0), mutation_prob=1.0)
        np.testing.assert_array_equal(mutated, genes)


class ValueTests(unittest.TestCase):
    def test_decode_and_encode_round_trip(self):
        rep = representation()
        values = {"rate": -2.0, "layers": 4, "activation": "gelu"}
        genes = rep.encode(values)
        np.testing.assert_array_equal(genes, [-2.0, 4.0, 2.0])
        self.assertEqual(rep.decode(genes), values)
        unnamed = MixedRepresentation(list(SPECS.values()))
        self.assertEqual(unnamed.decode(genes), [-2.0, 4, "gelu"])
        np.testing.assert_array_equal(unnamed.encode([-2.0, 4, "gelu"]), genes)

    def test_encode_rejects_bad_values(self):
        rep = representation()
        for values in (
            {"rate": -2.0, "layers": 4},
            {"rate": -2.0, "layers": 4, "activation": "sigmoid"},
            {"rate": 0.0, "layers": 4, "activation": "relu"},
            {"rate": -2.0, "layers": 4.5, "activation": "relu"},
        ):
            with self.subTest(values=values), self.assertRaises(ConfigurationError):
                rep.encode(values)
        with self.assertRaises(ConfigurationError):
            MixedRepresentation(list(SPECS.values())).encode({"rate": -2.0})
        with self.assertRaises(ConfigurationError):
            rep.encode([-2.0, 4])

    def test_validate_and_repair(self):
        rep = representation()
        self.assertTrue(rep.validate(np.array([-2.0, 4.0, 1.0])))
        for genes in ([-2.0, 4.5, 1.0], [-2.0, 4.0, 3.0], [-5.0, 4.0, 1.0], [-2.0, 4.0], [np.nan, 4.0, 1.0]):
            self.assertFalse(rep.validate(np.array(genes)), genes)
        repaired = rep.repair(np.array([9.0, 4.6, -3.0]))
        np.testing.assert_array_equal(repaired, [-1.0, 5.0, 0.0])
        self.assertTrue(rep.validate(rep.repair(np.array([np.nan, np.inf, -np.inf]))))


class OperatorTests(unittest.TestCase):
    def setUp(self):
        self.rep = representation()
        self.rng = np.random.default_rng(1)

    def test_discrete_values_are_drawn_uniformly(self):
        draws = np.array([self.rep.random_individual(self.rng) for _ in range(8000)])
        layers = Counter(draws[:, 1].astype(int))
        self.assertEqual(sorted(layers), list(range(1, 9)))
        self.assertLess(max(layers.values()) / min(layers.values()), 1.25)  # ends are not halved
        self.assertEqual(sorted(Counter(draws[:, 2].astype(int))), [0, 1, 2])

    def test_every_operator_keeps_genomes_valid(self):
        for method in self.rep.SUPPORTED_CROSSOVERS:
            for _ in range(30):
                a, b = self.rep.random_individual(self.rng), self.rep.random_individual(self.rng)
                for child in self.rep.crossover(a, b, method, self.rng):
                    self.assertTrue(self.rep.validate(child), method)
        for method in self.rep.SUPPORTED_MUTATIONS:
            for _ in range(30):
                genes = self.rep.random_individual(self.rng)
                self.assertTrue(self.rep.validate(self.rep.mutate(genes, method, self.rng, mutation_prob=1.0)))

    def test_blending_crossovers_copy_categories_from_a_parent(self):
        a, b = np.array([-3.0, 2.0, 0.0]), np.array([-2.0, 7.0, 2.0])
        for method in (CrossoverMethod.SBX, CrossoverMethod.BLX_ALPHA):
            for _ in range(100):
                c1, c2 = self.rep.crossover(a, b, method, self.rng, **({"probability": 1.0} if method == CrossoverMethod.SBX else {}))
                self.assertEqual({c1[2], c2[2]}, {0.0, 2.0})  # never the "average" category 1

    def test_mutated_discrete_genes_always_change(self):
        genes = self.rep.encode({"rate": -2.0, "layers": 4, "activation": "tanh"})
        for method in (MutationMethod.GAUSSIAN, MutationMethod.POLYNOMIAL):
            for _ in range(200):
                mutated = self.rep.mutate(genes, method, self.rng, mutation_prob=1.0)
                self.assertNotEqual(mutated[1], 4.0)
                self.assertNotEqual(mutated[2], 1.0)
            untouched = self.rep.mutate(genes, method, self.rng, mutation_prob=0.0)
            np.testing.assert_array_equal(untouched, genes)


class EngineTests(unittest.TestCase):
    def test_solves_a_mixed_problem(self):
        rep = representation()
        found = 0
        for seed in range(10):
            result = GeneticAlgorithm(30, rep, cost, rng_seed=seed).run(max_generations=60)
            values = rep.decode(result.best_individual.genes)
            found += values["layers"] == 3 and values["activation"] == "gelu"
        self.assertGreaterEqual(found, 9)

    def test_checkpoints_detect_a_changed_layout(self):
        ga = GeneticAlgorithm(10, representation(), cost, rng_seed=0)
        ga.run(max_generations=2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "mixed.json")
            ga.save_checkpoint(path)
            same = GeneticAlgorithm(10, representation(), cost)
            same.load_checkpoint(path)
            self.assertEqual(same.generation, 2)
            changed = dict(SPECS, activation=CategoricalGene(["relu", "tanh"]))
            other = GeneticAlgorithm(10, MixedRepresentation(changed), cost)
            with self.assertRaises(CheckpointError):
                other.load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
