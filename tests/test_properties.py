"""Randomised property tests for every representation and operator.

No extra dependency: each property is checked over many random cases drawn from
a seeded generator, so a failure is reproducible from the printed case.
Properties:

* every operator returns valid genomes, whatever the (valid) inputs and
  parameters;
* operators never modify their inputs;
* the same seed gives the same result;
* exchange crossovers only redistribute the parents' genes;
* repair always yields a valid genome and leaves valid genomes unchanged;
* random genomes are valid and ``genome_key`` identifies equal genomes.
"""

import unittest

import numpy as np

from ga_engine import (
    BinaryRepresentation,
    CategoricalGene,
    CrossoverMethod,
    IntegerGene,
    IntegerRepresentation,
    MixedRepresentation,
    MutationMethod,
    PermutationRepresentation,
    RealGene,
    RealRepresentation,
)

CASES = 300
EXCHANGE = (CrossoverMethod.SINGLE_POINT, CrossoverMethod.TWO_POINT, CrossoverMethod.UNIFORM)


def random_representation(rng):
    """One representation with random size and bounds."""
    kind = int(rng.integers(5))
    dimensions = int(rng.integers(1, 12))
    if kind == 0:
        low = float(rng.uniform(-100, 100))
        bounds = [(low, low + float(rng.uniform(1e-3, 50)))]
        if rng.random() < 0.5:
            bounds = [(lo, lo + float(rng.uniform(1e-3, 50))) for lo in rng.uniform(-100, 100, dimensions)]
        return RealRepresentation(dimensions, bounds[0] if len(bounds) == 1 else bounds)
    if kind == 1:
        low = int(rng.integers(-20, 20))
        return IntegerRepresentation(dimensions, (low, low + int(rng.integers(1, 15))))
    if kind == 2:
        return BinaryRepresentation(dimensions)
    if kind == 3:
        return PermutationRepresentation(max(2, dimensions))
    specs = []
    for _ in range(dimensions):
        choice = int(rng.integers(3))
        if choice == 0:
            low = float(rng.uniform(-10, 10))
            specs.append(RealGene(low, low + float(rng.uniform(0.01, 10))))
        elif choice == 1:
            low = int(rng.integers(-5, 5))
            specs.append(IntegerGene(low, low + int(rng.integers(0, 6))))
        else:
            specs.append(CategoricalGene(list(range(int(rng.integers(1, 5))))))
    return MixedRepresentation(specs)


def random_crossover_params(method, rng):
    if method == CrossoverMethod.SBX:
        return {"eta": float(rng.uniform(0.1, 50)), "probability": float(rng.random())}
    if method == CrossoverMethod.BLX_ALPHA:
        return {"alpha": float(rng.uniform(0, 2))}
    if method == CrossoverMethod.UNIFORM:
        return {"probability": float(rng.random())}
    return {}


def random_mutation_params(rep, method, rng):
    params = {"mutation_prob": float(rng.random())}
    if method == MutationMethod.POLYNOMIAL:
        params["eta_m"] = float(rng.uniform(0.1, 50))
    if method == MutationMethod.CREEP:
        params["max_step"] = int(rng.integers(1, 6))
    if method == MutationMethod.GAUSSIAN:
        params["sigma"] = rep.absolute_sigma(float(rng.uniform(0, 1)))
    return params


class OperatorProperties(unittest.TestCase):
    def check_case(self, seed):
        rng = np.random.default_rng(seed)
        rep = random_representation(rng)
        a, b = rep.random_individual(rng), rep.random_individual(rng)
        self.assertTrue(rep.validate(a) and rep.validate(b))
        before_a, before_b = a.copy(), b.copy()

        for method in sorted(rep.SUPPORTED_CROSSOVERS, key=lambda m: m.value):
            params = random_crossover_params(method, rng)
            draw = int(rng.integers(2**32))
            children = rep.crossover(a, b, method, np.random.default_rng(draw), **params)
            again = rep.crossover(a, b, method, np.random.default_rng(draw), **params)
            for child, repeat in zip(children, again):
                self.assertTrue(rep.validate(child), (method, params))
                np.testing.assert_array_equal(child, repeat)
            if method in EXCHANGE:
                # Exchange: each position holds one parent's gene, and the two
                # children together hold exactly both parents' genes there.
                c1, c2 = children
                self.assertTrue(np.all((c1 == a) | (c1 == b)), method)
                np.testing.assert_array_equal(np.sort(np.stack([c1, c2]), axis=0),
                                              np.sort(np.stack([a, b]), axis=0))
            if isinstance(rep, PermutationRepresentation):
                for child in children:
                    np.testing.assert_array_equal(np.sort(child), np.arange(rep.dimensions))

        for method in sorted(rep.SUPPORTED_MUTATIONS, key=lambda m: m.value):
            params = random_mutation_params(rep, method, rng)
            draw = int(rng.integers(2**32))
            mutated = rep.mutate(a, method, np.random.default_rng(draw), **params)
            self.assertTrue(rep.validate(mutated), (method, params))
            np.testing.assert_array_equal(mutated, rep.mutate(a, method, np.random.default_rng(draw), **params))
            if params["mutation_prob"] == 0.0 and method not in (
                MutationMethod.SWAP, MutationMethod.SCRAMBLE, MutationMethod.INVERSION
            ):
                np.testing.assert_array_equal(mutated, a)

        np.testing.assert_array_equal(a, before_a)  # inputs untouched
        np.testing.assert_array_equal(b, before_b)

    def test_operator_properties(self):
        for seed in range(CASES):
            with self.subTest(seed=seed):
                self.check_case(seed)


class RepairProperties(unittest.TestCase):
    def test_repair_is_valid_and_idempotent(self):
        for seed in range(CASES):
            rng = np.random.default_rng(1000 + seed)
            rep = random_representation(rng)
            if isinstance(rep, PermutationRepresentation):
                noise = rng.integers(-3, rep.dimensions + 3, rep.dimensions)
            else:
                noise = rng.normal(0, 100, rep.dimensions)
                noise[rng.random(rep.dimensions) < 0.1] = np.nan
            with self.subTest(seed=seed, representation=type(rep).__name__):
                repaired = rep.repair(noise)
                self.assertTrue(rep.validate(repaired), noise)
                np.testing.assert_array_equal(rep.repair(repaired), repaired)
                valid = rep.random_individual(rng)
                np.testing.assert_array_equal(rep.make_valid(valid), valid)

    def test_genome_keys_identify_equal_genomes(self):
        for seed in range(CASES):
            rng = np.random.default_rng(2000 + seed)
            rep = random_representation(rng)
            genes = rep.random_individual(rng)
            with self.subTest(seed=seed):
                self.assertEqual(rep.genome_key(genes), rep.genome_key(genes.copy()))
                other = rep.random_individual(rng)
                if not np.array_equal(genes, other):
                    self.assertNotEqual(rep.genome_key(genes), rep.genome_key(other))


if __name__ == "__main__":
    unittest.main()
