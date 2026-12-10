import math
import unittest

import numpy as np

from ga_engine import EvaluationError, EvaluationErrorPolicy
from ga_engine.benchmarks import sphere, zdt1
from ga_engine.evaluation import Evaluator

from . import helpers


def batch(n=6, dims=3, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-1, 1, dims) for _ in range(n)]


class SerialEvaluatorTests(unittest.TestCase):
    def test_returns_fitness_and_violation_aligned_with_input(self):
        genes = batch()
        evaluator = Evaluator(sphere, helpers.violation_of_first_gene)
        fitnesses, violations = evaluator.evaluate(genes)
        self.assertEqual(fitnesses, [sphere(g) for g in genes])
        self.assertEqual(violations, [max(0.0, float(g[0])) for g in genes])
        self.assertEqual(evaluator.evaluations, 6)
        self.assertEqual(evaluator.failures, 0)

    def test_empty_batch(self):
        self.assertEqual(Evaluator(sphere).evaluate([]), ([], []))

    def test_failures_are_penalised_logged_and_counted(self):
        genes = [np.array([-1.0, 0.0]), np.array([1.0, 0.0]), np.array([-0.5, 0.5])]
        evaluator = Evaluator(helpers.sometimes_fails)
        with self.assertLogs("ga_engine.evaluation", level="WARNING") as logs:
            fitnesses, violations = evaluator.evaluate(genes)
        self.assertEqual(fitnesses[1], math.inf)
        self.assertEqual(violations[1], math.inf)
        self.assertEqual(evaluator.failures, 1)
        self.assertIn("ValueError: boom", logs.output[0])
        self.assertIn("1 of 3", logs.output[0])

    def test_raise_policy(self):
        evaluator = Evaluator(helpers.always_fails, error_policy=EvaluationErrorPolicy.RAISE)
        with self.assertRaises(EvaluationError) as context:
            evaluator.evaluate(batch(2))
        self.assertIn("RuntimeError: nope", str(context.exception))

    def test_nan_fitness_is_infinite_but_not_a_failure(self):
        evaluator = Evaluator(helpers.returns_nan)
        fitnesses, _ = evaluator.evaluate(batch(2))
        self.assertEqual(fitnesses, [math.inf, math.inf])
        self.assertEqual(evaluator.failures, 0)

    def test_invalid_result_counts_as_failure(self):
        evaluator = Evaluator(lambda g: "not a number")
        with self.assertLogs("ga_engine.evaluation", level="WARNING"):
            fitnesses, _ = evaluator.evaluate(batch(2))
        self.assertEqual(fitnesses, [math.inf, math.inf])
        self.assertEqual(evaluator.failures, 2)

    def test_keyboard_interrupt_is_not_swallowed(self):
        def interrupt(genes):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            Evaluator(interrupt).evaluate(batch(1))


class MultiObjectiveEvaluatorTests(unittest.TestCase):
    def test_infers_objective_count_and_uses_it_for_failures(self):
        calls = {"n": 0}

        def sometimes_bad(genes):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("first fails")
            return float(genes[0]), float(genes[1])

        evaluator = Evaluator(sometimes_bad, multi_objective=True)
        with self.assertLogs("ga_engine.evaluation", level="WARNING"):
            fitnesses, _ = evaluator.evaluate(batch(3, dims=2))
        self.assertEqual(evaluator.objective_count, 2)
        self.assertEqual(fitnesses[0], (math.inf, math.inf))

    def test_inconsistent_objective_counts_raise(self):
        genes = [np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])]
        with self.assertRaises(EvaluationError):
            Evaluator(helpers.inconsistent_objectives, multi_objective=True).evaluate(genes)

    def test_all_failing_first_batch_cannot_infer(self):
        with self.assertRaises(EvaluationError):
            Evaluator(helpers.always_fails, multi_objective=True).evaluate(batch(2))

    def test_scalar_result_in_multi_objective_mode_is_a_failure(self):
        evaluator = Evaluator(sphere, multi_objective=True)
        with self.assertRaises(EvaluationError):
            evaluator.evaluate(batch(2))


class VectorisedEvaluatorTests(unittest.TestCase):
    def test_matches_per_genome_evaluation(self):
        genes = batch(7)
        expected = Evaluator(sphere, helpers.violation_of_first_gene).evaluate(genes)
        evaluator = Evaluator(helpers.rowwise_sphere, helpers.rowwise_first_gene, vectorized=True)
        self.assertEqual(evaluator.evaluate(genes), expected)
        self.assertEqual((evaluator.evaluations, evaluator.failures), (7, 0))

    def test_function_is_called_once_per_batch(self):
        calls = []

        def counting(matrix):
            calls.append(matrix.shape)
            return np.zeros(len(matrix))

        Evaluator(counting, vectorized=True).evaluate(batch(5, dims=4))
        self.assertEqual(calls, [(5, 4)])

    def test_two_column_constraints_are_summed_per_row(self):
        def two_constraints(matrix):
            return np.column_stack((matrix[:, 0], matrix[:, 1]))

        genes = [np.array([1.0, 2.0]), np.array([-1.0, 0.5])]
        _, violations = Evaluator(sphere, two_constraints, vectorized=True).evaluate(genes)
        self.assertEqual(violations, [3.0, 0.5])

    def test_wrong_shapes_fail_the_whole_batch(self):
        cases = {
            "fitness": Evaluator(helpers.one_row_too_many, vectorized=True),
            "constraint": Evaluator(sphere, lambda m: 0.0, vectorized=True),
            "scalar fitness": Evaluator(lambda m: 1.0, vectorized=True),
        }
        for name, evaluator in cases.items():
            with self.subTest(name), self.assertLogs("ga_engine.evaluation", level="WARNING") as logs:
                fitnesses, violations = evaluator.evaluate(batch(3))
            self.assertEqual(fitnesses, [math.inf] * 3)
            self.assertEqual(violations, [math.inf] * 3)
            self.assertEqual(evaluator.failures, 3)
            self.assertIn("3 of 3", logs.output[0])

    def test_exception_fails_every_genome_and_respects_raise_policy(self):
        with self.assertLogs("ga_engine.evaluation", level="WARNING") as logs:
            fitnesses, _ = Evaluator(helpers.vectorised_failure, vectorized=True).evaluate(batch(2))
        self.assertEqual(fitnesses, [math.inf, math.inf])
        self.assertIn("ValueError: batch exploded", logs.output[0])
        strict = Evaluator(
            helpers.vectorised_failure, vectorized=True, error_policy=EvaluationErrorPolicy.RAISE
        )
        with self.assertRaises(EvaluationError):
            strict.evaluate(batch(2))

    def test_multi_objective_rows(self):
        genes = batch(4, dims=5, seed=2)
        genes = [np.abs(g) for g in genes]  # zdt1 lives on [0, 1]
        evaluator = Evaluator(zdt1, multi_objective=True, vectorized=True)
        fitnesses, _ = evaluator.evaluate(genes)
        self.assertEqual(evaluator.objective_count, 2)
        for got, genome in zip(fitnesses, genes):
            np.testing.assert_allclose(got, zdt1(genome))

    def test_non_finite_values_follow_the_usual_rules(self):
        evaluator = Evaluator(lambda m: np.array([np.nan, -np.inf, 1.0]), vectorized=True)
        with self.assertLogs("ga_engine.evaluation", level="WARNING"):
            fitnesses, _ = evaluator.evaluate(batch(3))
        self.assertEqual(fitnesses, [math.inf, math.inf, 1.0])
        self.assertEqual(evaluator.failures, 1)  # only -inf is a failure

    def test_parallel_chunks_match_serial(self):
        genes = batch(11)
        serial = Evaluator(helpers.rowwise_sphere, helpers.rowwise_first_gene, vectorized=True).evaluate(genes)
        parallel = Evaluator(helpers.rowwise_sphere, helpers.rowwise_first_gene, vectorized=True, n_workers=3)
        try:
            self.assertEqual(parallel.evaluate(genes), serial)
            self.assertEqual(parallel.evaluate(genes[:2]), (serial[0][:2], serial[1][:2]))  # fewer rows than workers
        finally:
            parallel.close()


class ParallelEvaluatorTests(unittest.TestCase):
    def test_parallel_results_match_serial_results(self):
        genes = batch(10)
        serial = Evaluator(sphere, helpers.violation_of_first_gene).evaluate(genes)
        parallel = Evaluator(sphere, helpers.violation_of_first_gene, n_workers=2)
        try:
            self.assertTrue(parallel.start())
            self.assertFalse(parallel.start())  # already running
            self.assertTrue(parallel.pool_active)
            self.assertEqual(parallel.evaluate(genes), serial)
        finally:
            parallel.close()
        self.assertFalse(parallel.pool_active)

    def test_failures_cross_process_boundary_with_their_message(self):
        evaluator = Evaluator(helpers.always_fails, n_workers=2, error_policy=EvaluationErrorPolicy.RAISE)
        try:
            with self.assertRaises(EvaluationError) as context:
                evaluator.evaluate(batch(4))
        finally:
            evaluator.terminate()
        self.assertIn("RuntimeError: nope", str(context.exception))

    def test_unpicklable_function_is_rejected_up_front(self):
        evaluator = Evaluator(lambda g: 0.0, n_workers=2)
        with self.assertRaises(TypeError):
            evaluator.start()

    def test_serial_mode_never_creates_a_pool(self):
        evaluator = Evaluator(sphere, n_workers=1)
        self.assertFalse(evaluator.start())
        self.assertFalse(evaluator.pool_active)


if __name__ == "__main__":
    unittest.main()
