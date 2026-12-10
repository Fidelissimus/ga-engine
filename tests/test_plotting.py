"""Optional matplotlib plots (skipped when matplotlib is not installed)."""

import functools
import importlib.util
import unittest

import numpy as np

from ga_engine import GeneticAlgorithm, MultiObjectiveAlgorithm, RealRepresentation
from ga_engine.benchmarks import dtlz2, dtlz2_pareto_front, sphere, zdt1, zdt1_pareto_front

HAVE_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib is not installed")
class PlottingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cls.plt = plt

    def tearDown(self):
        self.plt.close("all")

    def test_convergence_plot(self):
        from ga_engine.plotting import plot_convergence

        result = GeneticAlgorithm(20, RealRepresentation(5), sphere, rng_seed=1).run(max_generations=30)
        ax = plot_convergence(result, title="sphere")
        self.assertEqual(len(ax.get_lines()), 2)
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), result.stats["best_fitness"])
        self.assertEqual(ax.get_title(loc="left"), "sphere")
        _, given = self.plt.subplots()
        self.assertIs(plot_convergence(result.stats, given, log_scale=False), given)
        self.assertEqual(given.get_yscale(), "linear")

    def test_convergence_rejects_multi_objective_stats(self):
        from ga_engine.plotting import plot_convergence

        ga = GeneticAlgorithm(10, RealRepresentation(3, (0, 1)), zdt1, multi_objective=True, rng_seed=1)
        with self.assertRaises(ValueError):
            plot_convergence(ga.run(max_generations=2))

    def test_two_and_three_objective_fronts(self):
        from ga_engine.plotting import plot_pareto_front

        result = GeneticAlgorithm(
            20, RealRepresentation(4, (0, 1)), zdt1, multi_objective=True, rng_seed=1
        ).run(max_generations=5)
        ax = plot_pareto_front(result, reference_front=zdt1_pareto_front())
        self.assertEqual(len(ax.collections), 1)  # the found points
        self.assertEqual(len(ax.get_lines()), 1)  # the true front
        points = ax.collections[0].get_offsets()
        self.assertEqual(len(points), len(result.pareto_front))

        three = np.random.default_rng(0).random((15, 3))
        ax3 = plot_pareto_front(three, reference_front=dtlz2_pareto_front(3, 4))
        self.assertEqual(ax3.name, "3d")

    def test_many_objectives_use_parallel_coordinates(self):
        from ga_engine.plotting import plot_pareto_front

        ga = GeneticAlgorithm(
            30, RealRepresentation(8, (0, 1)), functools.partial(dtlz2, objectives=5),
            multi_objective=True, multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3, rng_seed=2,
        )
        result = ga.run(max_generations=3)
        ax = plot_pareto_front(result, objective_names=list("abcde"))
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], list("abcde"))
        self.assertGreaterEqual(len(ax.get_lines()), len(result.pareto_front))

    def test_invalid_fronts(self):
        from ga_engine.plotting import plot_pareto_front

        with self.assertRaises(ValueError):
            plot_pareto_front(np.zeros((4, 1)))
        with self.assertRaises(ValueError):
            plot_pareto_front(np.zeros((4, 2)), reference_front=np.zeros((3, 3)))


class ImportTests(unittest.TestCase):
    def test_module_imports_without_touching_matplotlib(self):
        import sys

        import ga_engine.plotting  # noqa: F401

        if not HAVE_MATPLOTLIB:
            self.assertNotIn("matplotlib", sys.modules)


if __name__ == "__main__":
    unittest.main()
