"""Regenerate the figures shown in the README (needs matplotlib).

Every figure is drawn from a real, seeded run of the library, so the images
are reproducible::

    python tools/make_readme_figures.py            # writes docs/images/*.png

The runs are the ones the README describes: the 10-variable Rastrigin snippet
at the top of the README, NSGA-II on ZDT1, and a 30-city tour.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ga_engine import (  # noqa: E402
    GeneticAlgorithm,
    MutationMethod,
    PermutationRepresentation,
    RealRepresentation,
)
from ga_engine.benchmarks import TspProblem, rastrigin, zdt1, zdt1_pareto_front  # noqa: E402
from ga_engine.plotting import (  # noqa: E402
    GRID_COLOR,
    REFERENCE_COLOR,
    SERIES_COLORS,
    TEXT_COLOR,
    plot_convergence,
    plot_pareto_front,
)

OUTPUT = ROOT / "docs" / "images"
DPI = 150


def save(figure: Figure, name: str) -> None:
    """Write one figure with a white surface and tight margins."""
    figure.savefig(OUTPUT / name, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"wrote docs/images/{name}")


def convergence() -> None:
    """The README's opening snippet: Rastrigin in 10 variables."""
    ga = GeneticAlgorithm(
        population_size=80,
        representation=RealRepresentation(dimensions=10, bounds=(-5.12, 5.12)),
        fitness_function=rastrigin,
        rng_seed=1,
    )
    result = ga.run(max_generations=300)
    figure, ax = plt.subplots(figsize=(6.4, 3.6))
    plot_convergence(result, ax, title="Rastrigin, 10 variables (global minimum 0)")
    save(figure, "convergence.png")


def pareto() -> None:
    """NSGA-II on ZDT1 against the true front."""
    ga = GeneticAlgorithm(60, RealRepresentation(10, (0.0, 1.0)), zdt1, multi_objective=True, rng_seed=1)
    result = ga.run(max_generations=100)
    figure, ax = plt.subplots(figsize=(6.4, 3.6))
    plot_pareto_front(result, ax, reference_front=zdt1_pareto_front(200),
                      title="ZDT1: two objectives, NSGA-II, 100 generations")
    save(figure, "pareto-front.png")


def tour() -> None:
    """A random tour next to the evolved one, on the same 30 cities."""
    problem = TspProblem.random(30, seed=4)
    ga = GeneticAlgorithm(
        100, PermutationRepresentation(30), problem,
        mutation_method=MutationMethod.INVERSION, rng_seed=1,
    )
    start = np.random.default_rng(1).permutation(30)
    result = ga.run(max_generations=400)
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, genes, label in (
        (axes[0], start, "random tour"),
        (axes[1], result.best_individual.genes, "after 400 generations"),
    ):
        closed = np.append(genes, genes[0])
        points = problem.coordinates[closed]
        ax.plot(points[:, 0], points[:, 1], color=SERIES_COLORS[0], linewidth=1.5, zorder=2)
        ax.scatter(problem.coordinates[:, 0], problem.coordinates[:, 1], s=36, color=TEXT_COLOR,
                   edgecolors="white", linewidths=1.0, zorder=3)
        ax.set_title(f"{label}: length {problem(genes):.2f}", color=TEXT_COLOR, loc="left", fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
    figure.text(0.01, 0.03,"30 cities, permutation genome, inversion mutation", color=REFERENCE_COLOR,
                fontsize=9)
    save(figure, "tour.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    convergence()
    pareto()
    tour()


if __name__ == "__main__":
    main()
