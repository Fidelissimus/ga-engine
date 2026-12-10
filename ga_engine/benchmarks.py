"""Ready-made test problems for examples, tests and quick experiments.

Everything here is defined at module level, so the callables are picklable and
work with ``n_workers > 1`` on every platform (including Windows ``spawn``).
All problems are posed as *minimisation*.

The continuous functions, ``onemax`` and ``KnapsackProblem`` also accept a
``(count, dimensions)`` matrix and then return one value (or row of objectives)
per genome, so they can be used with ``GeneticAlgorithm(..., vectorized=True)``.
``TspProblem`` takes one tour at a time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

from .simplex import reference_directions


def _is_batch(x: np.ndarray) -> bool:
    """Whether ``x`` is a ``(count, dimensions)`` matrix rather than one genome."""
    return np.ndim(x) == 2


def sphere(x: np.ndarray) -> Any:
    """Sphere function; minimum 0 at the origin.

    Returns a float for one genome, an array of ``count`` values for a matrix.
    """
    if _is_batch(x):
        return np.sum(np.square(x), axis=1)
    return float(np.sum(np.square(x)))


def rastrigin(x: np.ndarray) -> Any:
    """Rastrigin function (highly multimodal); minimum 0 at the origin, usually in [-5.12, 5.12].

    Returns a float for one genome, an array of ``count`` values for a matrix.
    """
    if _is_batch(x):
        return 10.0 * x.shape[1] + np.sum(np.square(x) - 10.0 * np.cos(2.0 * math.pi * x), axis=1)
    return float(10.0 * len(x) + np.sum(np.square(x) - 10.0 * np.cos(2.0 * math.pi * x)))


def rosenbrock(x: np.ndarray) -> Any:
    """Rosenbrock valley; minimum 0 at (1, ..., 1). Needs at least two dimensions.

    Returns a float for one genome, an array of ``count`` values for a matrix.
    """
    if _is_batch(x):
        head, tail = x[:, :-1], x[:, 1:]
        return np.sum(100.0 * np.square(tail - np.square(head)) + np.square(1.0 - head), axis=1)
    return float(np.sum(100.0 * np.square(x[1:] - np.square(x[:-1])) + np.square(1.0 - x[:-1])))


def ackley(x: np.ndarray) -> Any:
    """Ackley function; minimum 0 at the origin.

    Returns a float for one genome, an array of ``count`` values for a matrix.
    """
    if _is_batch(x):
        n = x.shape[1]
        return (
            -20.0 * np.exp(-0.2 * np.sqrt(np.sum(np.square(x), axis=1) / n))
            - np.exp(np.sum(np.cos(2.0 * math.pi * x), axis=1) / n)
            + 20.0
            + math.e
        )
    n = len(x)
    return float(
        -20.0 * math.exp(-0.2 * math.sqrt(np.sum(np.square(x)) / n))
        - math.exp(np.sum(np.cos(2.0 * math.pi * x)) / n)
        + 20.0
        + math.e
    )


def zdt1(x: np.ndarray) -> Any:
    """ZDT1 two-objective problem on ``[0, 1]^n`` (n >= 2).

    The true Pareto front is ``f2 = 1 - sqrt(f1)`` for ``f1`` in ``[0, 1]``.

    Returns a ``(f1, f2)`` tuple for one genome, a ``(count, 2)`` array for a matrix.
    """
    if _is_batch(x):
        first = x[:, 0]
        g_rows = 1.0 + 9.0 * np.mean(x[:, 1:], axis=1)
        return np.column_stack((first, g_rows * (1.0 - np.sqrt(first / g_rows))))
    f1 = float(x[0])
    g = 1.0 + 9.0 * float(np.mean(x[1:]))
    result: Tuple[float, float] = (f1, g * (1.0 - math.sqrt(f1 / g)))
    return result


def zdt1_pareto_front(points: int = 100) -> np.ndarray:
    """Sample the true ZDT1 Pareto front at ``points`` evenly spaced ``f1`` values.

    Returns:
        A ``(points, 2)`` array, usable as the reference front of
        :func:`ga_engine.metrics.igd`.
    """
    f1 = np.linspace(0.0, 1.0, points)
    return np.column_stack((f1, 1.0 - np.sqrt(f1)))


def dtlz2(x: np.ndarray, objectives: int = 3) -> Any:
    """DTLZ2 scalable many-objective problem on ``[0, 1]^n`` (n >= objectives).

    The first ``objectives - 1`` genes place a solution on the front; the rest
    (ideally all 0.5) measure its distance from it. The true Pareto front is
    the part of the unit sphere ``sum(f_i^2) = 1`` with all ``f_i >= 0``. Use
    ``functools.partial(dtlz2, objectives=5)`` for another objective count
    (``partial`` objects of module-level functions stay picklable).

    Returns a tuple of ``objectives`` values for one genome, a
    ``(count, objectives)`` array for a matrix.
    """
    batch = np.atleast_2d(np.asarray(x, dtype=float))
    angles = batch[:, : objectives - 1] * (math.pi / 2.0)
    g = np.sum(np.square(batch[:, objectives - 1 :] - 0.5), axis=1)
    cosines = np.cos(angles)
    values = np.empty((len(batch), objectives))
    for i in range(objectives):
        # f_i = (1 + g) * cos(a_0) ... cos(a_{m-2-i}) * sin(a_{m-1-i})
        term = np.prod(cosines[:, : objectives - 1 - i], axis=1)
        if i > 0:
            term = term * np.sin(angles[:, objectives - 1 - i])
        values[:, i] = (1.0 + g) * term
    if _is_batch(x):
        return values
    return tuple(float(v) for v in values[0])


def dtlz2_pareto_front(objectives: int = 3, partitions: int = 12) -> np.ndarray:
    """Evenly spread points of the true DTLZ2 front (the positive unit-sphere orthant).

    Das-Dennis directions with ``partitions`` divisions, scaled to unit length:
    91 points for 3 objectives and 12 partitions.

    Returns:
        A ``(points, objectives)`` array, usable as the reference front of
        :func:`ga_engine.metrics.igd`.
    """
    directions = reference_directions(objectives, partitions)
    front: np.ndarray = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    return front


def onemax(bits: np.ndarray) -> Any:
    """Number of zero bits; minimum 0 for the all-ones string.

    Returns a float for one genome, an array of ``count`` values for a matrix.
    """
    if _is_batch(bits):
        return (bits.shape[1] - np.sum(bits, axis=1)).astype(float)
    return float(len(bits) - int(np.sum(bits)))


@dataclass(eq=False)
class KnapsackProblem:
    """0/1 knapsack posed as constrained minimisation.

    ``objective`` is the negated total value; ``constraint`` is the amount by
    which the total weight exceeds the capacity (0 when feasible).
    """

    values: np.ndarray
    weights: np.ndarray
    capacity: float

    @classmethod
    def random(cls, n_items: int, seed: int = 0, capacity_ratio: float = 0.4) -> "KnapsackProblem":
        """Create a random instance whose capacity is a fraction of the total weight."""
        rng = np.random.default_rng(seed)
        weights = rng.integers(5, 50, n_items).astype(float)
        values = rng.integers(10, 100, n_items).astype(float)
        return cls(values, weights, float(capacity_ratio * weights.sum()))

    def objective(self, bits: np.ndarray) -> Any:
        """Negative total value of the selected items (one value per row for a matrix)."""
        if _is_batch(bits):
            return -(bits @ self.values)
        return -float(np.dot(self.values, bits))

    def constraint(self, bits: np.ndarray) -> Any:
        """Overweight of the selection, 0 if it fits (one value per row for a matrix)."""
        if _is_batch(bits):
            return np.maximum(0.0, bits @ self.weights - self.capacity)
        return max(0.0, float(np.dot(self.weights, bits)) - self.capacity)


@dataclass(eq=False)
class TspProblem:
    """Euclidean travelling-salesman problem; a genome is a tour (permutation)."""

    coordinates: np.ndarray

    @classmethod
    def random(cls, n_cities: int, seed: int = 0) -> "TspProblem":
        """Create ``n_cities`` uniformly random points in the unit square."""
        return cls(np.random.default_rng(seed).random((n_cities, 2)))

    def __call__(self, tour: np.ndarray) -> float:
        """Length of the closed tour."""
        points = self.coordinates[tour]
        legs = points - np.roll(points, -1, axis=0)
        return float(np.sum(np.sqrt(np.sum(np.square(legs), axis=1))))
