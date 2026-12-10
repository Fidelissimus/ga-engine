"""Module-level objective functions shared by tests (picklable for worker pools)."""

from __future__ import annotations

import numpy as np


def sometimes_fails(x: np.ndarray) -> float:
    """Raise for genomes whose first gene is positive, else return the sphere value."""
    if x[0] > 0.0:
        raise ValueError("boom")
    return float(np.sum(x**2))


def always_fails(x: np.ndarray) -> float:
    """Always raise."""
    raise RuntimeError("nope")


def returns_nan(x: np.ndarray) -> float:
    """Return NaN."""
    return float("nan")


def inconsistent_objectives(x: np.ndarray):
    """Return two objectives for some genomes and three for others."""
    if x[0] < 0.0:
        return float(x[0]), float(x[1])
    return float(x[0]), float(x[1]), float(x[2])


def violation_of_first_gene(x: np.ndarray) -> float:
    """Constraint ``x[0] <= 0``."""
    return float(x[0])


def flat(x: np.ndarray) -> float:
    """A fitness landscape with no gradient at all."""
    return 1.0


def rowwise_sphere(matrix: np.ndarray) -> np.ndarray:
    """Vectorised sphere computed row by row, so values equal the per-genome ones bit for bit."""
    return np.array([float(np.sum(np.square(row))) for row in matrix])


def rowwise_first_gene(matrix: np.ndarray) -> np.ndarray:
    """Vectorised constraint ``x[0] <= 0``."""
    return np.asarray(matrix[:, 0], dtype=float)


def one_row_too_many(matrix: np.ndarray) -> np.ndarray:
    """A broken vectorised objective that returns the wrong number of values."""
    return np.zeros(len(matrix) + 1)


def vectorised_failure(matrix: np.ndarray) -> np.ndarray:
    """A vectorised objective that always raises."""
    raise ValueError("batch exploded")
