"""Quality indicators for multi-objective results.

All indicators assume minimisation and accept a *front* in any of these forms:

* an array-like of shape ``(n, m)`` with one objective vector per row;
* a sequence of :class:`~ga_engine.models.Individual` (their ``fitness`` tuples);
* a :class:`~ga_engine.models.RunResult` from a multi-objective run (its
  ``pareto_front``).

Indicators:

* :func:`hypervolume` - volume dominated by the front and bounded by a
  reference point. Larger is better; it rewards both convergence and spread and
  needs no knowledge of the true front.
* :func:`igd` - inverted generational distance: mean distance from each point
  of a *reference* (true) front to the nearest found point. Smaller is better;
  it penalises gaps in coverage.
* :func:`gd` - generational distance: mean distance from each found point to
  the reference front. Smaller is better; it measures convergence only.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .errors import ConfigurationError
from .models import Individual, RunResult


def objective_matrix(front: Any) -> np.ndarray:
    """Convert a front (array, individuals or a ``RunResult``) to an ``(n, m)`` float array.

    Raises:
        ConfigurationError: If the result has no Pareto front, or the values do
            not form a two-dimensional numeric array.
    """
    if isinstance(front, RunResult):
        if front.pareto_front is None:
            raise ConfigurationError("the RunResult has no pareto_front (single-objective run?)")
        front = front.pareto_front
    if isinstance(front, (list, tuple)) and front and isinstance(front[0], Individual):
        front = [individual.fitness for individual in front]
    try:
        matrix = np.asarray(front, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"front must be numeric with one row per solution: {exc}") from exc
    if matrix.size == 0:
        return matrix.reshape(0, matrix.shape[-1] if matrix.ndim == 2 else 0)
    if matrix.ndim != 2:
        raise ConfigurationError(f"front must be two-dimensional (n, m), got shape {matrix.shape}")
    return matrix


def hypervolume(front: Any, reference_point: Sequence[float]) -> float:
    """Exact hypervolume dominated by ``front`` and bounded by ``reference_point``.

    Points that do not strictly dominate the reference point contribute
    nothing; dominated and duplicate points are harmless. The computation is
    exact (sweep in two dimensions, recursive slicing above), which is fast for
    the front sizes a genetic algorithm produces with two to four objectives.

    Args:
        front: The solutions (see the module docstring for accepted forms).
        reference_point: One upper bound per objective, usually slightly worse
            than the worst value of interest (e.g. ``(1.1, 1.1)`` for ZDT1).

    Returns:
        The hypervolume (``0.0`` for an empty front).

    Raises:
        ConfigurationError: If the reference point does not have one finite
            value per objective.
    """
    points = objective_matrix(front)
    reference = np.asarray(reference_point, dtype=float)
    if reference.ndim != 1 or not np.all(np.isfinite(reference)):
        raise ConfigurationError("reference_point must be a finite 1-D sequence")
    if len(points) == 0:
        return 0.0
    if points.shape[1] != len(reference):
        raise ConfigurationError(
            f"reference_point has {len(reference)} values but the front has "
            f"{points.shape[1]} objectives"
        )
    inside = np.all(points < reference, axis=1)
    return float(_hypervolume(points[inside], reference))


def _hypervolume(points: np.ndarray, reference: np.ndarray) -> float:
    """Union volume of the boxes ``[p, reference]`` for points that all lie below the reference."""
    if len(points) == 0:
        return 0.0
    dimensions = points.shape[1]
    if dimensions == 1:
        return float(reference[0] - np.min(points[:, 0]))
    if dimensions == 2:
        order = np.lexsort((points[:, 1], points[:, 0]))
        area = 0.0
        ceiling = reference[1]
        for x, y in points[order]:
            if y < ceiling:
                area += (reference[0] - x) * (ceiling - y)
                ceiling = y
        return area
    # Slice along the last objective: between consecutive levels the dominated
    # region is the (m-1)-dimensional union of every point at or below the level.
    order = np.argsort(points[:, -1], kind="stable")
    ordered = points[order]
    levels = np.append(ordered[:, -1], reference[-1])
    volume = 0.0
    for index in range(len(ordered)):
        depth = levels[index + 1] - levels[index]
        if depth > 0.0:
            volume += depth * _hypervolume(ordered[: index + 1, :-1], reference[:-1])
    return volume


def _distances(origin: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For each row of ``origin`` the Euclidean distance to the nearest row of ``targets``."""
    difference = origin[:, None, :] - targets[None, :, :]
    return np.asarray(np.sqrt(np.min(np.sum(difference * difference, axis=2), axis=1)))


def _pair(front: Any, reference_front: Any) -> "tuple[np.ndarray, np.ndarray]":
    """Validate a found front and a reference front of the same objective count."""
    found = objective_matrix(front)
    reference = objective_matrix(reference_front)
    if len(found) == 0 or len(reference) == 0:
        raise ConfigurationError("both fronts must contain at least one point")
    if found.shape[1] != reference.shape[1]:
        raise ConfigurationError(
            f"fronts have different objective counts ({found.shape[1]} and {reference.shape[1]})"
        )
    return found, reference


def igd(front: Any, reference_front: Any) -> float:
    """Inverted generational distance of ``front`` to a known ``reference_front``.

    Returns:
        Mean distance from each reference point to its nearest found point
        (smaller is better; 0 means the reference front is fully covered).

    Raises:
        ConfigurationError: If a front is empty or the objective counts differ.
    """
    found, reference = _pair(front, reference_front)
    return float(np.mean(_distances(reference, found)))


def gd(front: Any, reference_front: Any) -> float:
    """Generational distance of ``front`` to a known ``reference_front``.

    Returns:
        Mean distance from each found point to its nearest reference point
        (smaller is better; 0 means every found point lies on the reference front).

    Raises:
        ConfigurationError: If a front is empty or the objective counts differ.
    """
    found, reference = _pair(front, reference_front)
    return float(np.mean(_distances(found, reference)))


__all__ = ["objective_matrix", "hypervolume", "igd", "gd"]
