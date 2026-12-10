"""NSGA-II machinery: constrained dominance, fronts and crowding distance.

Two interchangeable algorithms partition a population into fronts:

* up to :data:`MATRIX_SORT_LIMIT` individuals, the dominance relation is one
  vectorised ``(n, n)`` boolean matrix: ``O(n^2 * m)`` NumPy work and memory,
  fastest for the population sizes genetic algorithms usually use;
* above it, an efficient non-dominated sort with binary search (ENS-BS, Zhang
  et al. 2015) needs only ``O(n * m)`` memory, so populations of tens of
  thousands of individuals can be sorted.

Both produce identical fronts (each front's indices in ascending order).
"""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .models import Individual


def dominance_matrix(fitness: np.ndarray, violation: np.ndarray) -> np.ndarray:
    """Compute constrained Pareto dominance between every pair of solutions.

    Args:
        fitness: Array of shape ``(n, m)`` with the objective values.
        violation: Array of shape ``(n,)`` with constraint violations.

    Returns:
        Boolean ``(n, n)`` matrix ``D`` where ``D[i, j]`` means "``i`` dominates ``j``":
        a feasible solution dominates any infeasible one; between two infeasible
        solutions the smaller violation dominates; between two feasible ones
        the usual Pareto rule applies.
    """
    feasible = violation <= 0.0
    less_equal = np.all(fitness[:, None, :] <= fitness[None, :, :], axis=2)
    strictly_less = np.any(fitness[:, None, :] < fitness[None, :, :], axis=2)
    both_feasible = feasible[:, None] & feasible[None, :]
    both_infeasible = ~feasible[:, None] & ~feasible[None, :]
    return (
        (both_feasible & less_equal & strictly_less)
        | (feasible[:, None] & ~feasible[None, :])
        | (both_infeasible & (violation[:, None] < violation[None, :]))
    )


def _arrays(population: Sequence[Individual]) -> "tuple[np.ndarray, np.ndarray]":
    """Stack fitness and violation values of a population into arrays."""
    fitness = np.asarray([ind.fitness for ind in population], dtype=float)
    violation = np.asarray([ind.constraint_violation for ind in population], dtype=float)
    return fitness, violation


#: Largest population sorted with the ``(n, n)`` dominance matrix; larger ones
#: use the memory-light sequential algorithm. Measured on random 2- and
#: 3-objective data, the two take about as long at 1000-2000 individuals; at
#: 4000 the sequential sort is ~2.3x faster and needs no quadratic memory.
MATRIX_SORT_LIMIT = 1500


def non_dominated_fronts(population: Sequence[Individual]) -> List[List[int]]:
    """Partition a population into successive non-dominated fronts.

    Args:
        population: Evaluated individuals with equally sized fitness tuples.

    Returns:
        Fronts as lists of indices into ``population`` (ascending within each
        front); front 0 is the Pareto set.

    Raises:
        RuntimeError: If the dominance relation contains a cycle (impossible for
            valid inputs; guards against corrupted data).
    """
    if len(population) == 0:
        return []
    fitness, violation = _arrays(population)
    return fronts_from_arrays(fitness, violation)


def fronts_from_arrays(fitness: np.ndarray, violation: np.ndarray) -> List[List[int]]:
    """Non-dominated fronts of ``(n, m)`` objectives and ``(n,)`` violations.

    Chooses the matrix algorithm up to :data:`MATRIX_SORT_LIMIT` rows and the
    sequential one above; see the module docstring.
    """
    if len(fitness) == 0:
        return []
    if len(fitness) <= MATRIX_SORT_LIMIT:
        return matrix_fronts(fitness, violation)
    return sequential_fronts(fitness, violation)


def sequential_fronts(fitness: np.ndarray, violation: np.ndarray) -> List[List[int]]:
    """Constrained non-dominated sorting in ``O(n * m)`` memory.

    Feasible solutions are sorted lexicographically by their objectives, so no
    solution can dominate one that precedes it; each is then placed in the
    first front none of whose members dominates it, found by binary search
    (a solution dominated by a member of front ``k`` is dominated by a member
    of every earlier front). Infeasible solutions follow, one front per
    distinct violation value in increasing order, as constrained dominance
    compares them by violation only.
    """
    feasible = np.flatnonzero(violation <= 0.0)
    fronts: List[List[int]] = []
    if feasible.size:
        values = fitness[feasible]
        keys = tuple(values[:, column] for column in reversed(range(values.shape[1])))
        members: List[List[int]] = []  # positions into ``values`` per front
        for position in np.lexsort(keys).tolist():
            point = values[position]
            low, high = 0, len(members)
            while low < high:
                middle = (low + high) // 2
                front_values = values[members[middle]]
                dominated = np.any(
                    np.all(front_values <= point, axis=1) & np.any(front_values < point, axis=1)
                )
                if dominated:
                    low = middle + 1
                else:
                    high = middle
            if low == len(members):
                members.append([position])
            else:
                members[low].append(position)
        fronts.extend(sorted(feasible[front].tolist()) for front in members)
    infeasible = np.flatnonzero(violation > 0.0)
    if infeasible.size:
        levels, groups = np.unique(violation[infeasible], return_inverse=True)
        groups = groups.reshape(-1)
        for level in range(len(levels)):
            fronts.append(sorted(infeasible[groups == level].tolist()))
    return fronts


def matrix_fronts(fitness: np.ndarray, violation: np.ndarray) -> List[List[int]]:
    """Constrained non-dominated sorting with the vectorised ``(n, n)`` dominance matrix.

    Raises:
        RuntimeError: If the dominance relation contains a cycle.
    """
    count = len(fitness)
    dominates = dominance_matrix(fitness, violation)
    dominated_by = dominates.sum(axis=0)
    remaining = np.ones(count, dtype=bool)
    fronts: List[List[int]] = []
    while remaining.any():
        current = np.flatnonzero(remaining & (dominated_by == 0))
        if current.size == 0:
            raise RuntimeError("Dominance relation contains a cycle")
        fronts.append(current.tolist())
        remaining[current] = False
        dominated_by = dominated_by - dominates[current].sum(axis=0)
    return fronts


def assign_crowding_distance(front: Sequence[Individual]) -> None:
    """Set ``crowding_distance`` on every member of one front (in place).

    Boundary solutions of each objective receive an infinite distance. Fronts of
    one or two solutions are entirely boundary solutions.
    """
    size = len(front)
    if size == 0:
        return
    if size <= 2:
        for individual in front:
            individual.crowding_distance = math.inf
        return
    values = np.asarray([ind.fitness for ind in front], dtype=float)
    distance = np.zeros(size)
    for objective in range(values.shape[1]):
        column = values[:, objective]
        order = np.argsort(column, kind="stable")
        distance[order[0]] = distance[order[-1]] = math.inf
        span = column[order[-1]] - column[order[0]]
        if span == 0.0 or not np.isfinite(span):
            continue
        distance[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / span
    for individual, value in zip(front, distance):
        individual.crowding_distance = float(value)


def assign_rank_and_crowding(population: Sequence[Individual]) -> List[List[int]]:
    """Compute fronts, then set ``rank`` and ``crowding_distance`` in place.

    Returns:
        The fronts as index lists (see :func:`non_dominated_fronts`).
    """
    fronts = non_dominated_fronts(population)
    for rank, indices in enumerate(fronts):
        members = [population[i] for i in indices]
        assign_crowding_distance(members)
        for individual in members:
            individual.rank = rank
    return fronts


def nsga2_order(population: Sequence[Individual]) -> List[int]:
    """Order a population from best to worst by NSGA-II's crowded comparison.

    Individuals are ranked by front first and, within a front, by descending
    crowding distance. Ranks and crowding distances are updated in place.

    Returns:
        Indices into ``population``, best first.
    """
    order: List[int] = []
    for indices in assign_rank_and_crowding(population):
        order.extend(sorted(indices, key=lambda i: -population[i].crowding_distance))
    return order
