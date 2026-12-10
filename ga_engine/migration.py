"""Emigrant selection and immigrant integration for the island model."""

from __future__ import annotations

from typing import Callable, Hashable, List, Optional, Sequence

import numpy as np

from .models import Individual
from .multiobjective import nsga2_order

ScoreFunction = Callable[[Individual], float]
KeyFunction = Callable[[np.ndarray], Hashable]


def select_emigrants(
    population: Sequence[Individual],
    count: int,
    *,
    multi_objective: bool,
    score: ScoreFunction,
) -> List[Individual]:
    """Choose the individuals that leave a population.

    Single-objective: the ``count`` best by ``score``. Multi-objective: the
    first ``count`` individuals in NSGA-II order, i.e. members of the first
    front with the largest crowding distance (good and diverse), continuing
    into later fronts only when the first front is smaller than ``count``.

    Returns:
        ``min(count, len(population))`` clones, so the source population is
        not aliased.
    """
    if not population or count <= 0:
        return []
    if multi_objective:
        return [population[i].clone() for i in nsga2_order(population)[:count]]
    return [ind.clone() for ind in sorted(population, key=score)[:count]]


def merge_immigrants(
    population: Sequence[Individual],
    immigrants: Sequence[Individual],
    size: int,
    *,
    multi_objective: bool,
    score: ScoreFunction,
    key: Optional[KeyFunction] = None,
) -> List[Individual]:
    """Merge immigrants into a population and keep the best ``size`` individuals.

    Ages are left unchanged (migration is not a generation).

    Args:
        key: Genome identity for duplicate elimination. When given, an
            immigrant whose key equals that of a resident or of an earlier
            immigrant is dropped.

    Returns:
        A new list of cloned individuals.
    """
    if key is not None:
        seen = {key(ind.genes) for ind in population}
        accepted = []
        for immigrant in immigrants:
            identity = key(immigrant.genes)
            if identity not in seen:
                seen.add(identity)
                accepted.append(immigrant)
        immigrants = accepted
    combined = list(population) + [m.clone() for m in immigrants]
    if multi_objective:
        order = nsga2_order(combined)
    else:
        order = sorted(range(len(combined)), key=lambda i: score(combined[i]))
    return [combined[i].clone() for i in order[:size]]
