"""Das-Dennis lattices on the unit simplex (NSGA-III reference directions).

Kept free of other ga_engine imports so both the NSGA-III survival code and
the test problems (to sample true Pareto fronts) can use it.
"""

from __future__ import annotations

from math import comb
from typing import List

import numpy as np


def reference_directions(objectives: int, partitions: int) -> np.ndarray:
    """Das-Dennis reference directions: a uniform lattice on the unit simplex.

    Args:
        objectives: Number of objectives ``m`` (>= 2).
        partitions: Divisions ``p`` of each axis (>= 1).

    Returns:
        A ``(C(m + p - 1, p), m)`` array whose rows are non-negative and sum to 1,
        e.g. 91 directions for ``m = 3, p = 12``.

    Raises:
        ValueError: If ``objectives < 2`` or ``partitions < 1``.
    """
    if objectives < 2 or partitions < 1:
        raise ValueError("reference_directions needs objectives >= 2 and partitions >= 1")
    rows: List[List[int]] = []

    def fill(prefix: List[int], remaining: int, slots: int) -> None:
        if slots == 1:
            rows.append(prefix + [remaining])
            return
        for value in range(remaining, -1, -1):
            fill(prefix + [value], remaining - value, slots - 1)

    fill([], partitions, objectives)
    return np.asarray(rows, dtype=float) / partitions


def direction_count(objectives: int, partitions: int) -> int:
    """Number of Das-Dennis directions, ``C(m + p - 1, p)``."""
    return comb(objectives + partitions - 1, partitions)


def default_partitions(objectives: int, population_size: int) -> int:
    """Largest number of partitions whose direction count fits the population.

    NSGA-III works best with about one reference direction per individual.
    At least one partition is used (``m`` directions, the axes).
    """
    partitions = 1
    while direction_count(objectives, partitions + 1) <= population_size:
        partitions += 1
    return partitions
