"""NSGA-III survival: reference-direction niching for many-objective problems.

NSGA-II's crowding distance stops spreading solutions well beyond two or three
objectives. NSGA-III (Deb & Jain, 2014) keeps the same non-dominated sorting
but fills the last admitted front by *niching* on a fixed set of reference
directions spread evenly over the unit simplex:

1. objectives are translated by the ideal point and scaled by the intercepts
   of the hyperplane through the extreme points (falling back to the nadir of
   the first front when that hyperplane is degenerate);
2. every solution is associated with the reference direction at the smallest
   perpendicular distance;
3. the last front is admitted one solution at a time, always to a direction
   that currently has the fewest associated survivors (ties broken at random),
   preferring the closest solution when that direction has none yet.

The normalisation is recomputed every generation from the current population,
so the procedure keeps no state between generations (checkpoints and the
island model need nothing extra).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .multiobjective import fronts_from_arrays
from .simplex import default_partitions, direction_count, reference_directions

__all__ = [
    "associate",
    "default_partitions",
    "direction_count",
    "normalize",
    "nsga3_select",
    "reference_directions",
]


def normalize(fitness: np.ndarray, first_front: np.ndarray) -> np.ndarray:
    """Translate by the ideal point and scale by the hyperplane intercepts.

    Args:
        fitness: ``(n, m)`` finite objective values.
        first_front: Boolean mask of the non-dominated rows (for the nadir
            fallback).

    Returns:
        ``(n, m)`` normalised objectives; the ideal point maps to the origin
        and each extreme point to about 1 on its own axis.
    """
    ideal = fitness.min(axis=0)
    translated = fitness - ideal
    count = fitness.shape[1]
    weights = np.full((count, count), 1e-6)
    np.fill_diagonal(weights, 1.0)
    # Achievement scalarising function: extreme point of axis i minimises
    # max_j(f_j / w_ij), i.e. is large on axis i and small on all others.
    asf = np.max(translated[:, None, :] / weights[None, :, :], axis=2)
    extremes = translated[np.argmin(asf, axis=0)]
    intercepts: Optional[np.ndarray] = None
    try:
        plane = np.linalg.solve(extremes, np.ones(count))
        candidate = 1.0 / plane
        if np.all(np.isfinite(candidate)) and np.all(candidate > 1e-6):
            intercepts = candidate
    except np.linalg.LinAlgError:
        pass
    if intercepts is None:
        reference = translated[first_front] if np.any(first_front) else translated
        intercepts = reference.max(axis=0)
    span = translated.max(axis=0)
    intercepts = np.where(intercepts > 1e-12, intercepts, np.where(span > 1e-12, span, 1.0))
    normalized: np.ndarray = translated / intercepts
    return normalized


def associate(normalized: np.ndarray, directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest reference direction (by perpendicular distance) of every row.

    Returns:
        ``(niche, distance)``: the index of each row's direction and the
        perpendicular distance to it.
    """
    units = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    projection = normalized @ units.T
    squared = np.sum(np.square(normalized), axis=1, keepdims=True) - np.square(projection)
    distances = np.sqrt(np.maximum(squared, 0.0))
    niche = np.argmin(distances, axis=1)
    return niche, distances[np.arange(len(normalized)), niche]


def nsga3_select(
    fitness: np.ndarray,
    violation: np.ndarray,
    size: int,
    directions: np.ndarray,
    rng: np.random.Generator,
) -> List[int]:
    """Choose ``size`` survivors by non-dominated sorting and niching.

    Args:
        fitness: ``(n, m)`` objective values (minimised); non-finite rows (e.g.
            failed evaluations) are admitted last.
        violation: ``(n,)`` constraint violations (constrained dominance).
        size: Number of survivors, at most ``n``.
        directions: ``(H, m)`` reference directions.
        rng: Breaks ties between equally crowded directions and candidates.

    Returns:
        Indices of the survivors: whole fronts first (in front order), then the
        niched part of the last front in admission order.
    """
    fronts = fronts_from_arrays(fitness, violation)
    chosen: List[int] = []
    last: List[int] = []
    for front in fronts:
        if len(chosen) + len(front) <= size:
            chosen.extend(front)
            if len(chosen) == size:
                return chosen
        else:
            last = list(front)
            break
    if not last:
        return chosen

    candidates = np.asarray(chosen + last)
    finite = np.all(np.isfinite(fitness[candidates]), axis=1)
    finite_last = [i for i in last if np.all(np.isfinite(fitness[i]))]
    other_last = [i for i in last if not np.all(np.isfinite(fitness[i]))]
    needed = size - len(chosen)
    if finite_last:
        rows = candidates[finite]
        first_front = np.isin(rows, fronts[0])
        niche_of, distance_of = associate(normalize(fitness[rows], first_front), directions)
        niche = dict(zip(rows.tolist(), niche_of.tolist()))
        distance = dict(zip(rows.tolist(), distance_of.tolist()))
        counts = np.zeros(len(directions), dtype=int)
        for index in chosen:
            if index in niche:
                counts[niche[index]] += 1
        pool: Dict[int, List[int]] = {}
        for index in finite_last:
            pool.setdefault(niche[index], []).append(index)
        while needed > 0 and pool:
            open_niches = np.array(list(pool), dtype=np.int64)
            least = counts[open_niches].min()
            tied = open_niches[counts[open_niches] == least]
            target = int(tied[rng.integers(len(tied))]) if len(tied) > 1 else int(tied[0])
            members = pool[target]
            if counts[target] == 0:
                pick = min(members, key=lambda i: (distance[i], i))
            else:
                pick = members[int(rng.integers(len(members)))] if len(members) > 1 else members[0]
            chosen.append(pick)
            members.remove(pick)
            if not members:
                del pool[target]
            counts[target] += 1
            needed -= 1
    chosen.extend(other_last[:needed])
    return chosen
