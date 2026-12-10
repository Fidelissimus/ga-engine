"""Fitness-value semantics: normalisation, penalties and comparison.

Everything here is a pure function (or a tiny stateless class) over fitness
values, which keeps the rules for "what counts as better" in one place that is
shared by selection, replacement, adaptation and the island model.

All objectives are minimised. Non-finite handling:

* ``NaN`` objective values are mapped to ``+inf`` (worst possible).
* ``-inf`` is rejected: it would make an individual unbeatable and break
  fitness-proportionate weights, so it is treated as an evaluation failure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from .aliases import Fitness
from .models import Individual


def _to_python(raw: Any) -> Any:
    """Convert NumPy scalars/arrays to plain Python values."""
    if isinstance(raw, np.ndarray):
        return raw.item() if raw.ndim == 0 else raw.tolist()
    return raw


def _clean_objective(value: Any) -> float:
    """Convert one objective value to ``float``, mapping NaN to ``+inf``.

    Raises:
        ValueError: If the value is ``-inf`` or not convertible to float.
    """
    number = float(value)
    if math.isnan(number):
        return math.inf
    if number == -math.inf:
        raise ValueError("objective value is -inf")
    return number


def normalize_fitness(raw: Any, multi_objective: bool) -> Fitness:
    """Validate and normalise whatever the user's objective function returned.

    Args:
        raw: Return value of the objective function.
        multi_objective: Whether a tuple of >= 2 objectives is expected.

    Returns:
        A ``float`` (single-objective) or a ``tuple`` of floats.

    Raises:
        ValueError: If the shape does not match the objective mode or a value
            is ``-inf``.
        TypeError: If a value cannot be converted to ``float``.
    """
    value = _to_python(raw)
    if multi_objective:
        if not isinstance(value, (list, tuple)):
            raise ValueError("Multi-objective fitness must be a sequence of at least two numbers")
        if len(value) < 2:
            raise ValueError("Multi-objective fitness must contain at least two objectives")
        return tuple(_clean_objective(v) for v in value)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("Single-objective fitness must be a scalar or a one-element sequence")
        value = value[0]
    return _clean_objective(value)


def normalize_violation(raw: Any) -> float:
    """Collapse a constraint function's output to one non-negative violation.

    A scalar is clipped at zero; a sequence contributes the sum of its positive
    parts. ``NaN`` anywhere means "unknown", which is treated as ``+inf``
    (maximally infeasible).

    Raises:
        TypeError: If a value cannot be converted to ``float``.
        ValueError: If a value cannot be converted to ``float``.
    """
    value = _to_python(raw)
    parts = value if isinstance(value, (list, tuple)) else [value]
    total = 0.0
    for part in parts:
        number = float(part)
        if math.isnan(number):
            return math.inf
        total += max(0.0, number)
    return total


@dataclass
class BatchEvaluation:
    """Normalised results of one vectorised call, aligned with its genomes.

    Attributes:
        fitnesses: Normalised fitness per genome (meaningless where ``errors``
            holds a message).
        violations: Total constraint violation per genome.
        errors: ``None`` for a usable result, else the failure message.
        objective_count: Columns of a usable multi-objective result, else ``None``.
    """

    fitnesses: List[Fitness]
    violations: List[float]
    errors: List[Optional[str]]
    objective_count: Optional[int] = None

    @classmethod
    def failed(cls, count: int, message: str) -> "BatchEvaluation":
        """A batch in which every genome failed with ``message``."""
        return cls([math.inf] * count, [math.inf] * count, [message] * count, None)


_NEGATIVE_INFINITY_ERROR = "invalid result (ValueError: objective value is -inf)"


def normalize_batch(
    raw_values: Any,
    raw_violations: Any,
    count: int,
    *,
    multi_objective: bool,
    has_constraint: bool,
) -> BatchEvaluation:
    """Validate and normalise the output of vectorised user functions.

    Applies the same rules as :func:`normalize_fitness` and
    :func:`normalize_violation`, on whole arrays: ``NaN`` objectives become
    ``+inf``, a row containing ``-inf`` is a failure, and violations are the sum
    of the positive parts (``NaN`` anywhere in a row means ``+inf``).

    Args:
        raw_values: Objective output: ``count`` values (single-objective, also
            ``(count, 1)``) or a ``(count, m)`` array with ``m >= 2``.
        raw_violations: Constraint output: ``count`` values or ``(count, k)``.
            Ignored when ``has_constraint`` is false.
        count: Number of genomes in the batch.
        multi_objective: Expected objective mode.
        has_constraint: Whether a constraint function produced ``raw_violations``.

    Returns:
        The per-genome results. A result of the wrong shape or type fails the
        whole batch with an explanatory message.
    """
    try:
        values = np.asarray(raw_values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        return BatchEvaluation.failed(count, f"invalid result ({type(exc).__name__}: {exc})")
    if multi_objective:
        if values.ndim != 2 or len(values) != count or values.shape[1] < 2:
            return BatchEvaluation.failed(
                count,
                f"vectorised fitness_function returned shape {values.shape} for {count} "
                f"genomes; expected ({count}, objectives) with at least two objectives",
            )
    else:
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1 or len(values) != count:
            return BatchEvaluation.failed(
                count,
                f"vectorised fitness_function returned shape {values.shape} for {count} "
                f"genomes; expected ({count},)",
            )

    totals = np.zeros(count)
    if has_constraint:
        try:
            violations = np.asarray(raw_violations, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            return BatchEvaluation.failed(
                count, f"invalid constraint result ({type(exc).__name__}: {exc})"
            )
        if violations.ndim == 1 and len(violations) == count:
            violations = violations[:, None]
        if violations.ndim != 2 or len(violations) != count:
            return BatchEvaluation.failed(
                count,
                f"vectorised constraint_function returned shape {violations.shape} for "
                f"{count} genomes; expected ({count},) or ({count}, constraints)",
            )
        unknown = np.isnan(violations).any(axis=1)
        totals = np.where(unknown, math.inf, np.sum(np.maximum(violations, 0.0), axis=1))

    cleaned = np.where(np.isnan(values), math.inf, values)
    negative_infinity = cleaned == -math.inf
    if multi_objective:
        negative_infinity = negative_infinity.any(axis=1)
    errors = [_NEGATIVE_INFINITY_ERROR if bad else None for bad in negative_infinity.tolist()]
    rows = cleaned.tolist()
    fitnesses: List[Fitness] = [tuple(row) for row in rows] if multi_objective else rows
    return BatchEvaluation(
        fitnesses,
        [float(v) for v in totals.tolist()],
        errors,
        values.shape[1] if multi_objective else None,
    )


def penalized_fitness(fitness: float, violation: float, penalty: float) -> float:
    """Return ``fitness + penalty * violation`` without producing NaN.

    A zero penalty means constraints are ignored by the scalar comparison, even
    when the violation is infinite (``0 * inf`` would otherwise be NaN).
    """
    if violation == 0.0 or penalty == 0.0:
        return float(fitness)
    return float(fitness) + penalty * violation


def dominates(first: Tuple[float, ...], second: Tuple[float, ...]) -> bool:
    """Return whether ``first`` Pareto-dominates ``second`` (minimisation)."""
    return all(a <= b for a, b in zip(first, second)) and any(
        a < b for a, b in zip(first, second)
    )


class FitnessComparator:
    """Decides which of two evaluated solutions is better.

    Single-objective comparison uses the additive penalty
    ``fitness + penalty * violation``. Multi-objective comparison uses
    constrained Pareto dominance: feasible beats infeasible; two infeasible
    solutions compare by violation; two feasible ones by Pareto dominance.

    Args:
        multi_objective: Selects the comparison rule.
        penalty: Weight of the constraint violation (single-objective only).
    """

    def __init__(self, multi_objective: bool, penalty: float) -> None:
        self.multi_objective = multi_objective
        self.penalty = penalty

    def effective(self, individual: Individual) -> float:
        """Penalised scalar fitness (single-objective only; lower is better)."""
        return penalized_fitness(
            individual.fitness, individual.constraint_violation, self.penalty  # type: ignore[arg-type]
        )

    def is_better(
        self,
        first: Fitness,
        second: Fitness,
        first_violation: float = 0.0,
        second_violation: float = 0.0,
    ) -> bool:
        """Return whether ``first`` is strictly better than ``second``."""
        if self.multi_objective:
            first_ok = first_violation <= 0.0
            second_ok = second_violation <= 0.0
            if first_ok and not second_ok:
                return True
            if second_ok and not first_ok:
                return False
            if not first_ok and not second_ok:
                return first_violation < second_violation
            return dominates(tuple(first), tuple(second))  # type: ignore[arg-type]
        return penalized_fitness(first, first_violation, self.penalty) < penalized_fitness(  # type: ignore[arg-type]
            second, second_violation, self.penalty  # type: ignore[arg-type]
        )

    def better_of(self, first: Individual, second: Individual) -> Individual:
        """Return the strictly better individual, or ``second`` on a tie."""
        if self.is_better(
            first.fitness,
            second.fitness,
            first.constraint_violation,
            second.constraint_violation,
        ):
            return first
        return second
