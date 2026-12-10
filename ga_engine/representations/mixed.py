"""Mixed genomes: real, integer and categorical genes in one vector.

Many practical problems (hyperparameters, designs, schedules) mix kinds of
decision variables. :class:`MixedRepresentation` stores every gene as a float
and keeps each kind valid:

* a :class:`RealGene` behaves exactly like a :class:`RealRepresentation` gene;
* an :class:`IntegerGene` holds a whole number in ``[low, high]``. It varies on
  ``[low - 0.5, high + 0.5)`` and is rounded, so end values are as likely as
  inner ones, and a gene selected for mutation always moves at least one step;
* a :class:`CategoricalGene` holds the *index* of one of its ``choices``. As
  the order of categories means nothing, blending crossovers (SBX, BLX-alpha)
  copy it from one parent instead of averaging, and mutation resets it to a
  different category.

:meth:`MixedRepresentation.decode` turns a genome into the user's values (a
dict when the genes are named), :meth:`MixedRepresentation.encode` the reverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..enums import CrossoverMethod, MutationMethod
from ..errors import ConfigurationError
from .real import RealRepresentation

#: Below the half-step, so ``floor(x + 0.5)`` of the widened upper end is ``high``.
_EDGE = 1e-9


@dataclass(frozen=True)
class RealGene:
    """A continuous gene in ``[low, high]`` (finite, ``low < high``)."""

    low: float
    high: float


@dataclass(frozen=True)
class IntegerGene:
    """A whole-number gene in ``[low, high]`` (both included, ``low <= high``)."""

    low: int
    high: int


@dataclass(frozen=True)
class CategoricalGene:
    """One of ``choices`` (at least one; any values, compared by position)."""

    choices: Tuple[Any, ...]

    def __init__(self, choices: Sequence[Any]) -> None:
        object.__setattr__(self, "choices", tuple(choices))


GeneSpec = Union[RealGene, IntegerGene, CategoricalGene]


def _check_spec(position: str, spec: Any) -> Tuple[float, float, float, float]:
    """Validate a gene spec; return its true and widened ``(low, high)`` bounds."""
    if isinstance(spec, RealGene):
        low, high = float(spec.low), float(spec.high)
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ConfigurationError(f"gene {position}: RealGene needs finite low < high")
        return low, high, low, high
    if isinstance(spec, IntegerGene):
        if any(isinstance(v, bool) or not float(v).is_integer() for v in (spec.low, spec.high)):
            raise ConfigurationError(f"gene {position}: IntegerGene bounds must be whole numbers")
        low, high = float(spec.low), float(spec.high)
        if low > high:
            raise ConfigurationError(f"gene {position}: IntegerGene needs low <= high")
        return low, high, low - 0.5, high + 0.5 - _EDGE
    if isinstance(spec, CategoricalGene):
        if not spec.choices:
            raise ConfigurationError(f"gene {position}: CategoricalGene needs at least one choice")
        last = float(len(spec.choices) - 1)
        return 0.0, last, -0.5, last + 0.5 - _EDGE
    raise ConfigurationError(
        f"gene {position}: expected RealGene, IntegerGene or CategoricalGene, got {spec!r}"
    )


class MixedRepresentation(RealRepresentation):
    """A genome of real, integer and categorical genes.

    Args:
        genes: A sequence of gene specs, or a mapping ``name -> spec`` (then
            :meth:`decode` returns a dict in that order).

    Example::

        MixedRepresentation({
            "learning_rate": RealGene(1e-4, 1e-1),
            "layers": IntegerGene(1, 8),
            "activation": CategoricalGene(["relu", "tanh", "gelu"]),
        })

    Crossover and mutation methods are those of :class:`RealRepresentation`
    (SBX by default, Gaussian mutation by default), adapted per gene kind as
    described in the module documentation.

    Attributes:
        specs: The gene specs, in genome order.
        names: Gene names, or ``None`` for an unnamed sequence.

    Raises:
        ConfigurationError: If there are no genes or a spec is invalid.
    """

    def __init__(self, genes: Union[Sequence[GeneSpec], Mapping[str, GeneSpec]]) -> None:
        if isinstance(genes, Mapping):
            self.names: Optional[List[str]] = [str(name) for name in genes]
            self.specs: List[GeneSpec] = list(genes.values())
        else:
            self.names = None
            self.specs = list(genes)
        if not self.specs:
            raise ConfigurationError("MixedRepresentation needs at least one gene")
        labels = self.names or [str(i) for i in range(len(self.specs))]
        checked = [_check_spec(label, spec) for label, spec in zip(labels, self.specs)]
        self.true_lower = np.array([c[0] for c in checked])
        self.true_upper = np.array([c[1] for c in checked])
        widened = [(c[2], c[3]) for c in checked]
        degenerate = [i for i, (lo, hi) in enumerate(widened) if not lo < hi]
        if degenerate:  # pragma: no cover - widening always leaves room
            raise ConfigurationError(f"genes {degenerate} have an empty range")
        super().__init__(len(self.specs), widened)
        self.discrete = np.array([not isinstance(s, RealGene) for s in self.specs])
        self.categorical = np.array([isinstance(s, CategoricalGene) for s in self.specs])

    # -- user values ----------------------------------------------------------

    def decode(self, genes: np.ndarray) -> Union[List[Any], Dict[str, Any]]:
        """Convert a genome to the user's values: floats, ints and choices.

        Returns:
            A dict keyed by gene name when the genes are named, else a list.
        """
        array = np.asarray(genes, dtype=float)
        values: List[Any] = []
        for spec, value in zip(self.specs, array):
            if isinstance(spec, RealGene):
                values.append(float(value))
            elif isinstance(spec, IntegerGene):
                values.append(int(round(value)))
            else:
                values.append(spec.choices[int(round(value))])
        if self.names is None:
            return values
        return dict(zip(self.names, values))

    def encode(self, values: Union[Sequence[Any], Mapping[str, Any]]) -> np.ndarray:
        """Convert user values (as :meth:`decode` returns them) to a genome.

        Raises:
            ConfigurationError: If a value is missing, out of range or not one
                of the gene's choices.
        """
        if isinstance(values, Mapping):
            if self.names is None:
                raise ConfigurationError("encode got a mapping, but the genes are unnamed")
            missing = [name for name in self.names if name not in values]
            if missing:
                raise ConfigurationError(f"encode: missing values for {missing}")
            ordered = [values[name] for name in self.names]
        else:
            ordered = list(values)
            if len(ordered) != self.dimensions:
                raise ConfigurationError(f"encode needs {self.dimensions} values, got {len(ordered)}")
        genome = np.empty(self.dimensions)
        for i, (spec, value) in enumerate(zip(self.specs, ordered)):
            if isinstance(spec, CategoricalGene):
                matches = [k for k, choice in enumerate(spec.choices) if choice == value]
                if not matches:
                    raise ConfigurationError(f"encode: {value!r} is not a choice of gene {i}")
                genome[i] = matches[0]
            else:
                genome[i] = float(value)
        if not self.validate(genome):
            raise ConfigurationError(f"encode: values {ordered!r} are out of range")
        return genome

    def describe(self) -> Dict[str, Any]:
        """Describe every gene, so checkpoints detect a changed genome layout.

        ``bounds`` holds one ``[name, kind, ...]`` entry per gene (name ``None``
        for unnamed genes); checkpoints compare it exactly.
        """
        names: List[Optional[str]] = list(self.names) if self.names else [None] * self.dimensions
        described: List[Any] = []
        for name, spec in zip(names, self.specs):
            if isinstance(spec, RealGene):
                described.append([name, "real", float(spec.low), float(spec.high)])
            elif isinstance(spec, IntegerGene):
                described.append([name, "integer", int(spec.low), int(spec.high)])
            else:
                described.append([name, "categorical", [repr(c) for c in spec.choices]])
        return {"type": type(self).__name__, "dimensions": self.dimensions, "bounds": described}

    # -- creation / validity ------------------------------------------------

    def _snap(self, arr: np.ndarray) -> np.ndarray:
        """Round the discrete genes and clip every gene to its true range."""
        snapped = np.where(self.discrete, np.floor(arr + 0.5), arr)
        return np.asarray(np.clip(snapped, self.true_lower, self.true_upper))

    def random_individual(self, rng: np.random.Generator) -> np.ndarray:
        """Draw every gene uniformly (discrete genes: every value equally likely)."""
        return self._snap(super().random_individual(rng))

    def repair(self, individual: np.ndarray) -> np.ndarray:
        """Clip into range and round discrete genes (NaN becomes the midpoint)."""
        return self._snap(super().repair(individual))

    def validate(self, individual: np.ndarray) -> bool:
        """Whether every gene is in range and every discrete gene whole."""
        arr = np.asarray(individual)
        if arr.ndim != 1 or len(arr) != self.dimensions:
            return False
        try:
            values = arr.astype(float)
        except (TypeError, ValueError):
            return False
        in_range = (values >= self.true_lower) & (values <= self.true_upper)
        whole = ~self.discrete | (values == np.floor(values))
        return bool((in_range & whole).all())

    # -- variation ------------------------------------------------------------

    def crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        method: CrossoverMethod,
        rng: np.random.Generator,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Recombine as :class:`RealRepresentation`; categorical genes are never blended."""
        child1, child2 = super().crossover(parent1, parent2, method, rng, **kwargs)
        if method in (CrossoverMethod.SBX, CrossoverMethod.BLX_ALPHA) and self.categorical.any():
            p1, p2 = np.asarray(parent1, dtype=float), np.asarray(parent2, dtype=float)
            swap = rng.random(self.dimensions) < 0.5
            take_first = self.categorical & ~swap
            take_second = self.categorical & swap
            child1 = np.where(take_first, p1, np.where(take_second, p2, child1))
            child2 = np.where(take_first, p2, np.where(take_second, p1, child2))
        return self._snap(child1), self._snap(child2)

    def mutate(
        self,
        individual: np.ndarray,
        method: MutationMethod,
        rng: np.random.Generator,
        **kwargs: Any,
    ) -> np.ndarray:
        """Mutate as :class:`RealRepresentation`, then fix up the discrete genes.

        An integer gene the operator moved, but not far enough to change its
        rounded value, takes one step in the direction of the move. A
        categorical gene the operator touched is reset to a different choice.
        """
        original = np.asarray(individual, dtype=float)
        moved = super().mutate(original, method, rng, **kwargs)
        touched = moved != original
        result = self._snap(moved)
        stuck = touched & self.discrete & ~self.categorical & (result == original)
        if stuck.any():
            step = np.sign(moved - original)
            result = np.where(stuck, np.clip(original + step, self.true_lower, self.true_upper), result)
        reset = touched & self.categorical
        for index in np.flatnonzero(reset):
            count = int(self.true_upper[index]) + 1
            if count > 1:
                offset = int(rng.integers(1, count))
                result[index] = (int(original[index]) + offset) % count
            else:
                result[index] = original[index]
        return result
