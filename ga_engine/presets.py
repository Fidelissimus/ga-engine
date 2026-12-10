"""Recommended starting settings for a problem.

:func:`recommend_settings` turns a short description of a problem (its
representation, number of objectives and evaluation budget) into keyword
arguments for :class:`~ga_engine.engine.GeneticAlgorithm` and ``run()``, plus a
note explaining each choice. The recommendations come from the measurements in
the benchmark suite (``tools/benchmark.py``) and the user guide; they are
starting points, not tuned optima. Unpack them and override what you know
better::

    preset = recommend_settings(rep, objectives=1, evaluations=20_000)
    ga = GeneticAlgorithm(representation=rep, fitness_function=f, **preset.engine_kwargs)
    result = ga.run(**preset.run_kwargs)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .enums import MultiObjectiveAlgorithm, MutationMethod
from .errors import ConfigurationError
from .representations.base import Representation
from .representations.permutation import PermutationRepresentation
from .simplex import default_partitions, direction_count
from .termination import is_integer

#: Population bounds for the size heuristic (about ten individuals per gene).
MIN_POPULATION = 30
MAX_POPULATION = 200


@dataclass
class Preset:
    """Recommended settings and the reasons for them.

    Attributes:
        engine_kwargs: Keyword arguments for ``GeneticAlgorithm`` (everything
            except ``representation`` and ``fitness_function``).
        run_kwargs: Keyword arguments for ``run()`` (``max_generations`` when
            an evaluation budget was given).
        notes: One sentence per decision, for logs or a notebook.
    """

    engine_kwargs: Dict[str, Any] = field(default_factory=dict)
    run_kwargs: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def recommend_settings(
    representation: Representation,
    *,
    objectives: int = 1,
    evaluations: Optional[int] = None,
    seed: Optional[int] = None,
) -> Preset:
    """Recommend engine and run settings for a problem.

    Args:
        representation: The genome the problem uses.
        objectives: Number of objectives the fitness function returns (1 for
            a single number).
        evaluations: Total evaluation budget; when given, ``max_generations``
            is derived from it.
        seed: Optional ``rng_seed`` to include.

    Returns:
        A :class:`Preset`.

    Raises:
        ConfigurationError: If ``objectives`` or ``evaluations`` is not a
            positive integer, or the budget is smaller than one population.
    """
    if not is_integer(objectives) or objectives < 1:
        raise ConfigurationError("objectives must be an integer >= 1")
    if evaluations is not None and (not is_integer(evaluations) or evaluations < 1):
        raise ConfigurationError("evaluations must be a positive integer")
    preset = Preset()
    engine, notes = preset.engine_kwargs, preset.notes

    size = min(MAX_POPULATION, max(MIN_POPULATION, 10 * representation.dimensions))
    notes.append(
        f"population_size={size}: about ten individuals per gene, kept within "
        f"{MIN_POPULATION}..{MAX_POPULATION}."
    )

    if isinstance(representation, PermutationRepresentation):
        engine["mutation_method"] = MutationMethod.INVERSION
        notes.append(
            "mutation_method=INVERSION: on the 25-city TSP benchmark it beat the default SWAP "
            "(median tour 4.35 against 4.66)."
        )

    if objectives >= 2:
        engine["multi_objective"] = True
        engine["eliminate_duplicates"] = True
        notes.append(
            "eliminate_duplicates=True: in multi-objective runs copies waste evaluations "
            "(ZDT1 median IGD 0.0084 -> 0.0077)."
        )
        if objectives >= 3:
            partitions = default_partitions(objectives, size)
            directions = direction_count(objectives, partitions)
            if directions < size // 2:
                # The lattice fitting the population is coarse: take the next
                # finer one and grow the population to cover it.
                partitions += 1
                directions = direction_count(objectives, partitions)
            engine["multi_objective_algorithm"] = MultiObjectiveAlgorithm.NSGA3
            engine["reference_partitions"] = partitions
            notes.append(
                f"NSGA-III with {directions} reference directions (reference_partitions="
                f"{partitions}): on DTLZ2 it lowered the IGD tenfold for 3 objectives "
                "and by more than half for 5."
            )
            covering = directions + directions % 2
            if size < covering:
                size = covering
                notes.append(f"population_size raised to {size} to cover the reference directions.")

    engine["population_size"] = size
    if seed is not None:
        engine["rng_seed"] = seed

    if evaluations is not None:
        if evaluations < 2 * size:
            raise ConfigurationError(
                f"an evaluation budget of {evaluations} is below two populations of {size}"
            )
        generations = evaluations // size - 1  # the initial population is evaluated too
        preset.run_kwargs["max_generations"] = generations
        notes.append(f"max_generations={generations}: {evaluations} evaluations / {size} per generation.")
    return preset
