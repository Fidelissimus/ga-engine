"""Island-model coordination of several :class:`GeneticAlgorithm` populations.

Each island evolves independently; every ``migration_interval`` generations the
best individuals of each island migrate to the next island in a ring.

By default the islands are driven one after another in this process
(parallelism, if wanted, comes from each island's own ``n_workers``). With
``n_workers > 1`` the model runs the islands *concurrently* in worker processes:
between two migrations the islands do not interact, so each worker advances one
island through a whole *epoch* (up to the next migration) and sends back its
state as a checkpoint snapshot, which is installed into the original engine.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import pickle
import time
from contextlib import ExitStack
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .checkpoint import EngineSnapshot
from .engine import GeneticAlgorithm
from .errors import ConfigurationError
from .models import Individual, RunResult
from .multiobjective import assign_rank_and_crowding
from .snapshots import capture_snapshot, install_snapshot
from .termination import StopCriteria, StopReason, is_integer

#: Signature of the ``on_generation`` hook: return a truthy value to stop the run.
IslandCallback = Callable[["IslandModel"], Optional[bool]]

LOGGER = logging.getLogger(__name__)


def _advance_island(task: Tuple[GeneticAlgorithm, int]) -> EngineSnapshot:
    """Worker task: run ``generations`` steps of a (pickled) island, return its state."""
    island, generations = task
    for _ in range(generations):
        island.step()
    return capture_snapshot(island)


class IslandModel:
    """Ring-topology island model.

    The islands must share the same genome description (representation type,
    dimensions, bounds) and objective mode so individuals can migrate between
    them. They may differ in everything else (operators, rates, population
    size, seeds), which is the usual way to add diversity.

    Args:
        islands: At least two engines.
        migration_interval: Generations between migrations (>= 1).
        migration_size: Individuals each island sends per migration; must not
            exceed the smallest island population.
        n_workers: ``<= 1`` (default) runs the islands one after another in
            this process. ``> 1`` runs up to that many islands concurrently in
            ``spawn`` worker processes; ``-1`` uses all CPUs. The islands'
            functions must then be picklable and the islands must evaluate
            serially (their own ``n_workers <= 1``). Stopping criteria and the
            ``on_generation`` hook are then applied at migration points (and
            at the end) rather than after every generation; with
            ``max_generations`` alone the result equals the sequential one.

    Raises:
        ConfigurationError: If the islands are incompatible or the migration
            or worker settings are invalid.
    """

    def __init__(
        self,
        islands: Sequence[GeneticAlgorithm],
        migration_interval: int = 20,
        migration_size: int = 2,
        *,
        n_workers: int = 0,
    ) -> None:
        if len(islands) < 2:
            raise ConfigurationError("IslandModel requires at least two islands")
        if not all(isinstance(island, GeneticAlgorithm) for island in islands):
            raise ConfigurationError("every island must be a GeneticAlgorithm")
        reference = islands[0]
        for index, island in enumerate(islands[1:], start=1):
            if island.multi_objective != reference.multi_objective:
                raise ConfigurationError(
                    f"island {index} differs from island 0 in multi_objective mode"
                )
            if island.representation.describe() != reference.representation.describe():
                raise ConfigurationError(
                    f"island {index} uses a different genome description than island 0"
                )
        if not is_integer(migration_interval) or migration_interval < 1:
            raise ConfigurationError("migration_interval must be an integer >= 1")
        smallest = min(island.population_size for island in islands)
        if not is_integer(migration_size) or not 1 <= migration_size <= smallest:
            raise ConfigurationError(
                f"migration_size must be between 1 and the smallest island population ({smallest})"
            )
        if not is_integer(n_workers) or n_workers < -1:
            raise ConfigurationError("n_workers must be an integer >= 0, or -1 for all CPUs")
        workers = (os.cpu_count() or 1) if n_workers == -1 else int(n_workers)
        if workers > 1:
            parallel_islands = [i for i, island in enumerate(islands) if island.n_workers > 1]
            if parallel_islands:
                raise ConfigurationError(
                    "with IslandModel(n_workers > 1) every island must evaluate serially; "
                    f"islands {parallel_islands} have n_workers > 1"
                )
        self.islands: List[GeneticAlgorithm] = list(islands)
        self.migration_interval = migration_interval
        self.migration_size = migration_size
        self.n_workers = workers
        self.multi_objective = reference.multi_objective
        self._stack: Optional[ExitStack] = None

    @property
    def parallel(self) -> bool:
        """Whether islands run concurrently in worker processes."""
        return self.n_workers > 1

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Release every island's worker pool."""
        for island in self.islands:
            island.close()

    def __enter__(self) -> "IslandModel":
        with ExitStack() as stack:
            for island in self.islands:
                stack.enter_context(island)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        stack, self._stack = self._stack, None
        if stack is not None:
            stack.__exit__(exc_type, exc, traceback)

    # -- migration -----------------------------------------------------------

    def _migrate(self) -> None:
        """Send each island's best individuals to the next island in the ring."""
        emigrants = [island.select_migrants(self.migration_size) for island in self.islands]
        count = len(self.islands)
        for index, island in enumerate(self.islands):
            island.accept_migrants(emigrants[(index - 1) % count])
        LOGGER.debug("Migrated %d individuals per island", self.migration_size)

    # -- run -----------------------------------------------------------------

    def run(
        self,
        max_generations: int = 500,
        stagnation_generations: Optional[int] = None,
        target_fitness: Optional[float] = None,
        resume: bool = False,
        on_generation: Optional[IslandCallback] = None,
    ) -> RunResult:
        """Evolve all islands in lock-step with periodic migration.

        Args:
            max_generations: Generation budget per island (``>= 0``).
            stagnation_generations: Stop when *every* island has stagnated for
                this many generations.
            target_fitness: Stop when *any* island reaches the target
                (single-objective only).
            resume: Continue the islands' current populations (they must all
                be initialised and at the same generation).
            on_generation: Optional hook called with this model after
                initialisation and after every generation (and its migration);
                with ``n_workers > 1`` after every epoch instead. Return a
                truthy value to stop (``stop_reason == "callback"``).

        Returns:
            A :class:`~ga_engine.models.RunResult`. Single-objective: the best
            solution over all islands. Multi-objective: the non-dominated set
            of the union of all island fronts. ``island_stats`` holds each
            island's statistics.

        Raises:
            ConfigurationError: On invalid arguments.
            RuntimeError: If ``resume`` is requested but the islands are not
                initialised or are out of sync.
            TypeError: If ``n_workers > 1`` and an island cannot be pickled.
        """
        criteria = StopCriteria(max_generations, stagnation_generations, target_fitness)
        criteria.require_single_objective(self.multi_objective)
        if self.parallel:
            self._require_picklable()

        started = time.perf_counter()
        reason: Optional[StopReason] = None
        with ExitStack() as stack:
            for island in self.islands:
                stack.enter_context(island.evaluation_pool())
            if resume:
                self._require_resumable()
            else:
                for island in self.islands:
                    island.initialize_population()
                reason = self._callback_stop(on_generation)
            if reason is None:
                if self.parallel:
                    reason = self._run_parallel(criteria, on_generation)
                else:
                    reason = self._run_sequential(criteria, on_generation)
        return self._build_result(reason, time.perf_counter() - started)

    def _stop_reason(self, criteria: StopCriteria) -> Optional[StopReason]:
        """Apply the stopping criteria to the islands' current state."""
        target = criteria.target_fitness
        return criteria.check(
            generation=self.generation,
            stagnation_count=min(i.stagnation_count for i in self.islands),
            target_reached=target is not None and any(i.target_reached(target) for i in self.islands),
        )

    def _run_sequential(
        self, criteria: StopCriteria, on_generation: Optional[IslandCallback]
    ) -> StopReason:
        """Advance every island one generation at a time in this process."""
        while True:
            reason = self._stop_reason(criteria)
            if reason is not None:
                return reason
            for island in self.islands:
                island.step()
            if self.generation % self.migration_interval == 0:
                self._migrate()
            reason = self._callback_stop(on_generation)
            if reason is not None:
                return reason

    def _run_parallel(
        self, criteria: StopCriteria, on_generation: Optional[IslandCallback]
    ) -> StopReason:
        """Advance the islands epoch by epoch in worker processes.

        An epoch ends at the next migration point or at ``max_generations``.
        The workers return each island's state as a snapshot, installed into
        the original engines (so references held by the caller stay valid).
        """
        context = mp.get_context("spawn")
        processes = min(self.n_workers, len(self.islands))
        pool = context.Pool(processes=processes)
        try:
            while True:
                reason = self._stop_reason(criteria)
                if reason is not None:
                    break
                to_migration = self.migration_interval - self.generation % self.migration_interval
                epoch = min(to_migration, criteria.max_generations - self.generation)
                tasks = [(island, epoch) for island in self.islands]
                for island, snapshot in zip(self.islands, pool.map(_advance_island, tasks)):
                    install_snapshot(island, snapshot)
                if self.generation % self.migration_interval == 0:
                    self._migrate()
                reason = self._callback_stop(on_generation)
                if reason is not None:
                    break
        except BaseException:
            pool.terminate()
            pool.join()
            raise
        pool.close()
        pool.join()
        return reason

    def _require_picklable(self) -> None:
        """Fail before starting processes if an island cannot travel to a worker.

        Raises:
            TypeError: If pickling an island fails (typically a lambda or a
                nested function as objective).
        """
        for index, island in enumerate(self.islands):
            try:
                pickle.dumps(island)
            except Exception as exc:  # noqa: BLE001 - pickle raises many unrelated types
                raise TypeError(
                    f"IslandModel(n_workers > 1) requires picklable islands; island {index} "
                    "cannot be pickled. Use module-level fitness and constraint functions."
                ) from exc

    @property
    def generation(self) -> int:
        """Generation counter of the islands (they advance in lock-step)."""
        return self.islands[0].generation

    def _callback_stop(self, hook: Optional[IslandCallback]) -> Optional[StopReason]:
        """Run the ``on_generation`` hook; returns ``CALLBACK`` if it asks to stop."""
        if hook is not None and hook(self):
            return StopReason.CALLBACK
        return None

    def _require_resumable(self) -> None:
        """Check that all islands hold a population and agree on the generation."""
        if any(not island.population for island in self.islands):
            raise RuntimeError("resume=True requires every island to be initialized or loaded")
        if len({island.generation for island in self.islands}) != 1:
            raise RuntimeError("resume=True requires all islands to be at the same generation")

    # -- results -------------------------------------------------------------

    def _build_result(self, reason: StopReason, elapsed: float) -> RunResult:
        """Combine the islands' states into one :class:`RunResult`."""
        island_stats = [island.get_stats() for island in self.islands]
        evaluations = sum(island.evaluations for island in self.islands)
        failures = sum(island.evaluation_failures for island in self.islands)
        pareto_front: Optional[List[Individual]] = None

        if self.multi_objective:
            pareto_front, owner = self._merged_pareto_front()
            best = min(pareto_front, key=lambda ind: tuple(ind.fitness))  # type: ignore[arg-type]
            stats = island_stats[owner[id(best)]]
        else:
            owner_index, best_island = min(
                enumerate(self.islands),
                key=lambda pair: pair[1].effective_fitness(pair[1].best_individual),  # type: ignore[arg-type]
            )
            if best_island.best_individual is None:
                raise RuntimeError("Island has no best individual; initialise it first")
            best = best_island.best_individual.clone()
            stats = island_stats[owner_index]

        return RunResult(
            best_individual=best,
            best_fitness=best.fitness,
            generation=self.generation,
            elapsed_seconds=elapsed,
            converged=reason in (StopReason.TARGET_FITNESS, StopReason.STAGNATION),
            stop_reason=reason.value,
            stats=stats,
            pareto_front=pareto_front,
            evaluations=evaluations,
            evaluation_failures=failures,
            island_stats=island_stats,
        )

    def _merged_pareto_front(self) -> Tuple[List[Individual], Dict[int, int]]:
        """Return the global non-dominated set and the island each member came from."""
        members: List[Individual] = []
        origin: List[int] = []
        for index, island in enumerate(self.islands):
            for individual in island.get_pareto_front():
                members.append(individual)
                origin.append(index)
        fronts = assign_rank_and_crowding(members)
        front = [members[i] for i in fronts[0]]
        owner = {id(members[i]): origin[i] for i in fronts[0]}
        return front, owner
