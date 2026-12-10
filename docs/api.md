# API reference

> Generated from the source by `tools/generate_api_docs.py`. Do not edit by hand;
> run `python tools/generate_api_docs.py` after changing a docstring or signature.

Everything listed here is importable from `ga_engine`, except the submodule
sections at the end, which name their module.

## Contents

- **Engines**: [`GeneticAlgorithm`](#class-geneticalgorithm), [`IslandModel`](#class-islandmodel)
- **Configuration**: [`GAConfig`](#class-gaconfig)
- **Representations**: [`Representation`](#class-representation), [`RealRepresentation`](#class-realrepresentation), [`IntegerRepresentation`](#class-integerrepresentation), [`BinaryRepresentation`](#class-binaryrepresentation), [`PermutationRepresentation`](#class-permutationrepresentation), [`MixedRepresentation`](#class-mixedrepresentation), [`RealGene`](#class-realgene), [`IntegerGene`](#class-integergene), [`CategoricalGene`](#class-categoricalgene)
- **Results and data**: [`RunResult`](#class-runresult), [`Individual`](#class-individual), [`StopReason`](#enum-stopreason)
- **Choices**: [`SelectionMethod`](#enum-selectionmethod), [`CrossoverMethod`](#enum-crossovermethod), [`MutationMethod`](#enum-mutationmethod), [`ReplacementMethod`](#enum-replacementmethod), [`MultiObjectiveAlgorithm`](#enum-multiobjectivealgorithm), [`EvaluationErrorPolicy`](#enum-evaluationerrorpolicy)
- **Errors**: [`GAEngineError`](#exception-gaengineerror), [`ConfigurationError`](#exception-configurationerror), [`EvaluationError`](#exception-evaluationerror), [`CheckpointError`](#exception-checkpointerror)
- **Utilities**: [`enable_console_logging`](#enable_console_logging)
- **Test problems** (`ga_engine.benchmarks`): [`sphere`](#sphere), [`rastrigin`](#rastrigin), [`rosenbrock`](#rosenbrock), [`ackley`](#ackley), [`zdt1`](#zdt1), [`zdt1_pareto_front`](#zdt1_pareto_front), [`dtlz2`](#dtlz2), [`dtlz2_pareto_front`](#dtlz2_pareto_front), [`onemax`](#onemax), [`KnapsackProblem`](#class-knapsackproblem), [`TspProblem`](#class-tspproblem)
- **Quality metrics** (`ga_engine.metrics`): [`hypervolume`](#hypervolume), [`igd`](#igd), [`gd`](#gd), [`objective_matrix`](#objective_matrix)
- **Recommended settings** (`ga_engine.presets`): [`recommend_settings`](#recommend_settings), [`Preset`](#class-preset)
- **CSV export** (`ga_engine.export`): [`stats_to_csv`](#stats_to_csv), [`individuals_to_csv`](#individuals_to_csv), [`read_stats_csv`](#read_stats_csv)
- **Plotting** (`ga_engine.plotting`): [`plot_convergence`](#plot_convergence), [`plot_pareto_front`](#plot_pareto_front)
- **NSGA-III reference directions** (`ga_engine.nsga3`): [`reference_directions`](#reference_directions), [`direction_count`](#direction_count), [`default_partitions`](#default_partitions)

## Engines

### class `GeneticAlgorithm`

*Defined in `ga_engine.engine`.*

```python
GeneticAlgorithm(
    population_size: int,
    representation: Representation,
    fitness_function: ObjectiveFunction,
    selection_method: SelectionMethod = SelectionMethod.TOURNAMENT,
    crossover_method: Optional[CrossoverMethod] = None,
    mutation_method: Optional[MutationMethod] = None,
    replacement_method: ReplacementMethod = ReplacementMethod.GENERATIONAL,
    crossover_prob: float = 0.8,
    mutation_prob: Optional[float] = None,
    elitism_count: int = 1,
    tournament_size: int = 3,
    rng_seed: Optional[int] = None,
    multi_objective: bool = False,
    n_workers: int = 0,
    adaptive_mutation: bool = False,
    restart_on_stagnation: Optional[int] = None,
    verbose: bool = False,
    gene_mutation_prob: Optional[float] = None,
    mutation_sigma: Optional[float] = None,
    constraint_function: Optional[ConstraintFunction] = None,
    constraint_penalty: float = 1.0,
    *,
    crossover_params: Optional[Mapping[str, Any]] = None,
    mutation_params: Optional[Mapping[str, Any]] = None,
    steady_state_offspring: Optional[int] = None,
    adaptation_window: int = 10,
    stagnation_tolerance: float = 0.0,
    evaluation_error_policy: EvaluationErrorPolicy = EvaluationErrorPolicy.PENALIZE,
    vectorized: bool = False,
    eliminate_duplicates: bool = False,
    multi_objective_algorithm: MultiObjectiveAlgorithm = MultiObjectiveAlgorithm.NSGA2,
    reference_partitions: Optional[int] = None,
) -> None
```

Single-population genetic algorithm with optional NSGA-II mode.

The engine can be used as a context manager; leaving the ``with`` block
shuts down any worker pool (aborting it if an exception is propagating):

```python
with GeneticAlgorithm(100, RealRepresentation(10, (-5, 5)), sphere) as ga:
    result = ga.run(max_generations=200)
```

The engine is not thread-safe.

**Args**

- `population_size`: Number of individuals (>= 2).
- `representation`: Genome encoding and operators.
- `fitness_function`: ``f(genes)`` -> float, or a sequence of floats when ``multi_objective`` is true. Minimised.
- `selection_method`: Parent-selection strategy.
- `crossover_method`: Recombination operator; ``None`` uses the representation's default.
- `mutation_method`: Mutation operator; ``None`` uses the representation's default.
- `replacement_method`: ``GENERATIONAL`` replaces the whole population; ``STEADY_STATE`` creates only a few offspring per generation that compete with the population (see ``steady_state_offspring``).
- `crossover_prob`: Probability a mating pair is recombined.
- `mutation_prob`: Probability an offspring is mutated. ``None`` uses the representation's ``DEFAULT_MUTATION_PROB``: 1.0 for real, integer and binary genomes (each gene then mutates with ``gene_mutation_prob``), 0.4 for permutations, 0.1 for custom representations.
- `elitism_count`: Elites kept by generational replacement.
- `tournament_size`: Contestants per tournament.
- `rng_seed`: Seed for the engine's private random generator.
- `multi_objective`: Enable NSGA-II (``fitness_function`` returns a sequence).
- `n_workers`: Processes for parallel evaluation; ``<= 1`` is serial and ``-1`` uses all CPUs. Functions must be picklable (module level).
- `adaptive_mutation`: Adapt mutation intensity with the 1/5 success rule.
- `restart_on_stagnation`: After this many stagnating generations, replace the worst ~10 % of the population with random individuals.
- `verbose`: Attach console logging at DEBUG level.
- `gene_mutation_prob`: Per-gene mutation probability (default ``1/dimensions``).
- `mutation_sigma`: Gaussian step size as a fraction of the gene range.
- `constraint_function`: ``g(genes)`` -> violation (positive = violated) or a sequence of violations.
- `constraint_penalty`: Weight of violations in single-objective comparison.
- `crossover_params`: Extra crossover keyword arguments, e.g. ``{"eta": 15}``.
- `mutation_params`: Extra mutation keyword arguments, e.g. ``{"eta_m": 30}``.
- `steady_state_offspring`: Offspring per generation in ``STEADY_STATE`` mode (default ``max(2, population_size // 10)``; pass ``population_size`` for a classic (mu + lambda) strategy).
- `adaptation_window`: Minimum mutation trials before adapting.
- `stagnation_tolerance`: Improvements smaller than this do not reset the stagnation counter (single-objective only).
- `evaluation_error_policy`: ``PENALIZE`` (default) or ``RAISE`` when user code fails.
- `vectorized`: Call ``fitness_function`` (and ``constraint_function``) once per batch with a ``(count, dimensions)`` matrix, one genome per row; they must return ``count`` values (``(count, objectives)`` in multi-objective mode). Much faster for NumPy-written objectives.
- `eliminate_duplicates`: Keep exact copies out of the population. Random genomes (initial population, restarts) are redrawn and duplicate immigrants dropped; in multi-objective and ``STEADY_STATE`` runs a child equal to a population member or an earlier child is also mutated again (then replaced by a random genome). Generational single-objective children are left alone, because copies are how parents survive there. Equality is ``representation.genome_key``.
- `multi_objective_algorithm`: ``NSGA2`` (default; crowding distance) or ``NSGA3`` (reference-direction niching, for four or more objectives). Requires ``multi_objective=True`` for ``NSGA3``.
- `reference_partitions`: NSGA-III lattice divisions per objective axis; the number of reference directions is ``C(m + p - 1, p)``. ``None`` picks the largest ``p`` whose direction count does not exceed ``population_size``.

**Attributes**

- `config`: The resolved, immutable `GAConfig`.
- `population`: Current individuals (empty until initialised).
- `generation`: Number of completed generations.
- `rng`: The engine's ``numpy.random.Generator``.

**Raises**

- `ConfigurationError`: If any argument is invalid or the representation does not support the requested operators.

**Properties**

- `best_individual`: Best (single-objective) or representative (multi-objective) solution so far.
- `stagnation_count`: Generations since the last (significant) improvement.
- `best_fitness_history`: Best-so-far fitness after every generation (index 0 = initial population).
- `mutation_prob`: Current probability that an offspring is mutated (may adapt).
- `gene_mutation_prob`: Current per-gene mutation probability (may adapt).
- `stats`: Live statistics dictionary; use `get_stats` for a safe copy.
- `evaluations`: Fitness evaluations performed since the population was initialised.
- `evaluation_failures`: How many of those evaluations failed.

#### `GeneticAlgorithm.evaluation_pool`

```python
evaluation_pool() -> Iterator[None]
```

Keep the worker pool alive for the duration of a ``with`` block.

The pool is started if parallel evaluation is configured and not yet
running, and shut down on exit only if this call started it. On error
the pool is terminated instead of drained. ``run()`` uses this
internally; call it yourself to share one pool across several steps.

#### `GeneticAlgorithm.close`

```python
close() -> None
```

Release the worker pool, if any. Safe to call repeatedly.

#### `GeneticAlgorithm.effective_fitness`

```python
effective_fitness(individual: Individual) -> float
```

Penalised scalar fitness used for single-objective comparison.

#### `GeneticAlgorithm.initialize_population`

```python
initialize_population(initial_genomes: Optional[Sequence[np.ndarray]] = None) -> None
```

Create and evaluate a population, starting a new run.

**Args**

- `initial_genomes`: Optional starting genomes (for example known good solutions). At most ``population_size`` are used; the remaining slots are filled randomly. Each is repaired into validity.

**Raises**

- `ConfigurationError`: If more genomes than ``population_size`` are given, or a genome has the wrong length.

#### `GeneticAlgorithm.select_parents`

```python
select_parents() -> Tuple[Individual, Individual]
```

Select two distinct parents and return clones of them.

**Raises**

- `RuntimeError`: If the population has not been initialised.

#### `GeneticAlgorithm.create_offspring`

```python
create_offspring(parent1: Individual, parent2: Individual) -> List[Individual]
```

Create, evaluate and return two children of the given parents.

This is the low-level building block of `step`; it also feeds the
adaptive-mutation statistics. It does not touch the population.

#### `GeneticAlgorithm.replacement`

```python
replacement(offspring: Sequence[Individual]) -> None
```

Form the next population from the current one and ``offspring``.

See `SurvivalPolicy` for the rules.

**Raises**

- `ConfigurationError`: If the offspring count does not suit the scheme.

#### `GeneticAlgorithm.refresh_ranking`

```python
refresh_ranking() -> List[List[int]]
```

Recompute NSGA-II ranks and crowding distances; returns the fronts.

#### `GeneticAlgorithm.step`

```python
step() -> None
```

Advance the search by one generation (initialising it if necessary).

In ``STEADY_STATE`` mode a "generation" is one step that creates only
``steady_state_offspring`` children, so many more generations are needed
for the same number of evaluations.

#### `GeneticAlgorithm.target_reached`

```python
target_reached(target_fitness: float) -> bool
```

Whether the best solution is feasible and at least as good as the target.

#### `GeneticAlgorithm.run`

```python
run(
    max_generations: int = 500,
    stagnation_generations: Optional[int] = None,
    target_fitness: Optional[float] = None,
    resume: bool = False,
    on_generation: Optional[GenerationCallback] = None,
) -> RunResult
```

Evolve until a stopping criterion is met.

**Args**

- `max_generations`: Generation budget (``>= 0``); the run stops when ``generation`` reaches it.
- `stagnation_generations`: Stop after this many generations without improvement (``>= 1``), or ``None`` to disable.
- `target_fitness`: Stop once a feasible solution at least this good is found (single-objective only).
- `resume`: Continue the current/loaded population instead of initialising a new one.
- `on_generation`: Optional hook called with the engine after the initial population is evaluated and after every generation. Return a truthy value to stop the run (``stop_reason`` is then ``"callback"``). Use it for progress output or custom criteria.

**Returns**

- A `RunResult`. ``stop_reason`` is ``"target_fitness"``, ``"stagnation"``, ``"callback"`` or ``"max_generations"``.

**Raises**

- `ConfigurationError`: On invalid arguments.
- `RuntimeError`: If ``resume`` is requested without a population.
- `EvaluationError`: Under the ``RAISE`` failure policy.

#### `GeneticAlgorithm.get_best`

```python
get_best() -> Tuple[np.ndarray, Fitness]
```

Return ``(genes, fitness)`` of the best (or representative) solution.

**Raises**

- `RuntimeError`: If no population exists yet.

#### `GeneticAlgorithm.get_stats`

```python
get_stats() -> Dict[str, List[Any]]
```

Return a deep copy of the accumulated generation statistics.

#### `GeneticAlgorithm.get_pareto_front`

```python
get_pareto_front() -> List[Individual]
```

Return clones of the current non-dominated set.

**Raises**

- `ConfigurationError`: If the engine is not in multi-objective mode.

#### `GeneticAlgorithm.select_migrants`

```python
select_migrants(count: int) -> List[Individual]
```

Return clones of the ``count`` best individuals for emigration.

#### `GeneticAlgorithm.accept_migrants`

```python
accept_migrants(migrants: Sequence[Individual]) -> None
```

Merge immigrants in, keeping the best ``population_size`` individuals.

#### `GeneticAlgorithm.save_checkpoint`

```python
save_checkpoint(path: PathLike) -> None
```

Persist the complete run state to a ``.json`` or ``.npz`` file.

The write is atomic. The fitness function and the engine settings are
*not* stored; see ``docs/checkpoints.md``.

**Raises**

- `CheckpointError`: If the suffix is unsupported or the population is empty.

#### `GeneticAlgorithm.load_checkpoint`

```python
load_checkpoint(path: PathLike) -> None
```

Restore run state from a checkpoint written by `save_checkpoint`.

The engine must be configured compatibly (population size,
representation type, dimensions, bounds, objective mode). Loading is
all-or-nothing: the file is parsed and validated completely before any
engine state changes. Continue with ``run(..., resume=True)``.

**Raises**

- `CheckpointError`: If the file is corrupt or incompatible.
- `FileNotFoundError`: If the file does not exist.

### class `IslandModel`

*Defined in `ga_engine.islands`.*

```python
IslandModel(
    islands: Sequence[GeneticAlgorithm],
    migration_interval: int = 20,
    migration_size: int = 2,
    *,
    n_workers: int = 0,
) -> None
```

Ring-topology island model.

The islands must share the same genome description (representation type,
dimensions, bounds) and objective mode so individuals can migrate between
them. They may differ in everything else (operators, rates, population
size, seeds), which is the usual way to add diversity.

**Args**

- `islands`: At least two engines.
- `migration_interval`: Generations between migrations (>= 1).
- `migration_size`: Individuals each island sends per migration; must not exceed the smallest island population.
- `n_workers`: ``<= 1`` (default) runs the islands one after another in this process. ``> 1`` runs up to that many islands concurrently in ``spawn`` worker processes; ``-1`` uses all CPUs. The islands' functions must then be picklable and the islands must evaluate serially (their own ``n_workers <= 1``). Stopping criteria and the ``on_generation`` hook are then applied at migration points (and at the end) rather than after every generation; with ``max_generations`` alone the result equals the sequential one.

**Raises**

- `ConfigurationError`: If the islands are incompatible or the migration or worker settings are invalid.

**Properties**

- `parallel`: Whether islands run concurrently in worker processes.
- `generation`: Generation counter of the islands (they advance in lock-step).

#### `IslandModel.close`

```python
close() -> None
```

Release every island's worker pool.

#### `IslandModel.run`

```python
run(
    max_generations: int = 500,
    stagnation_generations: Optional[int] = None,
    target_fitness: Optional[float] = None,
    resume: bool = False,
    on_generation: Optional[IslandCallback] = None,
) -> RunResult
```

Evolve all islands in lock-step with periodic migration.

**Args**

- `max_generations`: Generation budget per island (``>= 0``).
- `stagnation_generations`: Stop when *every* island has stagnated for this many generations.
- `target_fitness`: Stop when *any* island reaches the target (single-objective only).
- `resume`: Continue the islands' current populations (they must all be initialised and at the same generation).
- `on_generation`: Optional hook called with this model after initialisation and after every generation (and its migration); with ``n_workers > 1`` after every epoch instead. Return a truthy value to stop (``stop_reason == "callback"``).

**Returns**

- A `RunResult`. Single-objective: the best solution over all islands. Multi-objective: the non-dominated set of the union of all island fronts. ``island_stats`` holds each island's statistics.

**Raises**

- `ConfigurationError`: On invalid arguments.
- `RuntimeError`: If ``resume`` is requested but the islands are not initialised or are out of sync.
- `TypeError`: If ``n_workers > 1`` and an island cannot be pickled.

## Configuration

### class `GAConfig`

*Defined in `ga_engine.config`.*

```python
GAConfig(
    population_size: int,
    selection_method: SelectionMethod,
    crossover_method: CrossoverMethod,
    mutation_method: MutationMethod,
    replacement_method: ReplacementMethod,
    crossover_prob: float,
    mutation_prob: float,
    gene_mutation_prob: float,
    elitism_count: int,
    tournament_size: int,
    multi_objective: bool,
    n_workers: int,
    adaptive_mutation: bool,
    restart_on_stagnation: Optional[int],
    mutation_sigma: float,
    constraint_penalty: float,
    crossover_params: Mapping[str, Any],
    mutation_params: Mapping[str, Any],
    offspring_per_generation: int,
    adaptation_window: int,
    stagnation_tolerance: float,
    evaluation_error_policy: EvaluationErrorPolicy,
    verbose: bool,
    vectorized: bool = False,
    eliminate_duplicates: bool = False,
    multi_objective_algorithm: MultiObjectiveAlgorithm = MultiObjectiveAlgorithm.NSGA2,
    reference_partitions: Optional[int] = None,
) -> None
```

Resolved settings of a `GeneticAlgorithm`.

**Attributes**

- `population_size`: Number of individuals.
- `selection_method`: Parent-selection strategy.
- `crossover_method`: Resolved recombination operator.
- `mutation_method`: Resolved mutation operator.
- `replacement_method`: Survivor-selection scheme.
- `crossover_prob`: Probability that a mating pair is recombined.
- `mutation_prob`: Initial probability that an offspring is mutated.
- `gene_mutation_prob`: Initial per-gene mutation probability.
- `elitism_count`: Elites preserved by generational replacement.
- `tournament_size`: Contestants per tournament.
- `multi_objective`: Whether NSGA-II mode is used.
- `n_workers`: Worker processes for evaluation (``<= 1`` = serial).
- `adaptive_mutation`: Whether mutation intensity adapts online.
- `restart_on_stagnation`: Stagnating generations before random individuals are injected (``None`` disables).
- `mutation_sigma`: Initial Gaussian step as a fraction of the gene range.
- `constraint_penalty`: Weight of constraint violation in scalar fitness.
- `crossover_params`: Extra keyword arguments for the crossover operator.
- `mutation_params`: Extra keyword arguments for the mutation operator.
- `offspring_per_generation`: Offspring created (and evaluated) per step.
- `adaptation_window`: Minimum mutation trials before an adaptation step.
- `stagnation_tolerance`: Minimum improvement that resets stagnation.
- `evaluation_error_policy`: Handling of failing user functions.
- `verbose`: Whether to attach console logging.
- `vectorized`: Whether user functions receive a whole batch as a matrix.
- `eliminate_duplicates`: Whether new genomes that duplicate one already in the population are varied again before evaluation.
- `multi_objective_algorithm`: Survival scheme of multi-objective runs.
- `reference_partitions`: NSGA-III reference-lattice divisions (``None`` = chosen from the population size once the objective count is known).

## Representations

### class `Representation`

*Defined in `ga_engine.representations.base`.*

```python
Representation(dimensions: int, bounds: Optional[Tuple[float, float]] = None)
```

Interface between the engine and a genome encoding.

Subclasses implement genome creation, recombination, mutation and repair.
They may also declare capability metadata (the ``SUPPORTED_*``,
``DEFAULT_*`` and ``*_PARAMS`` class variables) so the engine can reject an
unsupported operator at construction time instead of mid-run, and pick
sensible default operators. Leaving the metadata as ``None`` opts out of
those checks, so a minimal custom subclass works without declaring any
metadata.

**Attributes**

- `dimensions`: Genome length.
- `bounds`: Optional ``(lower, upper)`` gene bounds.

#### `Representation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Generate one valid random genome.

#### `Representation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Create two children from two parents (inputs are never modified).

#### `Representation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Return a mutated copy of a genome (the input is never modified).

#### `Representation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Return a genome repaired to satisfy the hard representation rules.

#### `Representation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Return whether a genome already satisfies the hard rules.

#### `Representation.make_valid`

```python
make_valid(genes: np.ndarray) -> np.ndarray
```

Return an owned, valid genome of the canonical dtype.

A genome that already passes `validate` is only copied (and cast
to `GENOME_DTYPE`); otherwise `repair` runs first.

**Args**

- `genes`: Any array-like genome.

**Returns**

- A new array that satisfies `validate`.

**Raises**

- `ConfigurationError`: If the genome is not a 1-D array of ``dimensions`` genes, or repair cannot produce a valid genome (a faulty representation).

#### `Representation.absolute_sigma`

```python
absolute_sigma(fraction: float) -> float
```

Translate a relative Gaussian step size into gene units.

**Args**

- `fraction`: Step size as a fraction of the gene range.

**Returns**

- The absolute standard deviation. The default is the identity; bounded real-valued representations scale by the range.

#### `Representation.diversity`

```python
diversity(genes: np.ndarray) -> float
```

Population diversity in ``[0, 1]`` for a ``(population, genes)`` matrix.

The default is the mean positional mismatch (normalised Hamming
distance) against up to ~20 reference rows, which keeps the cost
linear in the population size.

#### `Representation.genome_key`

```python
genome_key(genes: np.ndarray) -> Hashable
```

Hashable identity of a genome, used by duplicate elimination.

Two genomes are duplicates when their keys are equal. The default
compares the exact values (shape and bytes for numeric arrays, the
element values for object arrays). Override it to treat equivalent
encodings as equal, e.g. a tour and its rotation, or real genes within
a tolerance (by rounding).

#### `Representation.describe`

```python
describe() -> Dict[str, Any]
```

Return a JSON-friendly description used to validate checkpoints.

#### `Representation.check_operator_config`

```python
check_operator_config(
    crossover: CrossoverMethod,
    crossover_params: Mapping[str, Any],
    mutation: MutationMethod,
    mutation_params: Mapping[str, Any],
) -> None
```

Fail fast if an operator or one of its parameters is unusable.

**Raises**

- `ConfigurationError`: If a method is unsupported, a parameter name is unknown for the method, or a parameter value is out of range.

### class `RealRepresentation`

*Defined in `ga_engine.representations.real`.*

```python
RealRepresentation(dimensions: int, bounds: Bounds = (-1.0, 1.0))
```

Bounded real-valued vector.

Crossover: single-point, two-point, uniform, SBX (default) and BLX-alpha.
Mutation: Gaussian (default) and polynomial.

Operator parameters (passed through the engine's ``crossover_params`` /
``mutation_params``): ``eta`` (SBX distribution index, default 20),
``probability`` (per-gene exchange probability for SBX and uniform
crossover, default 0.5), ``alpha`` (BLX-alpha expansion, default 0.5) and
``eta_m`` (polynomial mutation index, default 20).

**Args**

- `dimensions`: Number of genes.
- `bounds`: Either one finite ``(lower, upper)`` pair shared by every gene (e.g. ``(-5.0, 5.0)``), or a sequence of ``dimensions`` such pairs (e.g. ``[(0, 1), (-10, 10), (100, 500)]``). Each needs ``lower < upper``.

**Attributes**

- `lower_bounds`: Per-gene lower bounds (array of length ``dimensions``).
- `upper_bounds`: Per-gene upper bounds.

**Raises**

- `ConfigurationError`: On invalid ``dimensions`` or ``bounds``.

#### `RealRepresentation.describe`

```python
describe() -> Dict[str, Any]
```

Describe type, dimensions and bounds (a pair, or one pair per gene).

#### `RealRepresentation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Draw a genome uniformly from the bounds.

#### `RealRepresentation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Clip to the bounds; NaN becomes the midpoint, ±inf the nearest bound.

#### `RealRepresentation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Return whether the genome is 1-D, right-sized, finite and within bounds.

#### `RealRepresentation.absolute_sigma`

```python
absolute_sigma(fraction: float) -> Any
```

Scale a relative Gaussian step by each gene's range (returns an array).

#### `RealRepresentation.diversity`

```python
diversity(genes: np.ndarray) -> float
```

Mean per-gene standard deviation relative to the gene range.

#### `RealRepresentation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Recombine two parents.

Single-point and two-point crossover *exchange* gene segments (the
textbook operators); they do not blend values.

**Raises**

- `ConfigurationError`: For an unsupported method or invalid parameter.

#### `RealRepresentation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Mutate a copy of ``individual``.

**Keyword Args**

- `mutation_prob`: Per-gene mutation probability (default ``1/dimensions``).
- `sigma`: Absolute Gaussian standard deviation, a number or one value per gene (default 10 % of each gene's range).
- `eta_m`: Polynomial-mutation distribution index (default 20).

**Raises**

- `ConfigurationError`: For an unsupported method or invalid parameter.

### class `IntegerRepresentation`

*Defined in `ga_engine.representations.integer`.*

```python
IntegerRepresentation(dimensions: int, bounds: Bounds = (0, 1))
```

Vector of bounded integers (both bounds inclusive).

Typical uses: tree depth, number of layers, discrete settings. Genes are
independent; each may have its own range.

Crossover: single-point, two-point and uniform (default uniform).
Mutation: random reset (default) and creep.

Operator parameters: ``probability`` for uniform crossover (default 0.5)
and ``max_step`` for creep mutation (default 1; the step is drawn uniformly
from ``1 .. max_step`` and its sign at random).

**Args**

- `dimensions`: Number of genes.
- `bounds`: One inclusive ``(low, high)`` pair of integers shared by every gene, e.g. ``(1, 10)``, or ``dimensions`` such pairs, e.g. ``[(1, 10), (0, 3), (50, 500)]``. Each needs ``low < high``.

**Attributes**

- `lower_bounds`: Per-gene inclusive lower bounds (``int64`` array).
- `upper_bounds`: Per-gene inclusive upper bounds.

**Raises**

- `ConfigurationError`: On invalid ``dimensions`` or ``bounds`` (including non-integer bounds).

#### `IntegerRepresentation.describe`

```python
describe() -> Dict[str, Any]
```

Describe type, dimensions and bounds (a pair, or one pair per gene).

#### `IntegerRepresentation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Draw each gene uniformly from its inclusive range.

#### `IntegerRepresentation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Round to the nearest integer and clip into range; NaN becomes the lower bound.

#### `IntegerRepresentation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Return whether the genome is a 1-D integer array of the right size within bounds.

#### `IntegerRepresentation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Recombine two parents by exchanging genes.

**Raises**

- `ConfigurationError`: For an unsupported method or invalid parameter.

#### `IntegerRepresentation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Mutate a copy of ``individual``.

**Keyword Args**

- `mutation_prob`: Per-gene mutation probability (default ``1/dimensions``).
- `max_step`: Largest creep step (default 1, must be >= 1).

**Raises**

- `ConfigurationError`: For an unsupported method or invalid parameter.

### class `BinaryRepresentation`

*Defined in `ga_engine.representations.binary`.*

```python
BinaryRepresentation(dimensions: int)
```

Fixed-length vector of bits stored as ``int8``.

Crossover: single-point, two-point and uniform (default single-point).
Mutation: bit-flip (default).

Operator parameters: ``probability`` for uniform crossover (default 0.5).

**Args**

- `dimensions`: Number of bits.

**Raises**

- `ConfigurationError`: If ``dimensions`` is not a positive integer.

#### `BinaryRepresentation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Draw each bit uniformly at random.

#### `BinaryRepresentation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Recombine two parents.

**Raises**

- `ConfigurationError`: For an unsupported method or invalid parameter.

#### `BinaryRepresentation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Flip each bit with probability ``mutation_prob`` (default ``1/dimensions``).

**Raises**

- `ConfigurationError`: For an unsupported method or invalid probability.

#### `BinaryRepresentation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Round to the nearest bit; NaN becomes 0.

#### `BinaryRepresentation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Return whether the genome is 1-D, right-sized and contains only 0/1.

### class `PermutationRepresentation`

*Defined in `ga_engine.representations.permutation`.*

```python
PermutationRepresentation(dimensions: int)
```

A permutation of ``0 .. dimensions-1`` stored as ``int64``.

Crossover: order crossover (OX, default) and partially mapped crossover
(PMX). Mutation: swap (default), scramble and inversion.

**Args**

- `dimensions`: Permutation length.

**Raises**

- `ConfigurationError`: If ``dimensions`` is not a positive integer.

#### `PermutationRepresentation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Return a uniformly random permutation.

#### `PermutationRepresentation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Recombine two permutations; children are always valid permutations.

**Raises**

- `ConfigurationError`: For an unsupported method.

#### `PermutationRepresentation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Apply swap, scramble or inversion to a copy of ``individual``.

The permutation operators act on the whole genome, so the per-gene
``mutation_prob`` keyword is accepted and ignored.

**Raises**

- `ConfigurationError`: For an unsupported method.

#### `PermutationRepresentation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Replace duplicates and out-of-range values with the missing values.

**Raises**

- `ConfigurationError`: If the genome has the wrong length.

#### `PermutationRepresentation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Return whether the genome is an integer permutation of ``0..n-1``.

Integer-valued floats are rejected here; `repair` normalises them.

### class `MixedRepresentation`

*Defined in `ga_engine.representations.mixed`.*

```python
MixedRepresentation(genes: Union[Sequence[GeneSpec], Mapping[str, GeneSpec]]) -> None
```

A genome of real, integer and categorical genes.

**Args**

- `genes`: A sequence of gene specs, or a mapping ``name -> spec`` (then `decode` returns a dict in that order).

Example:

```python
MixedRepresentation({
    "learning_rate": RealGene(1e-4, 1e-1),
    "layers": IntegerGene(1, 8),
    "activation": CategoricalGene(["relu", "tanh", "gelu"]),
})
```

Crossover and mutation methods are those of `RealRepresentation`
(SBX by default, Gaussian mutation by default), adapted per gene kind as
described in the module documentation.

**Attributes**

- `specs`: The gene specs, in genome order.
- `names`: Gene names, or ``None`` for an unnamed sequence.

**Raises**

- `ConfigurationError`: If there are no genes or a spec is invalid.

#### `MixedRepresentation.decode`

```python
decode(genes: np.ndarray) -> Union[List[Any], Dict[str, Any]]
```

Convert a genome to the user's values: floats, ints and choices.

**Returns**

- A dict keyed by gene name when the genes are named, else a list.

#### `MixedRepresentation.encode`

```python
encode(values: Union[Sequence[Any], Mapping[str, Any]]) -> np.ndarray
```

Convert user values (as `decode` returns them) to a genome.

**Raises**

- `ConfigurationError`: If a value is missing, out of range or not one of the gene's choices.

#### `MixedRepresentation.describe`

```python
describe() -> Dict[str, Any]
```

Describe every gene, so checkpoints detect a changed genome layout.

``bounds`` holds one ``[name, kind, ...]`` entry per gene (name ``None``
for unnamed genes); checkpoints compare it exactly.

#### `MixedRepresentation.random_individual`

```python
random_individual(rng: np.random.Generator) -> np.ndarray
```

Draw every gene uniformly (discrete genes: every value equally likely).

#### `MixedRepresentation.repair`

```python
repair(individual: np.ndarray) -> np.ndarray
```

Clip into range and round discrete genes (NaN becomes the midpoint).

#### `MixedRepresentation.validate`

```python
validate(individual: np.ndarray) -> bool
```

Whether every gene is in range and every discrete gene whole.

#### `MixedRepresentation.crossover`

```python
crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: CrossoverMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]
```

Recombine as `RealRepresentation`; categorical genes are never blended.

#### `MixedRepresentation.mutate`

```python
mutate(
    individual: np.ndarray,
    method: MutationMethod,
    rng: np.random.Generator,
    **kwargs: Any,
) -> np.ndarray
```

Mutate as `RealRepresentation`, then fix up the discrete genes.

An integer gene the operator moved, but not far enough to change its
rounded value, takes one step in the direction of the move. A
categorical gene the operator touched is reset to a different choice.

### class `RealGene`

*Defined in `ga_engine.representations.mixed`.*

```python
RealGene(low: float, high: float) -> None
```

A continuous gene in ``[low, high]`` (finite, ``low < high``).

### class `IntegerGene`

*Defined in `ga_engine.representations.mixed`.*

```python
IntegerGene(low: int, high: int) -> None
```

A whole-number gene in ``[low, high]`` (both included, ``low <= high``).

### class `CategoricalGene`

*Defined in `ga_engine.representations.mixed`.*

```python
CategoricalGene(choices: Sequence[Any]) -> None
```

One of ``choices`` (at least one; any values, compared by position).

## Results and data

### class `RunResult`

*Defined in `ga_engine.models`.*

```python
RunResult(
    best_individual: Individual,
    best_fitness: Fitness,
    generation: int,
    elapsed_seconds: float,
    converged: bool,
    stop_reason: str,
    stats: Dict[str, List[Any]],
    pareto_front: Optional[List[Individual]] = None,
    evaluations: int = 0,
    evaluation_failures: int = 0,
    island_stats: Optional[List[Dict[str, List[Any]]]] = None,
) -> None
```

Structured result returned by ``run()``.

**Attributes**

- `best_individual`: Best solution found (a representative of the Pareto front in multi-objective mode).
- `best_fitness`: Fitness of ``best_individual``.
- `generation`: Generation counter when the run stopped.
- `elapsed_seconds`: Wall-clock duration of the ``run()`` call.
- `converged`: ``True`` if a target or stagnation criterion stopped the run.
- `stop_reason`: ``"max_generations"``, ``"target_fitness"`` or ``"stagnation"``.
- `stats`: Per-generation statistics (see `statistics`).
- `pareto_front`: Non-dominated set (multi-objective only, else ``None``).
- `evaluations`: Cumulative number of fitness evaluations performed.
- `evaluation_failures`: How many of those evaluations failed.
- `island_stats`: Per-island statistics (island model only, else ``None``).

### class `Individual`

*Defined in `ga_engine.models`.*

```python
Individual(
    genes: np.ndarray,
    fitness: Fitness,
    age: int = 0,
    crowding_distance: float = 0.0,
    constraint_violation: float = 0.0,
    rank: int = 0,
) -> None
```

A candidate solution together with its evaluated metadata.

The class is deliberately mutable: ``age``, ``rank`` and
``crowding_distance`` are evolutionary bookkeeping rather than value-object
fields. Equality is identity-based (``eq=False``) because comparing NumPy
arrays with ``==`` is ambiguous.

**Attributes**

- `genes`: One-dimensional genome array.
- `fitness`: Scalar, or tuple of objective values (all minimised).
- `age`: Generations the individual has survived (0 for a newborn).
- `crowding_distance`: NSGA-II crowding distance (multi-objective only).
- `constraint_violation`: Aggregate violation; ``0.0`` means feasible.
- `rank`: NSGA-II non-domination rank, 0 being the best front.

**Properties**

- `is_feasible`: Whether the individual satisfies every constraint.

#### `Individual.clone`

```python
clone() -> 'Individual'
```

Return an independent copy (genes are copied, fitness is immutable).

### enum `StopReason`

*Defined in `ga_engine.termination`.*

Why a run ended. Members compare equal to their string values.

| Member | Value |
| --- | --- |
| `TARGET_FITNESS` | `'target_fitness'` |
| `STAGNATION` | `'stagnation'` |
| `MAX_GENERATIONS` | `'max_generations'` |
| `CALLBACK` | `'callback'` |

## Choices

### enum `SelectionMethod`

*Defined in `ga_engine.enums`.*

Parent-selection strategy.

| Member | Value |
| --- | --- |
| `TOURNAMENT` | `'tournament'` |
| `ROULETTE` | `'roulette'` |
| `RANK` | `'rank'` |
| `SUS` | `'sus'` |

### enum `CrossoverMethod`

*Defined in `ga_engine.enums`.*

Recombination operator. Availability depends on the representation.

| Member | Value |
| --- | --- |
| `SINGLE_POINT` | `'single_point'` |
| `TWO_POINT` | `'two_point'` |
| `UNIFORM` | `'uniform'` |
| `SBX` | `'sbx'` |
| `BLX_ALPHA` | `'blx_alpha'` |
| `ORDER` | `'order'` |
| `PMX` | `'pmx'` |

### enum `MutationMethod`

*Defined in `ga_engine.enums`.*

Mutation operator. Availability depends on the representation.

| Member | Value |
| --- | --- |
| `GAUSSIAN` | `'gaussian'` |
| `POLYNOMIAL` | `'polynomial'` |
| `BIT_FLIP` | `'bit_flip'` |
| `SWAP` | `'swap'` |
| `SCRAMBLE` | `'scramble'` |
| `INVERSION` | `'inversion'` |
| `RANDOM_RESET` | `'random_reset'` |
| `CREEP` | `'creep'` |

### enum `ReplacementMethod`

*Defined in `ga_engine.enums`.*

Survivor-selection scheme for single-objective problems.

| Member | Value |
| --- | --- |
| `GENERATIONAL` | `'generational'` |
| `STEADY_STATE` | `'steady_state'` |

### enum `MultiObjectiveAlgorithm`

*Defined in `ga_engine.enums`.*

Survival scheme of multi-objective runs.

``NSGA2`` keeps the last admitted front's most isolated members by crowding
distance; best for two or three objectives. ``NSGA3`` niches the last front
on evenly spread reference directions, which keeps a well-spread front with
four or more objectives.

| Member | Value |
| --- | --- |
| `NSGA2` | `'nsga2'` |
| `NSGA3` | `'nsga3'` |

### enum `EvaluationErrorPolicy`

*Defined in `ga_engine.enums`.*

What to do when the user's fitness/constraint function raises.

``PENALIZE`` assigns the individual an infinitely bad fitness, logs a
summary warning and counts the failure (visible in the run statistics).
``RAISE`` aborts immediately with `EvaluationError`.

| Member | Value |
| --- | --- |
| `PENALIZE` | `'penalize'` |
| `RAISE` | `'raise'` |

## Errors

### exception `GAEngineError`

*Defined in `ga_engine.errors`.*

```python
GAEngineError()
```

Base class for all errors raised deliberately by ``ga_engine``.

### exception `ConfigurationError`

*Defined in `ga_engine.errors`.*

```python
ConfigurationError()
```

An argument or combination of arguments is invalid.

Raised at construction time wherever possible (fail fast) rather than in
the middle of a run.

### exception `EvaluationError`

*Defined in `ga_engine.errors`.*

```python
EvaluationError()
```

User-supplied fitness or constraint code failed or broke its contract.

Raised when the evaluation error policy is ``RAISE``, when a multi-objective
function returns an inconsistent number of objectives, or when every
evaluation of the first batch fails so the objective count is unknowable.

### exception `CheckpointError`

*Defined in `ga_engine.errors`.*

```python
CheckpointError()
```

A checkpoint file is corrupt, unsupported, or incompatible with the engine.

## Utilities

### `enable_console_logging`

```python
enable_console_logging(
    level: int = 20,
    stream: Optional[TextIO] = None,
) -> logging.Handler
```

Attach (at most) one console handler to the ``ga_engine`` logger.

Calling this repeatedly reuses the existing handler and only updates the
level, so it is safe to call from many engine instances and threads.

**Args**

- `level`: Logging level for the package logger and the handler.
- `stream`: Destination stream; defaults to ``sys.stderr``. Ignored when a handler is already installed.

**Returns**

- The installed console handler.

## Test problems

Importable from `ga_engine.benchmarks`. All are minimisation problems and are picklable.

### `sphere`

```python
sphere(x: np.ndarray) -> Any
```

Sphere function; minimum 0 at the origin.

Returns a float for one genome, an array of ``count`` values for a matrix.

### `rastrigin`

```python
rastrigin(x: np.ndarray) -> Any
```

Rastrigin function (highly multimodal); minimum 0 at the origin, usually in [-5.12, 5.12].

Returns a float for one genome, an array of ``count`` values for a matrix.

### `rosenbrock`

```python
rosenbrock(x: np.ndarray) -> Any
```

Rosenbrock valley; minimum 0 at (1, ..., 1). Needs at least two dimensions.

Returns a float for one genome, an array of ``count`` values for a matrix.

### `ackley`

```python
ackley(x: np.ndarray) -> Any
```

Ackley function; minimum 0 at the origin.

Returns a float for one genome, an array of ``count`` values for a matrix.

### `zdt1`

```python
zdt1(x: np.ndarray) -> Any
```

ZDT1 two-objective problem on ``[0, 1]^n`` (n >= 2).

The true Pareto front is ``f2 = 1 - sqrt(f1)`` for ``f1`` in ``[0, 1]``.

Returns a ``(f1, f2)`` tuple for one genome, a ``(count, 2)`` array for a matrix.

### `zdt1_pareto_front`

```python
zdt1_pareto_front(points: int = 100) -> np.ndarray
```

Sample the true ZDT1 Pareto front at ``points`` evenly spaced ``f1`` values.

**Returns**

- A ``(points, 2)`` array, usable as the reference front of `igd`.

### `dtlz2`

```python
dtlz2(x: np.ndarray, objectives: int = 3) -> Any
```

DTLZ2 scalable many-objective problem on ``[0, 1]^n`` (n >= objectives).

The first ``objectives - 1`` genes place a solution on the front; the rest
(ideally all 0.5) measure its distance from it. The true Pareto front is
the part of the unit sphere ``sum(f_i^2) = 1`` with all ``f_i >= 0``. Use
``functools.partial(dtlz2, objectives=5)`` for another objective count
(``partial`` objects of module-level functions stay picklable).

Returns a tuple of ``objectives`` values for one genome, a
``(count, objectives)`` array for a matrix.

### `dtlz2_pareto_front`

```python
dtlz2_pareto_front(objectives: int = 3, partitions: int = 12) -> np.ndarray
```

Evenly spread points of the true DTLZ2 front (the positive unit-sphere orthant).

Das-Dennis directions with ``partitions`` divisions, scaled to unit length:
91 points for 3 objectives and 12 partitions.

**Returns**

- A ``(points, objectives)`` array, usable as the reference front of `igd`.

### `onemax`

```python
onemax(bits: np.ndarray) -> Any
```

Number of zero bits; minimum 0 for the all-ones string.

Returns a float for one genome, an array of ``count`` values for a matrix.

### class `KnapsackProblem`

*Defined in `ga_engine.benchmarks`.*

```python
KnapsackProblem(values: np.ndarray, weights: np.ndarray, capacity: float) -> None
```

0/1 knapsack posed as constrained minimisation.

``objective`` is the negated total value; ``constraint`` is the amount by
which the total weight exceeds the capacity (0 when feasible).

#### `KnapsackProblem.random`

```python
random(n_items: int, seed: int = 0, capacity_ratio: float = 0.4) -> 'KnapsackProblem'
```

Create a random instance whose capacity is a fraction of the total weight.

#### `KnapsackProblem.objective`

```python
objective(bits: np.ndarray) -> Any
```

Negative total value of the selected items (one value per row for a matrix).

#### `KnapsackProblem.constraint`

```python
constraint(bits: np.ndarray) -> Any
```

Overweight of the selection, 0 if it fits (one value per row for a matrix).

### class `TspProblem`

*Defined in `ga_engine.benchmarks`.*

```python
TspProblem(coordinates: np.ndarray) -> None
```

Euclidean travelling-salesman problem; a genome is a tour (permutation).

#### `TspProblem.random`

```python
random(n_cities: int, seed: int = 0) -> 'TspProblem'
```

Create ``n_cities`` uniformly random points in the unit square.

## Quality metrics

Importable from `ga_engine.metrics`. Indicators for multi-objective results (minimisation).

### `hypervolume`

```python
hypervolume(front: Any, reference_point: Sequence[float]) -> float
```

Exact hypervolume dominated by ``front`` and bounded by ``reference_point``.

Points that do not strictly dominate the reference point contribute
nothing; dominated and duplicate points are harmless. The computation is
exact (sweep in two dimensions, recursive slicing above), which is fast for
the front sizes a genetic algorithm produces with two to four objectives.

**Args**

- `front`: The solutions (see the module docstring for accepted forms).
- `reference_point`: One upper bound per objective, usually slightly worse than the worst value of interest (e.g. ``(1.1, 1.1)`` for ZDT1).

**Returns**

- The hypervolume (``0.0`` for an empty front).

**Raises**

- `ConfigurationError`: If the reference point does not have one finite value per objective.

### `igd`

```python
igd(front: Any, reference_front: Any) -> float
```

Inverted generational distance of ``front`` to a known ``reference_front``.

**Returns**

- Mean distance from each reference point to its nearest found point (smaller is better; 0 means the reference front is fully covered).

**Raises**

- `ConfigurationError`: If a front is empty or the objective counts differ.

### `gd`

```python
gd(front: Any, reference_front: Any) -> float
```

Generational distance of ``front`` to a known ``reference_front``.

**Returns**

- Mean distance from each found point to its nearest reference point (smaller is better; 0 means every found point lies on the reference front).

**Raises**

- `ConfigurationError`: If a front is empty or the objective counts differ.

### `objective_matrix`

```python
objective_matrix(front: Any) -> np.ndarray
```

Convert a front (array, individuals or a ``RunResult``) to an ``(n, m)`` float array.

**Raises**

- `ConfigurationError`: If the result has no Pareto front, or the values do not form a two-dimensional numeric array.

## Recommended settings

Importable from `ga_engine.presets`. Starting settings derived from the problem description.

### `recommend_settings`

```python
recommend_settings(
    representation: Representation,
    *,
    objectives: int = 1,
    evaluations: Optional[int] = None,
    seed: Optional[int] = None,
) -> Preset
```

Recommend engine and run settings for a problem.

**Args**

- `representation`: The genome the problem uses.
- `objectives`: Number of objectives the fitness function returns (1 for a single number).
- `evaluations`: Total evaluation budget; when given, ``max_generations`` is derived from it.
- `seed`: Optional ``rng_seed`` to include.

**Returns**

- A `Preset`.

**Raises**

- `ConfigurationError`: If ``objectives`` or ``evaluations`` is not a positive integer, or the budget is smaller than one population.

### class `Preset`

*Defined in `ga_engine.presets`.*

```python
Preset(
    engine_kwargs: Dict[str, Any] = <factory>,
    run_kwargs: Dict[str, Any] = <factory>,
    notes: List[str] = <factory>,
) -> None
```

Recommended settings and the reasons for them.

**Attributes**

- `engine_kwargs`: Keyword arguments for ``GeneticAlgorithm`` (everything except ``representation`` and ``fitness_function``).
- `run_kwargs`: Keyword arguments for ``run()`` (``max_generations`` when an evaluation budget was given).
- `notes`: One sentence per decision, for logs or a notebook.

## CSV export

Importable from `ga_engine.export`. Standard library only.

### `stats_to_csv`

```python
stats_to_csv(
    stats: Union[Stats, RunResult],
    destination: Optional[Destination] = None,
) -> Optional[str]
```

Write per-generation statistics as CSV, one row per generation.

**Args**

- `stats`: ``result.stats``, ``ga.stats``, one entry of ``result.island_stats``, or a `RunResult` (its ``stats``).
- `destination`: A file path, an open text file, or ``None``.

**Returns**

- The CSV text when ``destination`` is ``None``, else ``None``.

### `individuals_to_csv`

```python
individuals_to_csv(
    individuals: Union[Sequence[Individual], RunResult],
    destination: Optional[Destination] = None,
) -> Optional[str]
```

Write individuals as CSV: genes, fitness and bookkeeping, one row each.

**Args**

- `individuals`: A list such as ``result.pareto_front`` or ``ga.population``, or a `RunResult` (its Pareto front in multi-objective mode, else its best individual).
- `destination`: A file path, an open text file, or ``None``.

**Returns**

- The CSV text when ``destination`` is ``None``, else ``None``.

**Raises**

- `ValueError`: If the individuals mix scalar and tuple fitness, or have different numbers of genes or objectives.

### `read_stats_csv`

```python
read_stats_csv(
    source: Union[str, 'os.PathLike[str]', TextIO],
) -> Dict[str, List[Optional[float]]]
```

Read a file written by `stats_to_csv` back as columns of floats.

Empty cells become ``None``; expanded columns keep their ``name[i]`` keys.

## Plotting

Importable from `ga_engine.plotting`. Needs matplotlib (`pip install "ga-engine[plot]"`), imported only when a function is called.

### `plot_convergence`

```python
plot_convergence(
    run: Union[RunResult, Stats],
    ax: Optional[Any] = None,
    *,
    log_scale: Optional[bool] = None,
    title: Optional[str] = None,
) -> Any
```

Plot the best and mean fitness of each generation (single-objective).

**Args**

- `run`: A `RunResult`, ``ga.stats`` or one entry of ``result.island_stats``.
- `ax`: Axes to draw into; a new figure is created when ``None``.
- `log_scale`: Logarithmic y axis. ``None`` chooses it when every value is positive and they span more than two orders of magnitude.
- `title`: Optional axes title.

**Returns**

- The matplotlib axes.

**Raises**

- `ValueError`: For multi-objective statistics (use `plot_pareto_front`).

### `plot_pareto_front`

```python
plot_pareto_front(
    front: Front,
    ax: Optional[Any] = None,
    *,
    reference_front: Optional[np.ndarray] = None,
    objective_names: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> Any
```

Plot a Pareto front, optionally over a known true front.

Two objectives give a scatter plot, three a 3-D scatter, four or more a
parallel-coordinates plot (one line per solution, objectives scaled to
[0, 1] by the plotted range).

**Args**

- `front`: A multi-objective `RunResult`, a list of individuals or an ``(n, m)`` array.
- `ax`: Axes to draw into (a 3-D axes for three objectives); created when ``None``.
- `reference_front`: ``(k, m)`` points of the true front, drawn in grey.
- `objective_names`: Axis labels (default ``f1``, ``f2``, ...).
- `title`: Optional axes title.

**Returns**

- The matplotlib axes.

**Raises**

- `ValueError`: If the front has fewer than two objectives or the reference front has a different number of objectives.

## NSGA-III reference directions

Importable from `ga_engine.nsga3`. Used by `MultiObjectiveAlgorithm.NSGA3`; also handy for building evenly spread reference fronts.

### `reference_directions`

```python
reference_directions(objectives: int, partitions: int) -> np.ndarray
```

Das-Dennis reference directions: a uniform lattice on the unit simplex.

**Args**

- `objectives`: Number of objectives ``m`` (>= 2).
- `partitions`: Divisions ``p`` of each axis (>= 1).

**Returns**

- A ``(C(m + p - 1, p), m)`` array whose rows are non-negative and sum to 1, e.g. 91 directions for ``m = 3, p = 12``.

**Raises**

- `ValueError`: If ``objectives < 2`` or ``partitions < 1``.

### `direction_count`

```python
direction_count(objectives: int, partitions: int) -> int
```

Number of Das-Dennis directions, ``C(m + p - 1, p)``.

### `default_partitions`

```python
default_partitions(objectives: int, population_size: int) -> int
```

Largest number of partitions whose direction count fits the population.

NSGA-III works best with about one reference direction per individual.
At least one partition is used (``m`` directions, the axes).
