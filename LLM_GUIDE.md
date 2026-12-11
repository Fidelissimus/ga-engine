# ga-engine: a briefing for AI assistants

> **For people:** attach this file to your assistant's context and describe your
> optimisation problem. It covers the whole public API, so the assistant needs no
> other documentation.
>
> **For the assistant:** this is a complete and exact description of the public
> API of `ga_engine` 1.1. The tables in [the reference](#7-reference) are checked
> against the code signatures by the test suite, and every Python block here is
> executed with its printed output compared, so the code can be relied on as
> written.

## 1. What the library is

`ga-engine` (import name `ga_engine`) is a genetic-algorithm library for
Python 3.10+, depending only on NumPy (matplotlib is optional, for plots).

A problem is three things:

- a **representation**: what a candidate solution is (a 1-D NumPy array of
  genes) and how to create, recombine, mutate and repair one. Bounds belong to the
  representation;
- an **objective**: `f(genes) -> float` scoring one solution, always
  **minimised**. With `multi_objective=True` it returns a fixed-length sequence
  of two or more floats, all minimised;
- an **engine**: `GeneticAlgorithm(population_size, representation,
  fitness_function, ...)`, whose other settings all have defaults.

`ga.run(max_generations=...)` evolves the population and returns a `RunResult`.
Its key fields are `best_individual.genes`, `best_fitness`, `stop_reason`,
`stats` and, for multi-objective runs, `pareto_front`.

Each generation the engine:
1. selects parents;
2. produces children by crossover, mutation and repair (the representation's
   `repair` keeps every genome inside its bounds or structure);
3. evaluates the children;
4. chooses survivors.

In single-objective runs, survivors are kept by elitist generational or
steady-state replacement. In multi-objective runs they are ranked by
non-dominated sorting, with NSGA-II crowding or NSGA-III reference directions.
One seeded `numpy.random.Generator` drives every random choice, so `rng_seed`
makes a run fully reproducible, including after a checkpoint and resume.

Beyond the core loop the library provides:
- constraints;
- process-parallel or vectorised evaluation;
- an island model;
- checkpoints;
- warm starts;
- a per-generation callback;
- CSV export and plotting;
- quality metrics and benchmark problems;
- a settings recommender.

## 2. Behaviour worth knowing before writing code

These follow from the design. Knowing them avoids most wrong programs.

**Minimisation only.** One comparison rule is shared by selection, elitism,
stagnation detection and adaptation, so there is no direction flag. To maximise
a score, return its negative and negate `best_fitness` when reporting it.

**Operators are enum members with per-genome defaults.** `crossover_method` and
`mutation_method` default to `None`, meaning the representation's own default
(SBX and Gaussian for real genomes, for example). Operator parameters go in
`crossover_params` / `mutation_params`. The mutation rate and Gaussian step are
dedicated arguments (`mutation_prob`, `gene_mutation_prob`, `mutation_sigma`)
because adaptive mutation adjusts them during the run; they are rejected inside
`mutation_params`. An operator that does not suit the genome raises
`ConfigurationError` when the engine is built.

**Two mutation probabilities.** `mutation_prob` is the chance that a child is
mutated at all. `gene_mutation_prob` (default `1/dimensions`) is the chance per
gene once it is. For real, integer and binary genomes `mutation_prob` defaults to
1.0, so every child gets about one changed gene. Lowering it to the textbook 0.1
measurably slows these genomes down.

**Constraints are penalties in single-objective runs.**
- `constraint_function(genes)` returns a violation amount (or several): 0 when
  satisfied, positive when violated.
- Solutions are compared on `fitness + constraint_penalty * violation`.
- The default `constraint_penalty=1.0` is only a weight. For a hard constraint,
  choose a value large enough that no objective gain can outweigh a violation
  (e.g. 1000 when objective differences are in the tens or hundreds).
- Report `result.best_individual.is_feasible`.
- Multi-objective runs use constrained dominance instead, where a feasible
  solution always beats an infeasible one, so no penalty is needed.

**Parallel evaluation uses spawned processes.** With `n_workers > 1` (or
`IslandModel(..., n_workers > 1)`) the objective is pickled into worker processes:
- It must be importable: a module-level function or an instance of a module-level
  class, not a lambda or closure.
- The script's entry point needs `if __name__ == "__main__":`.
- Parallelism only pays when one evaluation costs roughly a millisecond or more.
- For cheap NumPy objectives, `vectorized=True` (the objective receives the whole
  `(count, dimensions)` batch) is the faster route.

**Stopping and multi-objective runs.** `target_fitness` needs a total order, so
it is single-objective only. Multi-objective runs stop on `max_generations`,
`stagnation_generations` (no change in the first front) or the callback.

**Steady-state runs.** A steady-state generation creates only a few children, so
generation counts are not comparable across replacement methods; compare
`result.evaluations`.

**Resuming.** `run(resume=True)` continues the existing population, which must
come from an earlier `run`, `initialize_population(...)` (warm start) or
`load_checkpoint(...)`. A checkpoint only loads into an engine built with the
same genome description, population size and objective mode; anything else
raises `CheckpointError` and leaves the engine unchanged.

**Objective inputs.** `genes` is the individual's own array: read it, don't
modify it. Exceptions raised by the objective are handled by
`evaluation_error_policy`:
- `PENALIZE` (default): the solution gets an infinite fitness and the failure is
  counted in `result.evaluation_failures`.
- `RAISE`: the run stops with `EvaluationError`.

## 3. Choosing a genome and settings

| The variables are | Use |
| --- | --- |
| Continuous values in ranges | `RealRepresentation(n, bounds)` |
| Whole numbers (counts, sizes, ordinal levels) | `IntegerRepresentation(n, bounds)` (inclusive bounds) |
| Independent yes/no choices | `BinaryRepresentation(n)` |
| An ordering of `n` items | `PermutationRepresentation(n)` |
| A mix of continuous, integer and categorical settings | `MixedRepresentation({...})` with `RealGene`, `IntegerGene`, `CategoricalGene` |
| A structure none of these keeps valid (subsets of fixed size, trees, graphs) | A `Representation` subclass ([recipe R10](#r10-a-custom-genome-k-distinct-items-out-of-n)) |

For starting settings, `recommend_settings` from `ga_engine.presets` gives
measured values for a genome, objective count and evaluation budget (recipe R11).
Otherwise start from the defaults with a population of 50-100 for about ten
variables and adjust:

| Situation | Adjustment |
| --- | --- |
| Converges early to a poor solution | Larger population, `restart_on_stagnation`, or an `IslandModel` with differently configured islands |
| Improves steadily but slowly | Smaller population, more generations, `adaptive_mutation=True` |
| Real genome, close to the optimum but noisy | `adaptive_mutation=True`, smaller `mutation_sigma`, larger SBX `eta` |
| Ordinal integer settings | `MutationMethod.CREEP` with `mutation_params={"max_step": k}`; keep `RANDOM_RESET` for unordered categories |
| Routing or tour permutations | `MutationMethod.INVERSION`; keep `mutation_prob` near its default 0.4 (1.0 is worse for permutations) |
| Three objectives | NSGA-II works; NSGA-III usually spreads better |
| Four or more objectives | `multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3`, population at least the number of reference directions |
| Multi-objective or discrete steady-state run collapsing onto copies | `eliminate_duplicates=True` |
| Expensive objective | `n_workers`, plus `target_fitness` or `stagnation_generations` to stop early |
| Objective is NumPy arithmetic | `vectorized=True` |
| Good solutions already known | `initialize_population(initial_genomes=[...])`, then `run(resume=True)` |

A GA is stochastic: for an important result, run several seeds (or an island
model) and report the best and the spread.

## 4. Imports

```python
from ga_engine import (
    GeneticAlgorithm, IslandModel, GAConfig,
    RealRepresentation, IntegerRepresentation, BinaryRepresentation,
    PermutationRepresentation, MixedRepresentation, RealGene, IntegerGene, CategoricalGene,
    Representation,
    Individual, RunResult, StopReason,
    SelectionMethod, CrossoverMethod, MutationMethod, ReplacementMethod,
    MultiObjectiveAlgorithm, EvaluationErrorPolicy,
    GAEngineError, ConfigurationError, EvaluationError, CheckpointError,
    enable_console_logging,
)
from ga_engine.benchmarks import (
    sphere, rastrigin, rosenbrock, ackley, zdt1, dtlz2, onemax, KnapsackProblem, TspProblem,
)
from ga_engine.presets import recommend_settings
from ga_engine.metrics import hypervolume, igd, gd
from ga_engine.export import stats_to_csv, individuals_to_csv

print(GeneticAlgorithm.__name__)
```

```output
GeneticAlgorithm
```

`ga_engine.plotting` (`plot_convergence`, `plot_pareto_front`) imports
matplotlib when a function is called; import it only where matplotlib is
installed.

## 5. Recipes

Each recipe is a complete program. Adapt the closest one.

### R1. Continuous variables

```python
import numpy as np
from ga_engine import GeneticAlgorithm, RealRepresentation


def objective(x: np.ndarray) -> float:
    return float(np.sum((x - 1.5) ** 2))           # minimum 0 at x = 1.5


ga = GeneticAlgorithm(
    population_size=50,
    representation=RealRepresentation(dimensions=4, bounds=(-5.0, 5.0)),
    fitness_function=objective,
    rng_seed=1,
)
result = ga.run(max_generations=100)
print(round(result.best_fitness, 3) < 0.05)
```

```output
True
```

### R2. Different ranges per variable

```python
import numpy as np
from ga_engine import GeneticAlgorithm, RealRepresentation

# learning_rate in [1e-4, 1e-1], dropout in [0, 0.8], scale in [10, 1000]
rep = RealRepresentation(dimensions=3, bounds=[(1e-4, 1e-1), (0.0, 0.8), (10.0, 1000.0)])


def objective(p: np.ndarray) -> float:
    lr, dropout, scale = p
    return float((np.log10(lr) + 2.5) ** 2 + (dropout - 0.3) ** 2 + ((scale - 400) / 1000) ** 2)


result = GeneticAlgorithm(60, rep, objective, rng_seed=2).run(max_generations=120)
lr, dropout, scale = result.best_individual.genes
print(1e-4 <= lr <= 1e-1, 0.0 <= dropout <= 0.8, 10 <= scale <= 1000)
```

```output
True True True
```

### R3. Integer variables

```python
import numpy as np
from ga_engine import GeneticAlgorithm, IntegerRepresentation, MutationMethod


def cost(settings: np.ndarray) -> float:
    depth, width = settings
    return float((depth - 7) ** 2 + (width - 40) ** 2)


ga = GeneticAlgorithm(
    population_size=30,
    representation=IntegerRepresentation(dimensions=2, bounds=[(1, 20), (8, 128)]),
    fitness_function=cost,
    mutation_method=MutationMethod.CREEP,     # small steps suit ordinal values
    mutation_params={"max_step": 6},
    mutation_prob=0.5,
    rng_seed=3,
)
result = ga.run(max_generations=100, target_fitness=0.0)
print(result.stop_reason, result.best_individual.genes.tolist())
```

```output
target_fitness [7, 40]
```

### R4. Mixed real, integer and categorical settings

The genome is numeric internally; `decode` turns it into your values (a dict
when the genes are named) and `encode` does the reverse.

```python
import numpy as np
from ga_engine import CategoricalGene, GeneticAlgorithm, IntegerGene, MixedRepresentation, RealGene

rep = MixedRepresentation({
    "learning_rate": RealGene(1e-4, 1e-1),
    "layers": IntegerGene(1, 8),
    "activation": CategoricalGene(["relu", "tanh", "gelu"]),
})
activation_cost = {"relu": 0.3, "tanh": 0.5, "gelu": 0.0}


def loss(genes: np.ndarray) -> float:
    p = rep.decode(genes)        # {"learning_rate": float, "layers": int, "activation": str}
    return float((np.log10(p["learning_rate"]) + 2) ** 2 + (p["layers"] - 4) ** 2
                 + activation_cost[p["activation"]])


result = GeneticAlgorithm(40, rep, loss, rng_seed=1).run(max_generations=60)
best = rep.decode(result.best_individual.genes)
print(best["layers"], best["activation"], round(best["learning_rate"], 2))
```

```output
4 gelu 0.01
```

### R5. Yes/no choices under a constraint

```python
import numpy as np
from ga_engine import BinaryRepresentation, GeneticAlgorithm

values = np.array([60, 100, 120, 80, 30, 70, 90, 50], dtype=float)
weights = np.array([10, 20, 30, 25, 5, 15, 22, 12], dtype=float)
capacity = 70.0


def neg_value(bits):                    # maximise value = minimise its negative
    return -float(values @ bits)


def overweight(bits):                   # 0 when satisfied, positive when violated
    return max(0.0, float(weights @ bits) - capacity)


ga = GeneticAlgorithm(
    population_size=40,
    representation=BinaryRepresentation(dimensions=len(values)),
    fitness_function=neg_value,
    constraint_function=overweight,
    constraint_penalty=1000.0,          # a violation must never pay off
    rng_seed=1,
)
result = ga.run(max_generations=80)
print(result.best_individual.is_feasible, -result.best_fitness)
```

```output
True 330.0
```

The optimum here is 330; these settings found it for 15 of 20 seeds, and the
other seeds returned feasible, slightly worse selections.

### R6. Orderings: permutations

A callable class carries its data and stays picklable for parallel runs.

```python
import numpy as np
from ga_engine import GeneticAlgorithm, PermutationRepresentation


class TourLength:
    def __init__(self, points):
        self.points = points

    def __call__(self, tour: np.ndarray) -> float:
        ordered = self.points[tour]
        return float(np.sum(np.linalg.norm(ordered - np.roll(ordered, -1, axis=0), axis=1)))


points = np.random.default_rng(0).random((12, 2))
ga = GeneticAlgorithm(60, PermutationRepresentation(12), TourLength(points), mutation_prob=0.3, rng_seed=5)
result = ga.run(max_generations=100)
print(sorted(result.best_individual.genes.tolist()) == list(range(12)))   # a valid permutation
```

```output
True
```

### R7. Several objectives

```python
from ga_engine import GeneticAlgorithm, RealRepresentation


def two_objectives(x):                  # both minimised
    return float(x[0] ** 2 + x[1] ** 2), float((x[0] - 2) ** 2 + (x[1] - 2) ** 2)


ga = GeneticAlgorithm(
    population_size=60,
    representation=RealRepresentation(2, bounds=(-4.0, 4.0)),
    fitness_function=two_objectives,
    multi_objective=True,
    rng_seed=6,
)
result = ga.run(max_generations=50)
for individual in sorted(result.pareto_front, key=lambda ind: ind.fitness[0])[:2]:
    print(len(individual.fitness))      # fitness is a tuple, one value per objective
```

```output
2
2
```

With four or more objectives, switch the survival scheme to NSGA-III; nothing
else changes:

```python
import functools

from ga_engine import GeneticAlgorithm, MultiObjectiveAlgorithm, RealRepresentation
from ga_engine.benchmarks import dtlz2

ga = GeneticAlgorithm(
    100,
    RealRepresentation(9, (0.0, 1.0)),
    functools.partial(dtlz2, objectives=5),
    multi_objective=True,
    multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3,
    rng_seed=1,
)
result = ga.run(max_generations=20)
print(len(result.pareto_front[0].fitness))
```

```output
5
```

### R8. Expensive objective: parallel evaluation

```python
from ga_engine import GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import rastrigin     # module-level, so picklable

if __name__ == "__main__":                     # required with worker processes
    with GeneticAlgorithm(
        40, RealRepresentation(5, (-5.12, 5.12)), rastrigin, n_workers=2, rng_seed=1
    ) as ga:                                   # the context manager closes the pool
        result = ga.run(max_generations=5)
    print(result.evaluations)
```

```output
240
```

### R9. Island model

Islands may differ in any setting except the genome and objective mode; the
best individuals migrate around a ring.

```python
from ga_engine import GeneticAlgorithm, IslandModel, RealRepresentation, SelectionMethod
from ga_engine.benchmarks import rastrigin


def island(seed, **options):
    return GeneticAlgorithm(
        30, RealRepresentation(5, (-5.12, 5.12)), rastrigin, rng_seed=seed, **options
    )


islands = [island(1), island(2, selection_method=SelectionMethod.RANK), island(3)]
with IslandModel(islands, migration_interval=10, migration_size=2) as model:
    result = model.run(max_generations=30)
print(result.generation, len(result.island_stats))
```

```output
30 3
```

### R10. A custom genome (k distinct items out of n)

Subclass `Representation`, set `GENOME_DTYPE`, and implement
`random_individual`, `validate`, `repair`, `crossover` and `mutate`. The engine
calls `repair` on any genome `validate` rejects.

```python
import numpy as np
from ga_engine import GeneticAlgorithm, Representation


class SubsetRepresentation(Representation):
    GENOME_DTYPE = np.dtype(np.int64)

    def __init__(self, k: int, n: int):
        super().__init__(dimensions=k)          # dimensions = genome length
        self.n = n

    def random_individual(self, rng):
        return np.sort(rng.choice(self.n, self.dimensions, replace=False))

    def validate(self, genes):
        g = np.asarray(genes)
        return bool(g.ndim == 1 and len(g) == self.dimensions
                    and np.issubdtype(g.dtype, np.integer)
                    and len(set(g.tolist())) == len(g) and g.min() >= 0 and g.max() < self.n)

    def repair(self, genes):
        kept = [int(v) for v in np.asarray(genes).ravel() if 0 <= v < self.n]
        unique = list(dict.fromkeys(kept))[: self.dimensions]
        missing = [i for i in range(self.n) if i not in set(unique)]
        unique += missing[: self.dimensions - len(unique)]
        return np.sort(np.array(unique, dtype=np.int64))

    def crossover(self, parent1, parent2, method, rng, **kwargs):
        pool = np.union1d(parent1, parent2)
        return (np.sort(rng.choice(pool, self.dimensions, replace=False)),
                np.sort(rng.choice(pool, self.dimensions, replace=False)))

    def mutate(self, individual, method, rng, **kwargs):
        mutated = individual.copy()
        outside = np.setdiff1d(np.arange(self.n), mutated)
        if len(outside):
            mutated[rng.integers(self.dimensions)] = rng.choice(outside)
        return np.sort(mutated)


values = np.random.default_rng(0).random(30)
ga = GeneticAlgorithm(40, SubsetRepresentation(5, 30), lambda s: -float(values[s].sum()),
                      mutation_prob=0.5, rng_seed=1)
result = ga.run(max_generations=100)
print(sorted(result.best_individual.genes.tolist()) == sorted(np.argsort(-values)[:5].tolist()))
```

```output
True
```

### R11. Recommended settings

`recommend_settings` returns a `Preset` whose `engine_kwargs` and `run_kwargs`
are passed straight on; `notes` explains each choice.

```python
from ga_engine import GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import rastrigin
from ga_engine.presets import recommend_settings

rep = RealRepresentation(10, bounds=(-5.12, 5.12))
preset = recommend_settings(rep, objectives=1, evaluations=20000, seed=1)
result = GeneticAlgorithm(representation=rep, fitness_function=rastrigin,
                          **preset.engine_kwargs).run(**preset.run_kwargs)
print(result.evaluations <= 20000, isinstance(preset.notes, list))
```

```output
True True
```

### R12. Warm start, budget callback, checkpoint and resume

```python
import tempfile
from pathlib import Path

import numpy as np
from ga_engine import GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import sphere


def build():
    return GeneticAlgorithm(30, RealRepresentation(4, (-5.0, 5.0)), sphere, rng_seed=11)


# Warm start: seed known solutions, then continue with resume=True.
ga = build()
ga.initialize_population(initial_genomes=[np.zeros(4)])


def stop_after_budget(engine):                          # called after every generation
    return engine.evaluations >= 300                    # truthy return => stop_reason "callback"


result = ga.run(max_generations=100, resume=True, on_generation=stop_after_budget)
print(result.stop_reason)

# Checkpoint and resume: the continued run equals an uninterrupted one exactly.
reference = build().run(max_generations=30)
first = build()
first.run(max_generations=10)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "state.json"                  # ".npz" also works
    first.save_checkpoint(path)
    second = build()                                    # configured as when saving
    second.load_checkpoint(path)
resumed = second.run(max_generations=30, resume=True)
print(resumed.best_fitness == reference.best_fitness)
```

```output
callback
True
```

## 6. Answering a user well

- **Pin down the problem first:**
  - what is scored, and whether higher or lower is better;
  - each variable's type and range;
  - the constraints, the number of objectives;
  - how expensive one evaluation is.

  Ask when these are genuinely unclear.
- **Write one complete script:** imports, the objective, the engine, `run`, and
  code that prints the result in the user's terms (undo the sign of a maximised
  score, `decode` a mixed genome, report feasibility under constraints). Set
  `rng_seed`.
- **Keep the defaults** unless the problem gives a reason to change them, and
  state that reason in a sentence. Name the stopping rule and why it fits.
- **Make the objective a module-level function** when parallelism may be added
  later; it costs nothing serially.
- **Report uncertainty honestly.** A GA gives a good solution, not a proof of
  optimality; suggest more seeds or an island model when the result matters.

## 7. Reference

### 7.1 `GeneticAlgorithm(...)`

The first three parameters are required; the rest are optional. The defaults
below are checked against the signature by the test suite.

<!-- params:start -->

| Parameter | Default | Meaning |
| --- | --- | --- |
| `population_size` | required | Number of individuals, integer >= 2 |
| `representation` | required | A `Representation` instance |
| `fitness_function` | required | `f(genes)` -> float, or sequence of floats if multi-objective. Minimised |
| `selection_method` | `SelectionMethod.TOURNAMENT` | `TOURNAMENT`, `ROULETTE`, `RANK`, `SUS` |
| `crossover_method` | `None` | `None` = the genome's default; else a `CrossoverMethod` member |
| `mutation_method` | `None` | `None` = the genome's default; else a `MutationMethod` member |
| `replacement_method` | `ReplacementMethod.GENERATIONAL` | `GENERATIONAL` or `STEADY_STATE` |
| `crossover_prob` | `0.8` | Probability a pair is recombined, in [0, 1] |
| `mutation_prob` | `None` | Probability an offspring is mutated, in [0, 1]. `None` = the genome's default: 1.0 for real/integer/binary (genes then mutate with `gene_mutation_prob`), 0.4 for permutations, 0.1 for custom representations |
| `elitism_count` | `1` | Best parents preserved by generational replacement, 0..population_size |
| `tournament_size` | `3` | Contestants per tournament, >= 1 |
| `rng_seed` | `None` | Integer seed for reproducibility |
| `multi_objective` | `False` | `True` = Pareto optimisation (NSGA-II unless `multi_objective_algorithm` says otherwise); the objective must return >= 2 numbers |
| `n_workers` | `0` | `<= 1` serial; `> 1` that many processes; `-1` all CPUs. Needs a picklable (module-level) objective |
| `adaptive_mutation` | `False` | Adapt mutation intensity with the 1/5 success rule |
| `restart_on_stagnation` | `None` | After N stagnating generations replace the worst ~10 % with random individuals |
| `verbose` | `False` | `True` = console logging at DEBUG level |
| `gene_mutation_prob` | `None` | Per-gene mutation probability; `None` = 1/dimensions |
| `mutation_sigma` | `None` | Gaussian step as a fraction of the gene range; `None` = 0.1 |
| `constraint_function` | `None` | `g(genes)` -> violation (positive = violated) or a sequence of them |
| `constraint_penalty` | `1.0` | Weight of the violation in single-objective comparison; size it so a violation never pays |
| `crossover_params` | `None` | Dict of crossover parameters, e.g. `{"eta": 30.0}` |
| `mutation_params` | `None` | Dict of mutation parameters, e.g. `{"max_step": 5}`; `mutation_prob` and `sigma` have dedicated arguments instead |
| `steady_state_offspring` | `None` | Offspring per generation for `STEADY_STATE`; `None` = max(2, population_size // 10) |
| `adaptation_window` | `10` | Mutation trials needed before an adaptation step |
| `stagnation_tolerance` | `0.0` | Improvements smaller than this do not reset stagnation (single-objective) |
| `evaluation_error_policy` | `EvaluationErrorPolicy.PENALIZE` | `PENALIZE` (failed evaluations get infinite fitness, are counted and logged) or `RAISE` |
| `vectorized` | `False` | `True` = the objective receives a `(count, dimensions)` matrix and returns `count` values (or `(count, objectives)`); same for constraints |
| `multi_objective_algorithm` | `MultiObjectiveAlgorithm.NSGA2` | `NSGA2` (2-3 objectives) or `NSGA3` (reference-direction niching; for 4+ objectives, often better on 3); `NSGA3` needs `multi_objective=True` |
| `reference_partitions` | `None` | NSGA-III lattice divisions per axis (`C(m+p-1, p)` directions); `None` = largest that fits `population_size` |
| `eliminate_duplicates` | `False` | `True` = no exact copies enter the population (random genomes redrawn, duplicate immigrants dropped; in multi-objective / `STEADY_STATE` runs duplicate children are re-mutated). Generational single-objective children are left alone, because there copies are how good parents persist |

<!-- params:end -->

Invalid settings raise `ConfigurationError` from the constructor. The validated
settings are available as `ga.config`, a frozen `GAConfig` dataclass.

### 7.2 `run(...)`

Same arguments on `GeneticAlgorithm` and `IslandModel`.

<!-- run-params:start -->

| Argument | Default | Meaning |
| --- | --- | --- |
| `max_generations` | `500` | Generation budget, >= 0 |
| `stagnation_generations` | `None` | Stop after N generations without improvement (islands: every island) |
| `target_fitness` | `None` | Stop when a feasible solution this good exists; single-objective only |
| `resume` | `False` | Continue the current or loaded population instead of re-initialising |
| `on_generation` | `None` | `f(engine)` (islands: `f(model)`) called after the initial population and after each generation; a truthy return stops the run |

<!-- run-params:end -->

`result.stop_reason` is a `StopReason`: `TARGET_FITNESS`, `STAGNATION`,
`CALLBACK` or `MAX_GENERATIONS`. It compares equal to the strings
`"target_fitness"`, `"stagnation"`, `"callback"` and `"max_generations"`.

### 7.3 `IslandModel(islands, migration_interval=20, migration_size=2, *, n_workers=0)`

- **`islands`:** at least two `GeneticAlgorithm` objects with the same genome
  description and objective mode.
- **Migration:** every `migration_interval` generations (>= 1), each island sends
  its `migration_size` best individuals (1 up to the smallest population size) to
  the next island in a ring.
- **Result:** `run(...)` returns the best solution across islands (for
  multi-objective runs, the merged Pareto front). `result.island_stats` holds each
  island's statistics.
- **Cleanup:** use it as a context manager.

`n_workers > 1` runs up to that many islands at once in worker processes
(`-1` = all CPUs). Then:
- the objective must be picklable;
- every island must have `n_workers <= 1`;
- the script needs the `__main__` guard;
- stopping rules and `on_generation` are applied only at migration points.

With only `max_generations`, the result is identical to running the islands
sequentially.

### 7.4 Genomes and operators

| Class | Constructor | Default crossover / mutation |
| --- | --- | --- |
| `RealRepresentation` | `(dimensions, bounds=(-1.0, 1.0))`; `bounds` is `(low, high)` for all genes or `[(low, high), ...]` one pair per gene | `SBX` / `GAUSSIAN` |
| `IntegerRepresentation` | `(dimensions, bounds=(0, 1))`; inclusive integer bounds, shared or per gene | `UNIFORM` / `RANDOM_RESET` |
| `BinaryRepresentation` | `(dimensions)` | `SINGLE_POINT` / `BIT_FLIP` |
| `PermutationRepresentation` | `(dimensions)`; a permutation of `0 .. n-1` | `ORDER` / `SWAP` |
| `MixedRepresentation` | `(genes)`: a list or `{name: spec}` dict of `RealGene(low, high)`, `IntegerGene(low, high)`, `CategoricalGene(choices)`; `rep.decode(genes)` -> values (a dict if named), `rep.encode(values)` -> genome | `SBX` / `GAUSSIAN` (the real operators, adapted per gene kind) |

| Genome | Crossover | Mutation |
| --- | --- | --- |
| Real, mixed | `SINGLE_POINT`, `TWO_POINT`, `UNIFORM`, `SBX`, `BLX_ALPHA` | `GAUSSIAN`, `POLYNOMIAL` |
| Integer | `SINGLE_POINT`, `TWO_POINT`, `UNIFORM` | `RANDOM_RESET`, `CREEP` |
| Binary | `SINGLE_POINT`, `TWO_POINT`, `UNIFORM` | `BIT_FLIP` |
| Permutation | `ORDER`, `PMX` | `SWAP`, `SCRAMBLE`, `INVERSION` |

| Operator | Parameter | Default | Range |
| --- | --- | --- | --- |
| `SBX` | `eta` | 20 | > 0; larger keeps children closer to their parents |
| `SBX` | `probability` | 0.5 | [0, 1]; chance each gene is crossed |
| `BLX_ALPHA` | `alpha` | 0.5 | >= 0 |
| `UNIFORM` | `probability` | 0.5 | [0, 1] |
| `POLYNOMIAL` | `eta_m` | 20 | > 0 |
| `CREEP` | `max_step` | 1 | >= 1 |

Other enums: `SelectionMethod.TOURNAMENT | ROULETTE | RANK | SUS`;
`ReplacementMethod.GENERATIONAL | STEADY_STATE`;
`MultiObjectiveAlgorithm.NSGA2 | NSGA3`;
`EvaluationErrorPolicy.PENALIZE | RAISE`.

### 7.5 Results

**`RunResult` fields:**
- `best_individual` (an `Individual`) and `best_fitness`;
- `generation` and `elapsed_seconds`;
- `converged` (true for a target or stagnation stop) and `stop_reason`;
- `stats`;
- `pareto_front` (multi-objective runs only, otherwise `None`);
- `evaluations` and `evaluation_failures`;
- `island_stats` (islands only).

**`Individual` fields:** `genes` (array), `fitness` (a float, or a tuple in
multi-objective mode), `age`, `crowding_distance`, `constraint_violation` and
`rank`. It also has the property `is_feasible` and the method `clone()`.

**`result.stats`** is a dict of equal-length lists with one entry per
generation; index 0 is the initial population.
- These describe the *current population*: `generation`, `best_fitness`,
  `worst_fitness`, `mean_fitness`, `median_fitness`, `std_fitness`.
- These track the run's state: `pareto_front_size`, `feasible_count`,
  `mean_constraint_violation`, `diversity`, `mutation_prob`,
  `gene_mutation_prob`, `mutation_success_ratio`.
- `evaluations` and `evaluation_failures` are cumulative.

For the best-so-far curve, use `ga.best_fitness_history`.

**Export** (`ga_engine.export`):
- `stats_to_csv(result, "run.csv")` writes one row per generation; tuple values
  are split into `name[0]`, `name[1]`, and so on.
- `individuals_to_csv(result, "front.csv")` writes the Pareto front, or the best
  individual.
- Without a path, both return the CSV text instead.

**Plots** (`ga_engine.plotting`, needs matplotlib):
- `plot_convergence(result)` draws a single-objective run.
- `plot_pareto_front(result, reference_front=...)` draws two objectives as a
  scatter, three in 3-D, and four or more as parallel coordinates.
- Both take `ax=` and return the matplotlib axes.

**Quality metrics** (`ga_engine.metrics`):
- `hypervolume(front, reference_point)`: larger is better.
- `igd(front, reference_front)` and `gd(front, reference_front)`: smaller is
  better.
- `front` may be a `RunResult`, a list of `Individual` or an `(n, m)` array.

**Benchmark problems** (`ga_engine.benchmarks`):
- `sphere`, `rastrigin`, `rosenbrock`, `ackley`, `onemax`;
- `zdt1` with `zdt1_pareto_front(points=100)`;
- `dtlz2(x, objectives=3)` with `dtlz2_pareto_front`;
- `KnapsackProblem.random(n)` and `TspProblem.random(n)`.

### 7.6 Engine methods and attributes

**Methods:**
- `run(...)` and `step()` (one generation);
- `initialize_population(initial_genomes=None)`;
- `get_best()`, which returns `(genes, fitness)`;
- `get_stats()`;
- `get_pareto_front()` (multi-objective only);
- `save_checkpoint(path)` and `load_checkpoint(path)`, with a `.json` or `.npz`
  suffix;
- `close()`. The engine is also a context manager.

**Attributes:** `population` (a list of `Individual`), `generation`,
`best_individual`, `stagnation_count`, `best_fitness_history`, `evaluations`,
`evaluation_failures`, `mutation_prob` (its current, possibly adapted value),
`config` and `rng`.

### 7.7 Errors and logging

`GAEngineError` is the base class of the library's errors:

| Error | Also a | Raised when |
| --- | --- | --- |
| `ConfigurationError` | `ValueError` | A setting is invalid, at construction |
| `EvaluationError` | `RuntimeError` | The objective failed under the `RAISE` policy, or returned an inconsistent number of objectives |
| `CheckpointError` | `ValueError` | A checkpoint is corrupt or incompatible; the engine is left untouched |

The library logs to the `"ga_engine"` logger and never configures logging
itself. To see its output, call `enable_console_logging(level=logging.INFO)`
(safe to call more than once) or pass `verbose=True`.
