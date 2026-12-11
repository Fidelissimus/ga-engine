# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- `LLM_GUIDE.md` rewritten. It now opens with a model of how the library works
  and explains its non-obvious behaviour, with the reason for each. The "common
  mistakes" and "things that do not exist" lists are gone, and their useful facts
  were moved to where they apply. New recipes cover mixed genomes and
  `recommend_settings`.
- README rewritten, with a diagram of the generation loop, a guide to choosing
  a genome, figures drawn from real runs, and a table of measured benchmark
  results.

### Added

- `tools/make_readme_figures.py` redraws the README figures in `docs/images/`
  from seeded runs.

### Fixed

- The LLM guide and README described mixed genomes and plotting as
  unavailable, and the README still said the project had no license.

## [1.1.0] - 2026-12-10

Faster, better searches and many-objective support. Seeded results change for
real-valued genomes (new SBX), for runs that relied on the old default
`mutation_prob`, and for `RANK` selection; see *Changed* and *Fixed*.

### Added

- `ga_engine.metrics`: exact `hypervolume` (any number of objectives), `igd`
  and `gd` quality indicators for multi-objective results; they accept a
  `RunResult`, a list of individuals or an array.
- `ga_engine.benchmarks.zdt1_pareto_front()` samples the true ZDT1 front.
- `vectorized=True` engine option: the objective and constraint functions
  receive the whole batch as a `(count, dimensions)` matrix and return one row
  per genome, removing the per-genome Python call. Combines with `n_workers`
  (one chunk per worker). The built-in continuous problems, `onemax` and
  `KnapsackProblem` accept a matrix as well as a single genome.
- `IslandModel(..., n_workers=k)` runs up to `k` islands concurrently in
  worker processes, one epoch (up to the next migration) at a time. With only a
  generation budget the result is identical to the sequential model; stopping
  criteria and the `on_generation` hook are applied at migration points.
- `GeneticAlgorithm` objects can be pickled and deep-copied (a running worker
  pool is not copied).
- `eliminate_duplicates=True` engine option keeps exact copies out of the
  population: random genomes are redrawn, duplicate immigrants are dropped and,
  in multi-objective and steady-state runs, duplicate children are mutated
  again (ZDT1 median IGD 0.0084 → 0.0077). Off by default; generational
  single-objective children are not affected.
- NSGA-III for many-objective problems:
  `multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3` niches the last
  admitted front on Das-Dennis reference directions (`reference_partitions`
  sets the lattice; by default it fits the population). On DTLZ2 the median
  IGD drops from 0.075 to 0.0072 with 3 objectives and from 0.53 to 0.21 with
  5. The new `ga_engine.nsga3` module exposes `reference_directions`,
  `direction_count` and `default_partitions`.
- `ga_engine.benchmarks.dtlz2` (any number of objectives, batch-capable) and
  `dtlz2_pareto_front`; a `dtlz2-3obj` NSGA-III case in the benchmark suite.
- `ga_engine.export`: `stats_to_csv` (one row per generation; tuple statistics
  of multi-objective runs split into one column per objective),
  `individuals_to_csv` (genes, objectives and bookkeeping of a population or
  Pareto front) and `read_stats_csv`. Standard library only; floats round-trip
  exactly.
- `MixedRepresentation` with `RealGene`, `IntegerGene` and `CategoricalGene`:
  real, integer and categorical genes in one genome, with `decode` / `encode`
  between genomes and user values (a dict when the genes are named). Integer
  values are equally likely including the ends, a mutated integer gene always
  moves, and categorical genes are inherited or reset, never averaged.
- `ga_engine.presets.recommend_settings(representation, objectives=...,
  evaluations=...)` returns engine and run keyword arguments plus a note per
  decision. It sets the population size, inversion mutation for permutations,
  duplicate elimination for several objectives, NSGA-III with a covering
  population from three objectives, and `max_generations` from a budget.
- `ga_engine.plotting` with an optional `plot` extra (matplotlib):
  `plot_convergence` (best and mean fitness per generation) and
  `plot_pareto_front` (2-D / 3-D scatter or parallel coordinates for four or
  more objectives, optionally over the true front). matplotlib is imported only
  when a plot is drawn; the core package still depends on NumPy alone.
- `Representation.genome_key(genes)` defines when two genomes count as
  duplicates (exact values by default; override for tolerances or equivalent
  encodings). `merge_immigrants` accepts a `key` to drop duplicates.
- MIT `LICENSE`; complete package metadata (license, authors, URLs,
  classifiers) and a `dev` extra (`pip install -e ".[dev]"`: mypy, coverage,
  build, twine, matplotlib).
- GitHub Actions: `ci.yml` runs the tests on Linux, Windows and macOS for
  Python 3.10-3.14 with the latest NumPy and with NumPy 1.22.4, plus mypy, the
  API-reference check, coverage and a package build. `release.yml` creates a
  GitHub Release with the wheel and source archive when a `v*` tag matching
  the package version is pushed.
- Randomised property tests (`tests/test_properties.py`, standard library
  only) cover every representation and operator over 300 random cases:
  validity, untouched inputs, seeded determinism, gene conservation of exchange
  crossovers, and repair idempotence.
- Coverage configuration in `pyproject.toml` (branch coverage, 93 % floor;
  currently about 95 %), described in CONTRIBUTING.

### Changed

- Python 3.10 is now the minimum (3.9 is end-of-life). The full suite was run
  on Python 3.10.6 with NumPy 1.22.4, the declared minimums.
- Faster generations: genome validation no longer runs twice per genome, and
  the real, integer and binary checks use one combined comparison (about 25 %
  less time per generation on a 10-D sphere; results are unchanged).
- Multi-objective populations above 1 500 individuals are sorted with an
  efficient non-dominated sort (ENS-BS) in `O(n · m)` memory instead of the
  `(n, n)` dominance matrix; 20 000 individuals sort without the ~1.2 GB the
  matrix needed. Fronts, and therefore results, are identical.
- `CrossoverMethod.SBX` is now Deb's bounded simulated binary crossover: each
  gene is crossed with a new `probability` parameter (default 0.5), the spread
  distribution is truncated at the bounds instead of clipping children onto
  them, and children are swapped at random per gene. Solution quality on the
  benchmark suite improves markedly (e.g. 10-D Rastrigin median 1.88 → 0.44,
  ZDT1 hypervolume 0.39 → 0.87). Seeded runs on real genomes that use SBX (the
  default) produce different results than before.
- The default `mutation_prob` is now `None`, resolved from the new
  representation class attribute `DEFAULT_MUTATION_PROB`: 1.0 for real, integer
  and binary genomes (every offspring is mutated, each gene with
  `gene_mutation_prob`, the standard 1/n rule) and 0.4 for permutations,
  instead of 0.1 everywhere. Custom representations keep 0.1. On the benchmark
  suite the 10-D Rastrigin median falls from 0.44 to 0.02, OneMax-64 is solved
  on every seed, and knapsack-40 improves from 1314 to 1416; a 25-city TSP with
  the default swap mutation improves from a median tour of 5.29 to 4.66 over
  10 seeds. Seeded runs that do not pass `mutation_prob` produce different
  results than before.

### Fixed

- `SelectionMethod.RANK` in multi-objective mode now applies linear ranking
  (best weight *n*, worst weight 1) over the NSGA-II order (front, then
  crowding distance), as documented. Previously the weight was `n - front`,
  which made selection almost uniform.
- `SelectionMethod.RANK` gives individuals of equal quality equal weights
  (average rank) instead of favouring those earlier in the population.
- Seeded runs that use `RANK` selection produce different results than before.
- Loading a multi-objective checkpoint whose individuals have inconsistent
  objective counts now raises `CheckpointError` during validation. Previously it
  failed halfway through installing the state, leaving the engine partly
  overwritten despite the all-or-nothing guarantee.
- Malformed checkpoint files (a JSON file whose top level is not an object, an
  NPZ file whose population arrays differ in length) now raise
  `CheckpointError` instead of `AttributeError` or `IndexError`.
- Assigning `ga.mutation_prob` or `ga.gene_mutation_prob` before `run()` no
  longer has its value silently reset to the constructor value when the run
  starts. The assigned value becomes the current and the starting value, the
  adaptation bounds include it, and values outside `[0, 1]` (or not numbers)
  raise `ConfigurationError` instead of being accepted.
- Multi-objective islands now send `migration_size` emigrants even when their
  first Pareto front is smaller than that; the remainder comes from the next
  fronts in NSGA-II order. Previously fewer migrants were sent. Runs whose
  fronts were always large enough are unchanged.
- Stricter argument validation, all raising `ConfigurationError`:
  `max_generations` and `stagnation_generations` must be integers (a float
  budget used to run an extra generation and `True` counted as 1);
  `target_fitness` must be a real number other than NaN;
  `migration_interval` and `migration_size` must be integers; numeric engine
  settings such as `crossover_prob=None` no longer leak a `TypeError`.

## [1.0.0] - 2026-11-19

First release.

### Added

- `GeneticAlgorithm`: single-population genetic algorithm with generational or
  steady-state replacement, elitism, adaptive mutation, restart on stagnation and
  an `on_generation` hook.
- NSGA-II multi-objective mode with vectorised non-dominated sorting and
  crowding distance; constrained dominance; penalty method for one objective.
- Representations: `RealRepresentation` (shared or per-gene bounds),
  `IntegerRepresentation`, `BinaryRepresentation`, `PermutationRepresentation`,
  and the `Representation` base class for custom genomes.
- Operators: tournament, roulette, rank and stochastic-universal-sampling
  selection; SBX, BLX-alpha, uniform, single-point, two-point, order and PMX
  crossover; Gaussian, polynomial, bit-flip, swap, scramble, inversion, random
  reset and creep mutation. Operator parameters via `crossover_params` and
  `mutation_params`, validated when the engine is created.
- `IslandModel`: ring-topology island model with merged Pareto fronts.
- Process-parallel evaluation (`spawn`, picklable functions, pools released on
  error) and an explicit evaluation failure policy (`PENALIZE` / `RAISE`) with
  `evaluation_failures` counters.
- Checkpoints: strict JSON or NPZ, atomic writes, all-or-nothing loads and exact
  resume (random state included).
- Warm starts with `initialize_population(initial_genomes=...)`.
- Typed error hierarchy: `GAEngineError`, `ConfigurationError`,
  `EvaluationError`, `CheckpointError`.
- Library-style logging (`enable_console_logging`).
- `ga_engine.benchmarks` with picklable test problems (sphere, Rastrigin,
  Rosenbrock, Ackley, ZDT1, OneMax, knapsack, TSP).
- Documentation: user guide, configuration and operator references, checkpoint
  format, architecture, troubleshooting, a generated API reference and
  `LLM_GUIDE.md` for AI assistants.
- A standard-library `unittest` suite that also executes the documentation's code,
  verifies its outputs and links, and checks the generated API reference.
- Type annotations (`py.typed`).
