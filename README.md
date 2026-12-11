# ga-engine

[![CI](https://github.com/Fidelissimus/ga-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Fidelissimus/ga-engine/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-257de0)
![License: MIT](https://img.shields.io/badge/license-MIT-257de0)

**Genetic algorithms for Python that are small enough to read, strict enough to
trust, and complete enough for real problems.**

You describe what a solution looks like and how to score it; ga-engine evolves a
population towards the best one. It handles continuous, integer, binary,
permutation and mixed variables, constraints, two to many objectives (NSGA-II
and NSGA-III), parallel evaluation, island models, and checkpoints that resume
bit-for-bit. NumPy is the only dependency.

```python
from ga_engine import GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import rastrigin

ga = GeneticAlgorithm(
    population_size=80,
    representation=RealRepresentation(dimensions=10, bounds=(-5.12, 5.12)),
    fitness_function=rastrigin,          # f(genes) -> float, minimised
    rng_seed=1,                          # same seed, same run
)
result = ga.run(max_generations=300)
print(f"best fitness {result.best_fitness:.3f} after {result.evaluations} evaluations")
```

```output
best fitness 0.005 after 24080 evaluations
```

![Best and mean fitness per generation for the run above, falling from about 100 to 0.005 on a log scale](docs/images/convergence.png)

Rastrigin has more than 10¹⁰ local minima in ten dimensions; the run above
finds the global basin and refines it to within 0.005 of the optimum.

> **Working with an AI assistant?** Give it [`LLM_GUIDE.md`](LLM_GUIDE.md). It
> is a single self-contained briefing on the whole API, and every code block in
> it is executed by the test suite.

## Contents

- [Why ga-engine](#why-ga-engine)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Choosing a genome](#choosing-a-genome)
- [What it can do](#what-it-can-do)
- [Examples](#examples)
- [Measured performance](#measured-performance)
- [Documentation](#documentation)
- [Project layout](#project-layout)
- [Development](#development)
- [Status and limitations](#status-and-limitations)
- [License](#license)

## Why ga-engine

- **Readable.** Plain Python and NumPy. Selection, variation, survival,
  evaluation, adaptation and persistence are each a small module you can read in
  one sitting ([architecture](docs/architecture.md)).
- **Fails early and loudly.** Every setting is validated when the engine is
  built, so an operator that does not fit the genome or a probability out of
  range surfaces immediately, not an hour into a run. Exceptions in *your* objective are counted, logged and handled by a
  policy you choose; they are never silently swallowed.
- **Reproducible.** One seeded generator drives every random decision. A run
  resumed from a checkpoint is identical to one that never stopped.
- **Good defaults.** Operators and rates are tuned per genome type and checked
  against a benchmark suite, so the defaults are a sound starting point rather
  than a placeholder.

It is not a GPU or distributed-computing framework, and it does not implement
gradient-based or CMA-ES style methods.

## How it works

A run starts from a population of random (or seeded) solutions and repeats one
generation until a stopping rule fires:

```mermaid
flowchart LR
    init["Initial population<br/>random or seeded"] --> eval0["Evaluate"]
    eval0 --> check{"Stop?"}
    check -- no --> select["Select parents"]
    select --> cross["Crossover"]
    cross --> mutate["Mutate"]
    mutate --> repair["Repair<br/>keep genomes valid"]
    repair --> eval["Evaluate children"]
    eval --> survive["Choose survivors"]
    survive --> check
    check -- yes --> result["RunResult"]
```

- **Representation** decides what a genome is and supplies the crossover,
  mutation and repair that keep it valid. Bounds live here.
- **Selection** (tournament, rank, roulette, SUS) picks parents; better
  solutions are picked more often.
- **Survival** keeps the best parents (elitism) in single-objective runs, or
  ranks by Pareto front with NSGA-II crowding or NSGA-III reference directions
  when there are several objectives.
- **Stopping**: a generation budget, a target fitness, stagnation, or your own
  callback.

The [architecture document](docs/architecture.md) maps each box to its module.

## Installation

Python **3.10+** and NumPy **1.22+**.

Install a release straight from GitHub (wheels are also attached to each
[release](https://github.com/Fidelissimus/ga-engine/releases)):

```bash
pip install "ga-engine @ git+https://github.com/Fidelissimus/ga-engine@v1.1.0"
pip install "ga-engine[plot] @ git+https://github.com/Fidelissimus/ga-engine@v1.1.0"   # with matplotlib plots
```

Or work from a clone:

```bash
git clone https://github.com/Fidelissimus/ga-engine.git
cd ga-engine
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # macOS / Linux
pip install -e ".[plot]"
```

## Quick start

Three things define a problem: a **representation** (what a solution looks
like), an **objective** (a function that scores one solution, lower is better),
and a **population size**. Here, two integer settings with different ranges:

```python
import numpy as np

from ga_engine import GeneticAlgorithm, IntegerRepresentation


def cost(settings: np.ndarray) -> float:
    depth, width = settings
    return float((depth - 7) ** 2 + (width - 40) ** 2)


ga = GeneticAlgorithm(
    population_size=30,
    representation=IntegerRepresentation(dimensions=2, bounds=[(1, 20), (8, 128)]),
    fitness_function=cost,
    rng_seed=3,
)
result = ga.run(max_generations=60, target_fitness=0.0)

print(result.stop_reason)
print(result.best_individual.genes)       # the best settings found
print(result.best_fitness)
```

```output
target_fitness
[ 7 40]
0.0
```

Objectives are always minimised; to maximise a score, return its negative.
`run()` returns a `RunResult` holding the best individual, per-generation
statistics, evaluation counts and, for several objectives, the Pareto front.

Not sure which settings to use? `recommend_settings` returns measured starting
values for your genome, number of objectives and evaluation budget, with a note
explaining each choice:

```python
from ga_engine import GeneticAlgorithm, RealRepresentation
from ga_engine.benchmarks import sphere
from ga_engine.presets import recommend_settings

rep = RealRepresentation(8, bounds=(-5.0, 5.0))
preset = recommend_settings(rep, objectives=1, evaluations=5000, seed=1)
result = GeneticAlgorithm(representation=rep, fitness_function=sphere, **preset.engine_kwargs).run(
    **preset.run_kwargs
)
print(result.best_fitness < 0.05)
```

```output
True
```

## Choosing a genome

| Your variables | Representation | Default operators |
| --- | --- | --- |
| Real numbers within ranges (weights, dimensions, rates) | `RealRepresentation(n, bounds)` | SBX crossover, Gaussian mutation |
| Whole numbers (counts, sizes, levels) | `IntegerRepresentation(n, bounds)` | uniform crossover, random reset |
| Yes/no per item (selection, feature subsets) | `BinaryRepresentation(n)` | single-point crossover, bit flip |
| An order (routes, schedules, rankings) | `PermutationRepresentation(n)` | order crossover, swap |
| A mixture of real, integer and categorical settings | `MixedRepresentation(genes)` | SBX, Gaussian, decoded per gene |
| Anything else | subclass `Representation` | your own |

Bounds can be one `(low, high)` pair for every gene or one pair per gene.
[docs/operators.md](docs/operators.md) lists every alternative operator and its
parameters.

## What it can do

<table>
<tr>
<td width="50%"><img src="docs/images/pareto-front.png" alt="Pareto front found by NSGA-II on ZDT1, lying on the true front"></td>
<td width="50%"><img src="docs/images/tour.png" alt="A random 30-city tour of length 14.15 beside the evolved tour of length 4.61"></td>
</tr>
<tr>
<td><b>Several objectives.</b> NSGA-II on ZDT1 returns a spread of trade-offs lying on the true front. NSGA-III handles four or more objectives.</td>
<td><b>Orderings.</b> A permutation genome turns a random 30-city tour into one without crossings.</td>
</tr>
</table>

| Area | Included |
| --- | --- |
| Genomes | Real (shared or per-gene bounds), integer, binary, permutation, mixed real/integer/categorical, or your own subclass |
| Operators | Selection: tournament, roulette, rank, SUS. Crossover: SBX, BLX-α, uniform, one- and two-point, order (OX), PMX. Mutation: Gaussian, polynomial, bit flip, swap, scramble, inversion, random reset, creep |
| Objectives | Single, or several with NSGA-II (2-3) and NSGA-III (many); hypervolume, IGD and GD metrics |
| Constraints | Penalty method for one objective, constrained dominance for several |
| Search control | Elitist generational or steady-state survival, 1/5-rule adaptive mutation, restart on stagnation, duplicate elimination, warm starts |
| Stopping | Generation budget, target fitness, stagnation, or a callback |
| Speed | Vectorised (whole-batch) objectives, process-parallel evaluation (works on Windows), island model with islands in parallel processes |
| Reliability | Atomic JSON or NPZ checkpoints with exact resume, typed errors, explicit policy for failing objectives |
| Output | Per-generation statistics, CSV export, optional matplotlib plots |

## Examples

Runnable programs in [`examples/`](examples); run any of them from the project
root, e.g. `python examples/permutation_tsp.py`.

| Script | Shows |
| --- | --- |
| [`real_sphere.py`](examples/real_sphere.py) | Continuous optimisation with adaptive mutation and a target fitness |
| [`integer_hyperparameters.py`](examples/integer_hyperparameters.py) | Discrete settings with per-gene ranges and creep mutation |
| [`binary_knapsack.py`](examples/binary_knapsack.py) | Yes/no choices under a capacity constraint |
| [`permutation_tsp.py`](examples/permutation_tsp.py) | A travelling-salesman tour with order crossover and inversion mutation |
| [`multiobjective_zdt1.py`](examples/multiobjective_zdt1.py) | NSGA-II, the Pareto front and its distance to the true front |
| [`island_rastrigin.py`](examples/island_rastrigin.py) | Three differently configured islands exchanging migrants |
| [`checkpoint_resume.py`](examples/checkpoint_resume.py) | Save, load and resume with an identical result |
| [`progress_callback.py`](examples/progress_callback.py) | Progress output, a custom budget stop and a warm start |
| [`parallel_evaluation.py`](examples/parallel_evaluation.py) | Process-parallel evaluation matching the serial result |

## Measured performance

Median over 10 seeds with the default settings (except where the problem calls
for a specific operator), from `python tools/benchmark.py`, which also guards
against regressions:

| Problem | Genome | Evaluations | Median result | Optimum |
| --- | --- | ---: | ---: | ---: |
| Sphere, 10 variables | real | 7,550 | 0.0016 | 0 |
| Rastrigin, 10 variables | real | 16,080 | 0.020 | 0 |
| Rastrigin, 10 variables, 3 islands | real | 13,590 | 0.018 | 0 |
| Ackley, 10 variables, adaptive mutation | real | 9,060 | 0.011 | 0 |
| Rosenbrock, 5 variables | real | 12,060 | 1.01 | 0 |
| Quadratic, 8 variables, creep mutation | integer | 3,240 | 0 on every seed | 0 |
| OneMax, 64 bits | binary | 2,440 | 0 on every seed | 0 |
| Knapsack, 40 items (value, higher is better) | binary, constrained | 7,260 | 1,416 | |
| TSP, 25 cities (tour length) | permutation | 12,080 | 4.35 | |
| ZDT1 (IGD to the true front) | real, 2 objectives | 6,060 | 0.0084 | 0 |
| DTLZ2 (IGD to the true front) | real, 3 objectives, NSGA-III | 13,892 | 0.0067 | 0 |

Rosenbrock's long curved valley is the hardest case here for a GA on a fixed
budget. Measured with Python 3.14 and NumPy 2.5.

## Documentation

| Document | Contents |
| --- | --- |
| [User guide](docs/user-guide.md) | Every capability, tutorial style, with runnable code |
| [Configuration](docs/configuration.md) | Every option, its default and its validation rule |
| [Operators](docs/operators.md) | Operators per genome, their parameters and exact semantics |
| [Checkpoints](docs/checkpoints.md) | Guarantees and file format |
| [Architecture](docs/architecture.md) | Modules, layers, data flow and design decisions |
| [Troubleshooting](docs/troubleshooting.md) | Error messages and their fixes |
| [API reference](docs/api.md) | Generated from the source |
| [LLM guide](LLM_GUIDE.md) | One-file briefing for AI assistants |
| [Changelog](CHANGELOG.md) | Release notes |

## Project layout

```text
ga-engine/
├── ga_engine/
│   ├── engine.py               GeneticAlgorithm: wiring and the generation loop
│   ├── islands.py              IslandModel
│   ├── config.py               GAConfig and validation of every setting
│   ├── reproduction.py         parent selection, crossover, mutation, duplicates
│   ├── evaluation.py           running user code: serial or process pool, failure policy
│   ├── replacement.py          survivor selection
│   ├── multiobjective.py       NSGA-II: dominance, fronts, crowding
│   ├── nsga3.py, simplex.py    NSGA-III: reference directions, niching
│   ├── progress.py, termination.py, adaptation.py
│   ├── checkpoint.py, snapshots.py
│   ├── representations/        real, integer, binary, permutation, mixed
│   ├── benchmarks.py, metrics.py
│   └── presets.py, export.py, plotting.py
├── tests/                      unittest suite, including the documentation
├── examples/                   runnable programs
├── docs/                       guides, reference and README figures
└── tools/                      API-doc generator, benchmark, figure script
```

## Development

```bash
pip install -e ".[dev]"                        # mypy, coverage, build, twine, matplotlib
python -m unittest discover -s tests -t .      # the test suite
mypy                                           # strict typing
python tools/benchmark.py --check              # solution quality against the baseline
python tools/generate_api_docs.py              # after changing docstrings or signatures
python tools/make_readme_figures.py            # redraw the README figures
```

Every Python block in the documentation, this README included, runs as a test
and must print what the page says it prints, so the docs cannot drift from the
code. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow.

## Status and limitations

- CI runs the suite on Linux, Windows and macOS for Python 3.10-3.14, with both
  the latest NumPy and the minimum (1.22.4). `mypy --strict` is clean and branch
  coverage is about 95 %.
- Islands run in processes on one machine; there is no distributed backend. In
  parallel island mode, stopping rules are checked at migration points.
- Parallel evaluation pays off for objectives that cost a millisecond or more;
  cheaper ones are faster vectorised (`vectorized=True`) or serial.
- Random streams are stable for a given NumPy version, not across versions.
- Multi-objective sorting is tested up to 20,000 individuals; crowding and
  survival have not been profiled at that size.

Security reports: see [SECURITY.md](SECURITY.md). Contributions are welcome;
start with [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
