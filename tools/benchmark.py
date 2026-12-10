"""Solution-quality benchmark: catches changes that make the search worse.

Runs a fixed suite of problems over several seeds and summarises the final
solution quality of each case (median, mean, best and worst over the seeds).
Results are deterministic for a given NumPy version, so the median of a case
only moves when the algorithm changes.

Usage (from the project root)::

    python tools/benchmark.py                      # run and compare with the baseline
    python tools/benchmark.py --save               # run and store a new baseline
    python tools/benchmark.py --check              # exit 1 if any case regressed
    python tools/benchmark.py --cases sphere zdt1  # only cases whose name contains these words
    python tools/benchmark.py --seeds 5            # fewer seeds (faster, noisier)

A case *regresses* when its median is worse than the baseline median by more
than ``--tolerance`` (relative, default 5 %) plus a small absolute floor. Only
the standard library and ga_engine are used.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402  (after the path tweak, so the local package is used)

from ga_engine import (  # noqa: E402
    BinaryRepresentation,
    GeneticAlgorithm,
    IntegerRepresentation,
    IslandModel,
    MultiObjectiveAlgorithm,
    MutationMethod,
    PermutationRepresentation,
    RealRepresentation,
    RunResult,
)
from ga_engine.benchmarks import (  # noqa: E402
    KnapsackProblem,
    TspProblem,
    ackley,
    dtlz2,
    dtlz2_pareto_front,
    onemax,
    rastrigin,
    rosenbrock,
    sphere,
    zdt1,
    zdt1_pareto_front,
)
from ga_engine.metrics import hypervolume, igd  # noqa: E402

BASELINE = PROJECT_ROOT / "tools" / "benchmark_baseline.json"
ABSOLUTE_FLOOR = 1e-6

Runner = Callable[[int], Dict[str, float]]


@dataclass(frozen=True)
class Metric:
    """One reported number of a case and whether smaller values are better."""

    name: str
    lower_is_better: bool = True


@dataclass(frozen=True)
class Case:
    """A benchmark problem: ``run(seed)`` returns a value for every metric."""

    name: str
    description: str
    metrics: Sequence[Metric]
    run: Runner


def _scalar(result: RunResult) -> Dict[str, float]:
    return {"best_fitness": float(result.best_fitness), "evaluations": float(result.evaluations)}


def _integer_cost(genes: np.ndarray) -> float:
    target = np.arange(-8, 8, 2)
    return float(np.sum((genes - target) ** 2))


KNAPSACK = KnapsackProblem.random(40, seed=7)
TSP = TspProblem.random(25, seed=3)
ZDT1_FRONT = zdt1_pareto_front(200)
DTLZ2_FRONT = dtlz2_pareto_front(3, 12)


def _knapsack(seed: int) -> Dict[str, float]:
    ga = GeneticAlgorithm(
        60, BinaryRepresentation(40), KNAPSACK.objective, constraint_function=KNAPSACK.constraint,
        constraint_penalty=1000.0, rng_seed=seed,
    )
    result = ga.run(max_generations=120)
    feasible = result.best_individual.is_feasible
    return {
        "best_value": -float(result.best_fitness) if feasible else 0.0,
        "evaluations": float(result.evaluations),
    }


def _zdt1(seed: int) -> Dict[str, float]:
    ga = GeneticAlgorithm(60, RealRepresentation(10, (0.0, 1.0)), zdt1, multi_objective=True, rng_seed=seed)
    result = ga.run(max_generations=100)
    return {
        "hypervolume": hypervolume(result, (1.1, 1.1)),
        "igd": igd(result, ZDT1_FRONT),
        "evaluations": float(result.evaluations),
    }


def _dtlz2(seed: int) -> Dict[str, float]:
    ga = GeneticAlgorithm(
        92, RealRepresentation(12, (0.0, 1.0)), dtlz2, multi_objective=True,
        multi_objective_algorithm=MultiObjectiveAlgorithm.NSGA3, rng_seed=seed,
    )
    result = ga.run(max_generations=150)
    return {
        "hypervolume": hypervolume(result, (1.1, 1.1, 1.1)),
        "igd": igd(result, DTLZ2_FRONT),
        "evaluations": float(result.evaluations),
    }


def _islands(seed: int) -> Dict[str, float]:
    islands = [
        GeneticAlgorithm(30, RealRepresentation(10, (-5.12, 5.12)), rastrigin, rng_seed=seed * 10 + i)
        for i in range(3)
    ]
    return _scalar(IslandModel(islands, migration_interval=10, migration_size=2).run(max_generations=150))


SCALAR = (Metric("best_fitness"), Metric("evaluations"))

CASES: Sequence[Case] = (
    Case("sphere-10d", "real, unimodal", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(50, RealRepresentation(10, (-5.0, 5.0)), sphere, rng_seed=s).run(max_generations=150))),
    Case("rastrigin-10d", "real, multimodal", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(80, RealRepresentation(10, (-5.12, 5.12)), rastrigin, rng_seed=s).run(max_generations=200))),
    Case("rosenbrock-5d", "real, curved valley", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(60, RealRepresentation(5, (-2.0, 2.0)), rosenbrock, rng_seed=s).run(max_generations=200))),
    Case("ackley-10d", "real, multimodal, adaptive mutation", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(60, RealRepresentation(10, (-5.0, 5.0)), ackley, adaptive_mutation=True,
                         rng_seed=s).run(max_generations=150))),
    Case("integer-8d", "integer, creep mutation", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(40, IntegerRepresentation(8, (-20, 20)), _integer_cost, mutation_prob=0.5,
                         mutation_method=MutationMethod.CREEP, mutation_params={"max_step": 4},
                         rng_seed=s).run(max_generations=80))),
    Case("onemax-64", "binary", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(40, BinaryRepresentation(64), onemax, rng_seed=s).run(max_generations=60))),
    Case("knapsack-40", "binary, constrained (higher value is better)",
         (Metric("best_value", lower_is_better=False), Metric("evaluations")), _knapsack),
    Case("tsp-25", "permutation, inversion mutation", SCALAR, lambda s: _scalar(
        GeneticAlgorithm(80, PermutationRepresentation(25), TSP, mutation_method=MutationMethod.INVERSION,
                         mutation_prob=0.4, rng_seed=s).run(max_generations=150))),
    Case("zdt1", "multi-objective NSGA-II",
         (Metric("hypervolume", lower_is_better=False), Metric("igd"), Metric("evaluations")), _zdt1),
    Case("dtlz2-3obj", "three objectives, NSGA-III",
         (Metric("hypervolume", lower_is_better=False), Metric("igd"), Metric("evaluations")), _dtlz2),
    Case("islands-rastrigin-10d", "three islands, ring migration", SCALAR, _islands),
)


def summarise(values: Sequence[float], lower_is_better: bool) -> Dict[str, float]:
    """Median, mean, best and worst of one metric over the seeds."""
    best, worst = (min(values), max(values)) if lower_is_better else (max(values), min(values))
    return {
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "best": best,
        "worst": worst,
    }


def run_case(case: Case, seeds: int) -> Dict[str, Any]:
    """Run one case for every seed and summarise each metric."""
    started = time.perf_counter()
    samples: Dict[str, List[float]] = {metric.name: [] for metric in case.metrics}
    for seed in range(seeds):
        values = case.run(seed)
        for metric in case.metrics:
            samples[metric.name].append(values[metric.name])
    return {
        "description": case.description,
        "seconds": round(time.perf_counter() - started, 3),
        "metrics": {
            metric.name: summarise(samples[metric.name], metric.lower_is_better) for metric in case.metrics
        },
    }


def regressed(metric: Metric, current: float, baseline: float, tolerance: float) -> bool:
    """Whether ``current`` is worse than ``baseline`` beyond the tolerance."""
    allowed = tolerance * abs(baseline) + ABSOLUTE_FLOOR
    return current > baseline + allowed if metric.lower_is_better else current < baseline - allowed


def compare(
    cases: Sequence[Case], results: Dict[str, Any], baseline: Optional[Dict[str, Any]], tolerance: float
) -> List[str]:
    """Print a comparison table; return the names of regressed metrics."""
    problems: List[str] = []
    print(f"{'case':24} {'metric':13} {'median':>14} {'baseline':>14} {'change':>9}  {'best':>12} {'worst':>12}")
    for case in cases:
        current = results[case.name]
        previous = (baseline or {}).get("cases", {}).get(case.name, {}).get("metrics", {})
        for metric in case.metrics:
            row = current["metrics"][metric.name]
            old = previous.get(metric.name, {}).get("median")
            change, flag = "", ""
            if old is not None:
                if old != 0:
                    change = f"{(row['median'] - old) / abs(old) * 100:+.1f}%"
                if metric.name != "evaluations" and regressed(metric, row["median"], old, tolerance):
                    flag = "  REGRESSED"
                    problems.append(f"{case.name}.{metric.name}")
            old_text = "-" if old is None else f"{old:.6g}"
            print(
                f"{case.name:24} {metric.name:13} {row['median']:14.6g} {old_text:>14} {change:>9}"
                f"  {row['best']:12.6g} {row['worst']:12.6g}{flag}"
            )
        print(f"{'':24} {'(seconds)':13} {current['seconds']:14.3f}")
    return problems


def main(argv: Sequence[str]) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true", help="store the results as the new baseline")
    parser.add_argument("--check", action="store_true", help="exit with status 1 if a case regressed")
    parser.add_argument("--seeds", type=int, default=10, help="seeds per case (default 10)")
    parser.add_argument("--tolerance", type=float, default=0.05, help="relative tolerance (default 0.05)")
    parser.add_argument("--cases", nargs="*", default=None, help="only cases whose name contains one of these")
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="baseline file")
    arguments = parser.parse_args(argv)

    selected = [c for c in CASES if not arguments.cases or any(w in c.name for w in arguments.cases)]
    if not selected:
        parser.error("no case matches --cases")
    baseline = json.loads(arguments.baseline.read_text(encoding="utf-8")) if arguments.baseline.exists() else None
    if baseline is not None and baseline.get("seeds") != arguments.seeds:
        print(f"note: baseline used {baseline.get('seeds')} seeds, this run uses {arguments.seeds}")

    results = {case.name: run_case(case, arguments.seeds) for case in selected}
    problems = compare(selected, results, baseline, arguments.tolerance)

    if arguments.save:
        stored = baseline if (baseline and arguments.cases) else {"cases": {}}
        stored.update(
            seeds=arguments.seeds,
            python=platform.python_version(),
            numpy=np.__version__,
        )
        stored.setdefault("cases", {}).update(results)
        arguments.baseline.write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"saved baseline to {arguments.baseline.relative_to(PROJECT_ROOT)}")
    if problems:
        print("regressed: " + ", ".join(problems), file=sys.stderr)
        return 1 if arguments.check else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
