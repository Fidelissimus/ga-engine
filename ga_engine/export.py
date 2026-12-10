"""CSV export of run statistics and populations (standard library only).

The files open directly in spreadsheets, pandas (``pandas.read_csv``) or R:

* :func:`stats_to_csv` writes one row per generation. A statistic whose values
  are tuples (the per-objective values of a multi-objective run) becomes one
  column per objective, ``name[0]``, ``name[1]``, ...; ``None`` (e.g. a success
  ratio before the first adaptation step) becomes an empty cell.
* :func:`individuals_to_csv` writes one row per individual: the genes
  (``gene_0``, ...), the fitness (``fitness``, or ``f_0``, ``f_1``, ... for
  several objectives) and the bookkeeping fields. Pass ``result.pareto_front``
  or ``ga.population``.

Floats are written with ``repr``, so they read back exactly.
"""

from __future__ import annotations

import csv
import io
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, TextIO, Union

import numpy as np

from .models import Individual, RunResult

Destination = Union[str, "os.PathLike[str]", TextIO]
Stats = Mapping[str, Sequence[Any]]


def _cell(value: Any) -> Any:
    """Convert one value to what the CSV writer should print."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return repr(float(value))
    return value


VECTOR_TYPES = (tuple, list, np.ndarray)


def _is_vector(value: Any) -> bool:
    """Whether a statistic or fitness value holds one entry per objective."""
    return isinstance(value, VECTOR_TYPES)


def _stats_columns(stats: Stats) -> List[str]:
    """Column names: scalar keys as is, vector-valued keys expanded per element."""
    columns: List[str] = []
    for key, values in stats.items():
        width = max((len(v) for v in values if _is_vector(v)), default=0)
        if width:
            columns.extend(f"{key}[{i}]" for i in range(width))
        else:
            columns.append(key)
    return columns


def _stats_rows(stats: Stats) -> Iterator[List[Any]]:
    """Yield one row per generation, padding short columns with empty cells."""
    length = max((len(values) for values in stats.values()), default=0)
    widths = {
        key: max((len(v) for v in values if _is_vector(v)), default=0)
        for key, values in stats.items()
    }
    for row in range(length):
        cells: List[Any] = []
        for key, values in stats.items():
            value = values[row] if row < len(values) else None
            if widths[key]:
                items: List[Any] = list(value) if isinstance(value, VECTOR_TYPES) else []
                items += [None] * (widths[key] - len(items))
                cells.extend(_cell(item) for item in items)
            else:
                cells.append(_cell(value))
        yield cells


def _write(destination: Optional[Destination], header: List[str], rows: Iterator[List[Any]]) -> Optional[str]:
    """Write a header and rows to a path or open text file; return text if no destination."""
    if destination is None:
        buffer = io.StringIO()
        _write(buffer, header, rows)
        return buffer.getvalue()
    if isinstance(destination, (str, os.PathLike)):
        with open(destination, "w", newline="", encoding="utf-8") as handle:
            return _write(handle, header, rows)
    writer = csv.writer(destination, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return None


def stats_to_csv(
    stats: Union[Stats, RunResult], destination: Optional[Destination] = None
) -> Optional[str]:
    """Write per-generation statistics as CSV, one row per generation.

    Args:
        stats: ``result.stats``, ``ga.stats``, one entry of
            ``result.island_stats``, or a :class:`RunResult` (its ``stats``).
        destination: A file path, an open text file, or ``None``.

    Returns:
        The CSV text when ``destination`` is ``None``, else ``None``.
    """
    table: Stats = stats.stats if isinstance(stats, RunResult) else stats
    return _write(destination, _stats_columns(table), _stats_rows(table))


def individuals_to_csv(
    individuals: Union[Sequence[Individual], RunResult],
    destination: Optional[Destination] = None,
) -> Optional[str]:
    """Write individuals as CSV: genes, fitness and bookkeeping, one row each.

    Args:
        individuals: A list such as ``result.pareto_front`` or
            ``ga.population``, or a :class:`RunResult` (its Pareto front in
            multi-objective mode, else its best individual).
        destination: A file path, an open text file, or ``None``.

    Returns:
        The CSV text when ``destination`` is ``None``, else ``None``.

    Raises:
        ValueError: If the individuals mix scalar and tuple fitness, or have
            different numbers of genes or objectives.
    """
    if isinstance(individuals, RunResult):
        members = list(individuals.pareto_front or [individuals.best_individual])
    else:
        members = list(individuals)
    gene_counts = {len(np.ravel(ind.genes)) for ind in members}
    objective_counts = {
        len(ind.fitness) if isinstance(ind.fitness, VECTOR_TYPES) else 0 for ind in members
    }
    if len(gene_counts) > 1 or len(objective_counts) > 1:
        raise ValueError("individuals must share one genome length and one objective count")
    genes = gene_counts.pop() if gene_counts else 0
    objectives = objective_counts.pop() if objective_counts else 0
    header = [f"gene_{i}" for i in range(genes)]
    header += [f"f_{i}" for i in range(objectives)] if objectives else ["fitness"]
    header += ["constraint_violation", "rank", "crowding_distance", "age"]

    def rows() -> Iterator[List[Any]]:
        for ind in members:
            fitness = list(ind.fitness) if isinstance(ind.fitness, VECTOR_TYPES) else [ind.fitness]
            yield [
                *(_cell(g) for g in np.ravel(ind.genes).tolist()),
                *(_cell(f) for f in fitness),
                _cell(ind.constraint_violation),
                _cell(ind.rank),
                _cell(ind.crowding_distance),
                _cell(ind.age),
            ]

    return _write(destination, header, rows())


def read_stats_csv(source: Union[str, "os.PathLike[str]", TextIO]) -> Dict[str, List[Optional[float]]]:
    """Read a file written by :func:`stats_to_csv` back as columns of floats.

    Empty cells become ``None``; expanded columns keep their ``name[i]`` keys.
    """
    if isinstance(source, (str, os.PathLike)):
        with open(source, newline="", encoding="utf-8") as handle:
            records = list(csv.reader(handle))
    else:
        records = list(csv.reader(source))
    if not records:
        return {}
    header, body = records[0], records[1:]
    return {
        name: [float(row[i]) if row[i] != "" else None for row in body]
        for i, name in enumerate(header)
    }
