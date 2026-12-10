"""Optional matplotlib plots of runs and Pareto fronts.

matplotlib is *not* a dependency of ga_engine. Install it with the ``plot``
extra (``pip install "ga-engine[plot]"``) or on its own; it is imported only
when a function here is called, so ``import ga_engine.plotting`` always works.

* :func:`plot_convergence` - best and mean fitness per generation;
* :func:`plot_pareto_front` - a 2-D or 3-D scatter of a front, or parallel
  coordinates for four or more objectives, optionally over the true front.

Every function draws into ``ax`` when given (so plots compose into your own
figures) and returns the axes it used. Styling is deliberately quiet: thin
lines, a recessive grid, no top/right spines, colours in a fixed order.
"""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Union

import numpy as np

from .metrics import objective_matrix
from .models import Individual, RunResult

#: Series colours in fixed order (blue, orange, aqua, yellow).
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
#: Ink for reference data, axes text and the grid.
REFERENCE_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"
TEXT_COLOR = "#191919"

Stats = Mapping[str, Sequence[Any]]
Front = Union[RunResult, Sequence[Individual], np.ndarray]


def _pyplot() -> Any:
    """Import ``matplotlib.pyplot`` or explain how to install it."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without matplotlib
        raise ImportError(
            "ga_engine.plotting needs matplotlib: pip install \"ga-engine[plot]\" "
            "(or pip install matplotlib)"
        ) from exc
    return plt


def _style(ax: Any) -> None:
    """Recessive axes: light grid behind the data, no top/right spines."""
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        if side in ax.spines:
            ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        if side in ax.spines:
            ax.spines[side].set_color(REFERENCE_COLOR)
    ax.tick_params(colors=REFERENCE_COLOR, labelcolor=TEXT_COLOR)


def plot_convergence(
    run: Union[RunResult, Stats],
    ax: Optional[Any] = None,
    *,
    log_scale: Optional[bool] = None,
    title: Optional[str] = None,
) -> Any:
    """Plot the best and mean fitness of each generation (single-objective).

    Args:
        run: A :class:`RunResult`, ``ga.stats`` or one entry of
            ``result.island_stats``.
        ax: Axes to draw into; a new figure is created when ``None``.
        log_scale: Logarithmic y axis. ``None`` chooses it when every value
            is positive and they span more than two orders of magnitude.
        title: Optional axes title.

    Returns:
        The matplotlib axes.

    Raises:
        ValueError: For multi-objective statistics (use
            :func:`plot_pareto_front`).
    """
    stats = run.stats if isinstance(run, RunResult) else run
    best = list(stats.get("best_fitness", []))
    if any(isinstance(value, (tuple, list, np.ndarray)) for value in best):
        raise ValueError("plot_convergence is for single-objective runs; use plot_pareto_front")
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 4.0))
    generations = list(stats.get("generation", range(len(best))))
    series = [("best in population", best, SERIES_COLORS[0])]
    if "mean_fitness" in stats:
        series.append(("population mean", list(stats["mean_fitness"]), SERIES_COLORS[1]))
    finite = np.array([v for _, values, _ in series for v in values if np.isfinite(v)], dtype=float)
    for label, values, color in series:
        ax.plot(generations, values, color=color, linewidth=1.5, label=label)
    if log_scale is None:
        log_scale = bool(finite.size and finite.min() > 0 and finite.max() / finite.min() > 100)
    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("generation", color=REFERENCE_COLOR)
    ax.set_ylabel("fitness (lower is better)", color=REFERENCE_COLOR)
    if title:
        ax.set_title(title, color=TEXT_COLOR, loc="left")
    _style(ax)
    ax.legend(frameon=False, labelcolor=TEXT_COLOR)
    return ax


def plot_pareto_front(
    front: Front,
    ax: Optional[Any] = None,
    *,
    reference_front: Optional[np.ndarray] = None,
    objective_names: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
) -> Any:
    """Plot a Pareto front, optionally over a known true front.

    Two objectives give a scatter plot, three a 3-D scatter, four or more a
    parallel-coordinates plot (one line per solution, objectives scaled to
    [0, 1] by the plotted range).

    Args:
        front: A multi-objective :class:`RunResult`, a list of individuals or
            an ``(n, m)`` array.
        ax: Axes to draw into (a 3-D axes for three objectives); created when
            ``None``.
        reference_front: ``(k, m)`` points of the true front, drawn in grey.
        objective_names: Axis labels (default ``f1``, ``f2``, ...).
        title: Optional axes title.

    Returns:
        The matplotlib axes.

    Raises:
        ValueError: If the front has fewer than two objectives or the
            reference front has a different number of objectives.
    """
    points = objective_matrix(front)
    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError("plot_pareto_front needs at least two objectives")
    count = points.shape[1]
    reference = None if reference_front is None else np.asarray(reference_front, dtype=float)
    if reference is not None and (reference.ndim != 2 or reference.shape[1] != count):
        raise ValueError(f"reference_front must have {count} columns")
    names: List[str] = list(objective_names or [f"f{i + 1}" for i in range(count)])
    plt = _pyplot()

    if count >= 4:
        return _parallel_coordinates(plt, points, reference, names, ax, title)

    if ax is None:
        figure = plt.figure(figsize=(6.4, 4.8))
        ax = figure.add_subplot(projection="3d" if count == 3 else None)
    order = np.argsort(points[:, 0], kind="stable")
    if reference is not None:
        ref_order = np.argsort(reference[:, 0], kind="stable")
        columns = [reference[ref_order, i] for i in range(count)]
        if count == 2:
            ax.plot(*columns, color=REFERENCE_COLOR, linewidth=1.0, label="true front")
        else:
            ax.scatter(*columns, color=REFERENCE_COLOR, s=6, alpha=0.5, label="true front")
    columns = [points[order, i] for i in range(count)]
    ax.scatter(*columns, color=SERIES_COLORS[0], s=36, edgecolors="white", linewidths=0.8,
               label="found", zorder=3)
    ax.set_xlabel(names[0], color=REFERENCE_COLOR)
    ax.set_ylabel(names[1], color=REFERENCE_COLOR)
    if count == 3:
        ax.set_zlabel(names[2], color=REFERENCE_COLOR)
    else:
        _style(ax)
    if title:
        ax.set_title(title, color=TEXT_COLOR, loc="left")
    if reference is not None:
        ax.legend(frameon=False, labelcolor=TEXT_COLOR)
    return ax


def _parallel_coordinates(
    plt: Any,
    points: np.ndarray,
    reference: Optional[np.ndarray],
    names: List[str],
    ax: Optional[Any],
    title: Optional[str],
) -> Any:
    """Parallel-coordinates plot of a many-objective front."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7.2, 4.0))
    stacked = points if reference is None else np.vstack([points, reference])
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    axis_positions = np.arange(points.shape[1])
    if reference is not None:
        for row in (reference - low) / span:
            ax.plot(axis_positions, row, color=REFERENCE_COLOR, linewidth=0.6, alpha=0.25)
        ax.plot([], [], color=REFERENCE_COLOR, linewidth=1.0, label="true front")
    alpha = float(np.clip(20.0 / len(points), 0.15, 0.9))
    for row in (points - low) / span:
        ax.plot(axis_positions, row, color=SERIES_COLORS[0], linewidth=1.0, alpha=alpha)
    ax.plot([], [], color=SERIES_COLORS[0], linewidth=1.5, label="found")
    ax.set_xticks(axis_positions, names)
    ax.set_ylabel("objective (scaled to plotted range)", color=REFERENCE_COLOR)
    ax.set_ylim(-0.02, 1.02)
    _style(ax)
    ax.grid(False, axis="y")
    for position in axis_positions:
        ax.axvline(position, color=GRID_COLOR, linewidth=0.8, zorder=0)
    if title:
        ax.set_title(title, color=TEXT_COLOR, loc="left")
    if reference is not None:
        ax.legend(frameon=False, labelcolor=TEXT_COLOR)
    return ax
