"""Monte Carlo simulation engine for cost and schedule risk."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .model import Project, spearman_to_pearson
from .stats import spearman

__all__ = ["PERCENTILES", "SimulationResult", "critical_path", "induce_rank_correlation", "run_simulation"]

#: Percentiles reported for total cost and completion duration.
PERCENTILES: tuple[int, ...] = (10, 50, 80, 90)


def critical_path(
    durations: np.ndarray,
    predecessors: Sequence[Sequence[tuple[int, float]]],
    order: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised critical path method (CPM) over many iterations.

    Parameters
    ----------
    durations:
        Array of shape ``(iterations, n_activities)``.
    predecessors:
        For each activity, a sequence of ``(predecessor_index, lag)`` pairs
        (finish-to-start links).
    order:
        Activity indices in topological order.

    Returns
    -------
    (finish, critical)
        ``finish`` has shape ``(iterations,)`` and holds the project duration;
        ``critical`` is a boolean array of shape ``(iterations, n_activities)``
        that is true where the activity has zero total float.
    """
    durations = np.asarray(durations, dtype=float)
    n_iter, n_act = durations.shape
    early_start = np.zeros((n_iter, n_act))
    early_finish = np.zeros((n_iter, n_act))
    for j in order:
        for pred, lag in predecessors[j]:
            np.maximum(early_start[:, j], early_finish[:, pred] + lag, out=early_start[:, j])
        early_finish[:, j] = early_start[:, j] + durations[:, j]
    finish = early_finish.max(axis=1) if n_act else np.zeros(n_iter)

    late_finish = np.repeat(finish[:, None], n_act, axis=1)
    late_start = np.empty((n_iter, n_act))
    for j in reversed(list(order)):
        # Successors of j were processed earlier in this reversed sweep and have
        # already tightened late_finish[:, j].
        late_start[:, j] = late_finish[:, j] - durations[:, j]
        for pred, lag in predecessors[j]:
            np.minimum(late_finish[:, pred], late_start[:, j] - lag, out=late_finish[:, pred])
    total_float = late_start - early_start
    tolerance = 1e-9 * np.maximum(1.0, finish)[:, None]
    return finish, total_float <= tolerance


def induce_rank_correlation(
    samples: np.ndarray, spearman_target: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Reorder independent marginal samples to follow a Gaussian copula.

    Each column of ``samples`` keeps exactly the same set of values (so the
    marginal distributions are untouched); only the pairing of values across
    columns changes. Correlated standard normal scores are drawn with Pearson
    correlation ``r = 2 sin(pi * rho_s / 6)`` so that the resulting Spearman
    rank correlation matches ``spearman_target`` (up to sampling error).
    """
    samples = np.asarray(samples, dtype=float)
    n_iter, n_var = samples.shape
    pearson = np.asarray(spearman_to_pearson(spearman_target), dtype=float)
    np.fill_diagonal(pearson, 1.0)
    chol = np.linalg.cholesky(pearson)
    scores = rng.standard_normal((n_iter, n_var)) @ chol.T
    out = np.empty_like(samples)
    for j in range(n_var):
        ranks = np.argsort(np.argsort(scores[:, j], kind="stable"), kind="stable")
        out[:, j] = np.sort(samples[:, j])[ranks]
    return out


def _summary(values: np.ndarray) -> dict[str, float]:
    pct = np.percentile(values, PERCENTILES)
    out = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if values.size > 1 else 0.0}
    out.update({f"p{p}": float(v) for p, v in zip(PERCENTILES, pct)})
    out["min"] = float(values.min())
    out["max"] = float(values.max())
    return out


def _clean(value: Any) -> Any:
    """Convert numpy scalars / NaN into JSON-friendly Python values."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


@dataclass
class SimulationResult:
    """Raw samples and summary statistics of one simulation run."""

    project: Project
    iterations: int
    seed: int | None
    confidence: float
    #: Total project cost per iteration (cost items + realised risk-event costs).
    total_cost: np.ndarray | None
    #: Project completion duration per iteration.
    duration: np.ndarray | None
    cost_samples: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0)))
    risk_cost_samples: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0)))
    risk_delay_samples: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0)))
    duration_samples: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0)))
    critical: np.ndarray = field(repr=False, default_factory=lambda: np.empty((0, 0), dtype=bool))
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Summary statistics as a JSON-serialisable dictionary."""
        return _clean(self.summary)

    def write_csv(self, path: str | Path) -> None:
        """Write per-iteration samples to a CSV file.

        Columns: ``iteration``, ``total_cost``, ``project_duration`` followed by
        one column per cost item (``cost:<id>``), risk-event cost
        (``risk_cost:<id>``), risk-event delay (``risk_delay:<id>``) and
        activity duration including risk delays (``duration:<id>``).
        """
        p = self.project
        header = ["iteration"]
        columns: list[np.ndarray] = []
        if self.total_cost is not None:
            header.append("total_cost")
            columns.append(self.total_cost)
        if self.duration is not None:
            header.append("project_duration")
            columns.append(self.duration)
        for j, item in enumerate(p.cost_items):
            header.append(f"cost:{item.id}")
            columns.append(self.cost_samples[:, j])
        for k, event in enumerate(p.risk_events):
            if event.cost_impact is not None:
                header.append(f"risk_cost:{event.id}")
                columns.append(self.risk_cost_samples[:, k])
            if event.delay_impact is not None:
                header.append(f"risk_delay:{event.id}")
                columns.append(self.risk_delay_samples[:, k])
        for j, act in enumerate(p.activities):
            header.append(f"duration:{act.id}")
            columns.append(self.duration_samples[:, j])
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for i in range(self.iterations):
                writer.writerow([i + 1] + [repr(float(col[i])) for col in columns])


def _sensitivity(inputs: list[tuple[str, str, str, np.ndarray]], output: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for ident, name, kind, sample in inputs:
        rho = spearman(sample, output)
        rows.append({"id": ident, "name": name, "kind": kind, "spearman": rho})
    rows.sort(key=lambda r: (-(abs(r["spearman"]) if not math.isnan(r["spearman"]) else -1.0), r["id"]))
    return rows


def run_simulation(
    project: Project,
    iterations: int = 10000,
    seed: int | None = None,
    confidence: float = 0.80,
) -> SimulationResult:
    """Run a Monte Carlo cost and schedule risk simulation.

    Parameters
    ----------
    project:
        A validated :class:`~megarisk.model.Project`.
    iterations:
        Number of Monte Carlo iterations (at least 2).
    seed:
        Seed for ``numpy.random.default_rng``; the same seed, inputs and numpy
        version reproduce the same results.
    confidence:
        Confidence level in ``(0, 1)`` used for the contingency calculation,
        e.g. ``0.80`` for a P80 budget.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 2:
        raise ValueError(f"iterations must be an integer >= 2 (got {iterations!r})")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie strictly between 0 and 1 (got {confidence!r})")

    rng = np.random.default_rng(seed)
    n = int(iterations)
    p = project
    n_cost, n_act, n_risk = len(p.cost_items), len(p.activities), len(p.risk_events)

    # ---- cost items -------------------------------------------------------------
    cost = np.empty((n, n_cost))
    for j, item in enumerate(p.cost_items):
        cost[:, j] = item.distribution.sample(rng, n)
    if p.correlation is not None:
        cost = induce_rank_correlation(cost, p.correlation, rng)

    # ---- activity durations -----------------------------------------------------
    durations = np.empty((n, n_act))
    for j, act in enumerate(p.activities):
        durations[:, j] = act.duration.sample(rng, n)

    # ---- discrete risk events ---------------------------------------------------
    act_index = {a.id: i for i, a in enumerate(p.activities)}
    occurred = np.zeros((n, n_risk), dtype=bool)
    risk_cost = np.zeros((n, n_risk))
    risk_delay = np.zeros((n, n_risk))
    effective = durations.copy()
    for k, event in enumerate(p.risk_events):
        occurred[:, k] = rng.random(n) < event.probability
        if event.cost_impact is not None:
            risk_cost[:, k] = np.where(occurred[:, k], event.cost_impact.sample(rng, n), 0.0)
        if event.delay_impact is not None:
            risk_delay[:, k] = np.where(occurred[:, k], event.delay_impact.sample(rng, n), 0.0)
            effective[:, act_index[event.activity]] += risk_delay[:, k]

    summary: dict[str, Any] = {
        "project": p.name,
        "note": p.note,
        "currency": p.currency,
        "time_unit": p.time_unit,
        "iterations": n,
        "seed": seed,
        "confidence": confidence,
    }

    # ---- cost results -----------------------------------------------------------
    total_cost: np.ndarray | None = None
    has_cost = n_cost > 0 or any(e.cost_impact is not None for e in p.risk_events)
    if has_cost:
        total_cost = cost.sum(axis=1) + risk_cost.sum(axis=1)
        base = p.base_cost
        at_conf = float(np.percentile(total_cost, confidence * 100.0))
        cost_summary: dict[str, Any] = _summary(total_cost)
        cost_summary.update(
            {
                "base_estimate": base,
                "budget": p.budget,
                "prob_exceed_budget": None if p.budget is None else float(np.mean(total_cost > p.budget)),
                "value_at_confidence": at_conf,
                "contingency": max(0.0, at_conf - base),
                "contingency_pct_of_base": (max(0.0, at_conf - base) / base * 100.0) if base > 0 else None,
            }
        )
        summary["cost"] = cost_summary
        inputs = [(c.id, c.name, "cost item", cost[:, j]) for j, c in enumerate(p.cost_items)]
        inputs += [
            (e.id, e.name, "risk event", risk_cost[:, k])
            for k, e in enumerate(p.risk_events)
            if e.cost_impact is not None
        ]
        summary["cost_sensitivity"] = _sensitivity(inputs, total_cost)

    # ---- schedule results -------------------------------------------------------
    duration: np.ndarray | None = None
    critical = np.empty((n, 0), dtype=bool)
    if n_act:
        preds = [[(act_index[pid], lag) for pid, lag in a.predecessors] for a in p.activities]
        duration, critical = critical_path(effective, preds, p.topological_order)
        base_durations = np.array([[a.duration.most_likely() for a in p.activities]])
        base_duration = float(critical_path(base_durations, preds, p.topological_order)[0][0])
        at_conf = float(np.percentile(duration, confidence * 100.0))
        sched: dict[str, Any] = _summary(duration)
        sched.update(
            {
                "base_estimate": base_duration,
                "deadline": p.deadline,
                "prob_exceed_deadline": None if p.deadline is None else float(np.mean(duration > p.deadline)),
                "value_at_confidence": at_conf,
                "contingency": max(0.0, at_conf - base_duration),
                "contingency_pct_of_base": (
                    max(0.0, at_conf - base_duration) / base_duration * 100.0 if base_duration > 0 else None
                ),
            }
        )
        summary["schedule"] = sched
        crit_index = critical.mean(axis=0)
        summary["criticality"] = [
            {
                "id": a.id,
                "name": a.name,
                "criticality_index": float(crit_index[j]),
                "mean_duration": float(effective[:, j].mean()),
            }
            for j, a in enumerate(p.activities)
        ]
        inputs = [(a.id, a.name, "activity", durations[:, j]) for j, a in enumerate(p.activities)]
        inputs += [
            (e.id, e.name, "risk event", risk_delay[:, k])
            for k, e in enumerate(p.risk_events)
            if e.delay_impact is not None
        ]
        summary["schedule_sensitivity"] = _sensitivity(inputs, duration)

    if total_cost is not None and duration is not None and p.budget is not None and p.deadline is not None:
        summary["prob_exceed_budget_or_deadline"] = float(
            np.mean((total_cost > p.budget) | (duration > p.deadline))
        )

    summary["risk_events"] = [
        {
            "id": e.id,
            "name": e.name,
            "probability": e.probability,
            "observed_frequency": float(occurred[:, k].mean()),
            "mean_cost_impact": float(risk_cost[:, k].mean()),
            "mean_delay_impact": float(risk_delay[:, k].mean()),
        }
        for k, e in enumerate(p.risk_events)
    ]

    return SimulationResult(
        project=p,
        iterations=n,
        seed=seed,
        confidence=confidence,
        total_cost=total_cost,
        duration=duration,
        cost_samples=cost,
        risk_cost_samples=risk_cost,
        risk_delay_samples=risk_delay,
        duration_samples=effective,
        critical=critical,
        summary=summary,
    )
