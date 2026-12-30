"""Project data model: loading and validating a JSON project definition."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .distributions import Distribution, DistributionError, parse_distribution

__all__ = [
    "Activity",
    "CostItem",
    "Project",
    "ProjectError",
    "RiskEvent",
    "load_project",
    "project_from_dict",
    "spearman_to_pearson",
]


class ProjectError(ValueError):
    """Raised when a project definition is invalid."""


@dataclass(frozen=True)
class CostItem:
    """A cost line item with an uncertain value."""

    id: str
    name: str
    distribution: Distribution
    base: float  # deterministic base estimate (most likely value unless overridden)


@dataclass(frozen=True)
class Activity:
    """A schedule activity with finish-to-start predecessors.

    ``predecessors`` is a tuple of ``(activity_id, lag)`` pairs; the activity
    cannot start before ``finish(predecessor) + lag``.
    """

    id: str
    name: str
    duration: Distribution
    predecessors: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class RiskEvent:
    """A discrete risk event that occurs with a given probability."""

    id: str
    name: str
    probability: float
    cost_impact: Distribution | None = None
    delay_impact: Distribution | None = None
    activity: str | None = None  # activity delayed when the event occurs


@dataclass(frozen=True)
class Project:
    """A validated project definition ready for simulation."""

    name: str
    cost_items: tuple[CostItem, ...]
    activities: tuple[Activity, ...]
    risk_events: tuple[RiskEvent, ...]
    note: str = ""
    currency: str = ""
    time_unit: str = ""
    budget: float | None = None
    deadline: float | None = None
    #: Target Spearman rank-correlation matrix of the cost items (or ``None``).
    correlation: np.ndarray | None = field(default=None, compare=False)
    #: Activity indices in a valid topological order.
    topological_order: tuple[int, ...] = ()

    @property
    def base_cost(self) -> float:
        """Sum of the base estimates of all cost items (risk events excluded)."""
        return float(sum(item.base for item in self.cost_items))


# --------------------------------------------------------------------------- helpers
def _require_mapping(obj: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ProjectError(f"{where}: expected an object, got {type(obj).__name__}")
    return obj


def _require_list(obj: Any, where: str) -> Sequence[Any]:
    if not isinstance(obj, (list, tuple)):
        raise ProjectError(f"{where}: expected a list, got {type(obj).__name__}")
    return obj


def _require_id(obj: Mapping[str, Any], where: str) -> str:
    ident = obj.get("id")
    if not isinstance(ident, str) or not ident.strip():
        raise ProjectError(f"{where}: missing or empty string field 'id'")
    return ident


def _optional_number(obj: Mapping[str, Any], key: str, where: str) -> float | None:
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ProjectError(f"{where}: field '{key}' must be a finite number, got {value!r}")
    return float(value)


def _dist(spec: Any, where: str) -> Distribution:
    try:
        return parse_distribution(spec, where)
    except DistributionError as exc:
        raise ProjectError(str(exc)) from exc


def _check_unique(ids: Sequence[str], kind: str) -> None:
    seen: set[str] = set()
    for ident in ids:
        if ident in seen:
            raise ProjectError(f"duplicate {kind} id '{ident}'")
        seen.add(ident)


def spearman_to_pearson(rho_s: np.ndarray | float) -> np.ndarray | float:
    """Pearson correlation of a bivariate normal with Spearman correlation ``rho_s``.

    ``r = 2 sin(pi * rho_s / 6)``.
    """
    return 2.0 * np.sin(np.pi * np.asarray(rho_s, dtype=float) / 6.0)


def _topological_order(activities: Sequence[Activity]) -> tuple[int, ...]:
    index = {a.id: i for i, a in enumerate(activities)}
    indegree = [len(a.predecessors) for a in activities]
    successors: list[list[int]] = [[] for _ in activities]
    for i, act in enumerate(activities):
        for pred, _lag in act.predecessors:
            successors[index[pred]].append(i)
    ready = [i for i, d in enumerate(indegree) if d == 0]
    order: list[int] = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for succ in successors[node]:
            indegree[succ] -= 1
            if indegree[succ] == 0:
                ready.append(succ)
    if len(order) != len(activities):
        cyclic = sorted(a.id for i, a in enumerate(activities) if i not in set(order))
        raise ProjectError(f"schedule precedence links contain a cycle involving activities: {cyclic}")
    return tuple(order)


# --------------------------------------------------------------------------- parsing
def _parse_cost_items(raw: Any) -> tuple[CostItem, ...]:
    items: list[CostItem] = []
    for i, entry in enumerate(_require_list(raw, "cost_items")):
        where = f"cost_items[{i}]"
        entry = _require_mapping(entry, where)
        ident = _require_id(entry, where)
        where = f"{where} '{ident}'"
        if "distribution" not in entry:
            raise ProjectError(f"{where}: missing required field 'distribution'")
        dist = _dist(entry["distribution"], f"{where} distribution")
        base = _optional_number(entry, "base", where)
        items.append(
            CostItem(
                id=ident,
                name=str(entry.get("name", ident)),
                distribution=dist,
                base=dist.most_likely() if base is None else base,
            )
        )
    _check_unique([c.id for c in items], "cost item")
    return tuple(items)


def _parse_activities(raw: Any) -> tuple[Activity, ...]:
    activities: list[Activity] = []
    for i, entry in enumerate(_require_list(raw, "activities")):
        where = f"activities[{i}]"
        entry = _require_mapping(entry, where)
        ident = _require_id(entry, where)
        where = f"{where} '{ident}'"
        if "duration" not in entry:
            raise ProjectError(f"{where}: missing required field 'duration'")
        duration = _dist(entry["duration"], f"{where} duration")
        if duration.lower_bound() < 0:
            raise ProjectError(f"{where}: duration cannot be negative ({duration.describe()})")
        preds: list[tuple[str, float]] = []
        for j, pred in enumerate(_require_list(entry.get("predecessors", []), f"{where} predecessors")):
            pwhere = f"{where} predecessors[{j}]"
            if isinstance(pred, str):
                preds.append((pred, 0.0))
                continue
            pred = _require_mapping(pred, pwhere)
            pid = pred.get("activity")
            if not isinstance(pid, str):
                raise ProjectError(
                    f"{pwhere}: expected an activity id string or an object "
                    '{"activity": id, "lag": number}'
                )
            lag = _optional_number(pred, "lag", pwhere) or 0.0
            if lag < 0:
                raise ProjectError(f"{pwhere}: negative lags (leads) are not supported (got {lag:g})")
            preds.append((pid, lag))
        activities.append(
            Activity(id=ident, name=str(entry.get("name", ident)), duration=duration, predecessors=tuple(preds))
        )
    _check_unique([a.id for a in activities], "activity")
    known = {a.id for a in activities}
    for act in activities:
        pred_ids = [p for p, _ in act.predecessors]
        _check_unique(pred_ids, f"predecessor (of activity '{act.id}')")
        for pid in pred_ids:
            if pid not in known:
                raise ProjectError(f"activity '{act.id}': unknown predecessor '{pid}'")
            if pid == act.id:
                raise ProjectError(f"activity '{act.id}' lists itself as a predecessor")
    return tuple(activities)


def _parse_risk_events(raw: Any, activity_ids: set[str]) -> tuple[RiskEvent, ...]:
    events: list[RiskEvent] = []
    for i, entry in enumerate(_require_list(raw, "risk_events")):
        where = f"risk_events[{i}]"
        entry = _require_mapping(entry, where)
        ident = _require_id(entry, where)
        where = f"{where} '{ident}'"
        prob = _optional_number(entry, "probability", where)
        if prob is None or not 0.0 <= prob <= 1.0:
            raise ProjectError(f"{where}: 'probability' is required and must lie in [0, 1]")
        cost = _dist(entry["cost_impact"], f"{where} cost_impact") if entry.get("cost_impact") is not None else None
        delay = (
            _dist(entry["delay_impact"], f"{where} delay_impact") if entry.get("delay_impact") is not None else None
        )
        if cost is None and delay is None:
            raise ProjectError(f"{where}: at least one of 'cost_impact' or 'delay_impact' is required")
        activity = entry.get("activity")
        if delay is not None:
            if delay.lower_bound() < 0:
                raise ProjectError(f"{where}: delay_impact cannot be negative ({delay.describe()})")
            if not isinstance(activity, str):
                raise ProjectError(f"{where}: 'activity' (the delayed activity id) is required with 'delay_impact'")
            if activity not in activity_ids:
                raise ProjectError(f"{where}: unknown affected activity '{activity}'")
        elif activity is not None and activity not in activity_ids:
            raise ProjectError(f"{where}: unknown affected activity '{activity}'")
        events.append(
            RiskEvent(
                id=ident,
                name=str(entry.get("name", ident)),
                probability=prob,
                cost_impact=cost,
                delay_impact=delay,
                activity=activity if isinstance(activity, str) else None,
            )
        )
    _check_unique([e.id for e in events], "risk event")
    return tuple(events)


def _parse_correlations(raw: Any, cost_items: Sequence[CostItem]) -> np.ndarray | None:
    entries = _require_list(raw, "correlations")
    if not entries:
        return None
    index = {c.id: i for i, c in enumerate(cost_items)}
    n = len(cost_items)
    matrix = np.eye(n)
    seen: set[frozenset[str]] = set()
    for i, entry in enumerate(entries):
        where = f"correlations[{i}]"
        entry = _require_mapping(entry, where)
        pair = entry.get("items")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(p, str) for p in pair):
            raise ProjectError(f"{where}: 'items' must be a list of exactly two cost item ids")
        a, b = pair
        for ident in (a, b):
            if ident not in index:
                raise ProjectError(f"{where}: unknown cost item '{ident}'")
        if a == b:
            raise ProjectError(f"{where}: a cost item cannot be correlated with itself ('{a}')")
        key = frozenset((a, b))
        if key in seen:
            raise ProjectError(f"{where}: correlation between '{a}' and '{b}' is specified more than once")
        seen.add(key)
        rho = _optional_number(entry, "rho", where)
        if rho is None or not -1.0 < rho < 1.0:
            raise ProjectError(f"{where}: 'rho' is required and must lie strictly between -1 and 1")
        matrix[index[a], index[b]] = matrix[index[b], index[a]] = rho
    min_eig = float(np.linalg.eigvalsh(spearman_to_pearson(matrix)).min())
    if min_eig <= 1e-10:
        raise ProjectError(
            "correlations: the implied correlation matrix is not positive definite "
            f"(smallest eigenvalue {min_eig:.4g}); the pairwise correlations are mutually "
            "inconsistent - reduce their magnitude or specify the missing pairs"
        )
    return matrix


def project_from_dict(data: Mapping[str, Any]) -> Project:
    """Build a validated :class:`Project` from a decoded JSON object.

    Raises
    ------
    ProjectError
        With a message naming the offending field when the definition is invalid.
    """
    data = _require_mapping(data, "project")
    known = {
        "name", "note", "currency", "time_unit", "budget", "deadline",
        "cost_items", "correlations", "activities", "risk_events",
    }
    unknown = sorted(set(data) - known)
    if unknown:
        raise ProjectError(f"project: unknown top-level field(s) {unknown}; allowed: {sorted(known)}")

    cost_items = _parse_cost_items(data.get("cost_items", []))
    activities = _parse_activities(data.get("activities", []))
    if not cost_items and not activities:
        raise ProjectError("project: define at least one entry in 'cost_items' or 'activities'")
    risk_events = _parse_risk_events(data.get("risk_events", []), {a.id for a in activities})
    correlation = _parse_correlations(data.get("correlations", []), cost_items)

    budget = _optional_number(data, "budget", "project")
    deadline = _optional_number(data, "deadline", "project")
    if deadline is not None and deadline < 0:
        raise ProjectError("project: 'deadline' cannot be negative")

    return Project(
        name=str(data.get("name", "Unnamed project")),
        note=str(data.get("note", "")),
        currency=str(data.get("currency", "")),
        time_unit=str(data.get("time_unit", "")),
        budget=budget,
        deadline=deadline,
        cost_items=cost_items,
        activities=activities,
        risk_events=risk_events,
        correlation=correlation,
        topological_order=_topological_order(activities),
    )


def load_project(path: str | Path) -> Project:
    """Read and validate a JSON project file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProjectError(f"cannot read project file '{path}': {exc.strerror or exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProjectError(f"'{path}' is not valid JSON: {exc}") from exc
    return project_from_dict(data)
