"""Plain-text report formatting."""

from __future__ import annotations

import math
from typing import Any

from .simulate import PERCENTILES, SimulationResult

__all__ = ["format_report"]

_WIDTH = 78


def _num(value: float | None, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:,.{decimals}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def _bar(rho: float, width: int = 20) -> str:
    if math.isnan(rho):
        return ""
    return ("+" if rho >= 0 else "-") * max(0, round(abs(rho) * width))


def _distribution_block(title: str, unit: str, stats: dict[str, Any], limit_key: str, exceed_key: str,
                        confidence: float) -> list[str]:
    limit_label = limit_key.capitalize()
    lines = [title + (f" ({unit})" if unit else ""), "-" * _WIDTH]
    lines.append(f"  Base estimate (most likely values) : {_num(stats['base_estimate']):>14}")
    lines.append(f"  Mean                               : {_num(stats['mean']):>14}")
    lines.append(f"  Standard deviation                 : {_num(stats['std']):>14}")
    for p in PERCENTILES:
        lines.append(f"  P{p:<34}: {_num(stats[f'p{p}']):>14}")
    if stats.get(limit_key) is not None:
        lines.append(f"  {limit_label:<35}: {_num(stats[limit_key]):>14}")
        lines.append(f"  Probability of exceeding {limit_key:<10}: {_pct(stats[exceed_key]):>14}")
    else:
        lines.append(f"  {limit_label:<35}: {'not specified':>14}")
    conf_label = f"P{confidence * 100:g}"
    lines.append(f"  Value at {conf_label + ' confidence':<26}: {_num(stats['value_at_confidence']):>14}")
    pct = stats.get("contingency_pct_of_base")
    suffix = f"  ({pct:.1f}% of base)" if pct is not None else ""
    lines.append(f"  Contingency required at {conf_label:<11}: {_num(stats['contingency']):>14}{suffix}")
    return lines


def _sensitivity_block(title: str, rows: list[dict[str, Any]]) -> list[str]:
    lines = [title, "-" * _WIDTH, f"  {'Rank':<5}{'Input':<38}{'Type':<12}{'Spearman':>9}  "]
    rank = 0
    for row in rows:
        rho = row["spearman"]
        if math.isnan(rho):
            lines.append(f"  {'-':<5}{row['name'][:37]:<38}{row['kind']:<12}{'n/a':>9}  (no variation)")
            continue
        rank += 1
        lines.append(f"  {rank:<5}{row['name'][:37]:<38}{row['kind']:<12}{rho:>+9.3f}  {_bar(rho)}")
    return lines


def format_report(result: SimulationResult) -> str:
    """Render a simulation result as a readable plain-text (ASCII) report."""
    s = result.summary
    lines = ["=" * _WIDTH, "MEGARISK - Monte Carlo cost and schedule risk assessment", "=" * _WIDTH]
    lines.append(f"Project    : {s['project']}")
    if s.get("note"):
        lines.append(f"Note       : {s['note']}")
    lines.append(f"Iterations : {s['iterations']:,}    Seed: {s['seed']}    Confidence level: {_pct(s['confidence'])}")
    lines.append("")

    if "cost" in s:
        lines += _distribution_block(
            "TOTAL COST", s["currency"], s["cost"], "budget", "prob_exceed_budget", s["confidence"]
        )
        lines.append("")
    if "schedule" in s:
        lines += _distribution_block(
            "COMPLETION DURATION", s["time_unit"], s["schedule"], "deadline", "prob_exceed_deadline",
            s["confidence"],
        )
        lines.append("")
    if "prob_exceed_budget_or_deadline" in s:
        lines.append(
            f"Probability of exceeding budget OR deadline: {_pct(s['prob_exceed_budget_or_deadline'])}"
        )
        lines.append("")
    if s.get("cost_sensitivity"):
        lines += _sensitivity_block(
            "COST SENSITIVITY (Spearman rank correlation with total cost)", s["cost_sensitivity"]
        )
        lines.append("")
    if s.get("criticality"):
        lines += ["SCHEDULE CRITICALITY INDEX (share of iterations on the critical path)", "-" * _WIDTH]
        lines.append(f"  {'Activity':<43}{'Criticality':>12}{'Mean duration':>16}")
        for row in s["criticality"]:
            lines.append(
                f"  {row['name'][:42]:<43}{_pct(row['criticality_index']):>12}{_num(row['mean_duration']):>16}"
            )
        lines.append("")
    if s.get("schedule_sensitivity"):
        lines += _sensitivity_block(
            "SCHEDULE SENSITIVITY (Spearman rank correlation with completion duration)",
            s["schedule_sensitivity"],
        )
        lines.append("")
    if s.get("risk_events"):
        lines += ["RISK EVENTS", "-" * _WIDTH]
        lines.append(f"  {'Event':<36}{'P(input)':>9}{'Observed':>10}{'Mean cost':>11}{'Mean delay':>11}")
        for row in s["risk_events"]:
            lines.append(
                f"  {row['name'][:35]:<36}{_pct(row['probability']):>9}{_pct(row['observed_frequency']):>10}"
                f"{_num(row['mean_cost_impact'], 2):>11}{_num(row['mean_delay_impact'], 1):>11}"
            )
        lines.append("  (mean impacts are averaged over all iterations, including non-occurrence)")
        lines.append("")
    lines.append("=" * _WIDTH)
    return "\n".join(line.rstrip() for line in lines)
