"""Tests for megarisk, including checks against analytic / hand-computed results."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from megarisk import (
    ProjectError,
    critical_path,
    load_project,
    parse_distribution,
    project_from_dict,
    rankdata,
    run_simulation,
    spearman,
)
from megarisk.cli import main
from megarisk.distributions import DistributionError
from megarisk.simulate import induce_rank_correlation

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "mixed_use_tower.json"
N = 200_000


def _sample(spec, n=N, seed=1):
    return parse_distribution(spec).sample(np.random.default_rng(seed), n)


# ------------------------------------------------------------------ distributions
def test_triangular_mean_and_variance_match_analytic():
    x = _sample({"type": "triangular", "min": 10, "mode": 20, "max": 60})
    assert x.mean() == pytest.approx((10 + 20 + 60) / 3, rel=2e-3)  # analytic mean = 30
    analytic_var = (10**2 + 20**2 + 60**2 - 10 * 20 - 10 * 60 - 20 * 60) / 18
    assert x.var() == pytest.approx(analytic_var, rel=1e-2)
    assert x.min() >= 10 and x.max() <= 60


def test_pert_mean_matches_analytic_and_distribution_properties():
    dist = parse_distribution({"type": "pert", "min": 100, "mode": 130, "max": 220})
    x = dist.sample(np.random.default_rng(2), N)
    assert dist.mean() == pytest.approx((100 + 4 * 130 + 220) / 6)  # = 140
    assert x.mean() == pytest.approx(140.0, rel=2e-3)
    assert x.var() == pytest.approx(dist.variance(), rel=1.5e-2)
    assert x.min() >= 100 and x.max() <= 220


def test_lognormal_mean_sd_parameterisation():
    dist = parse_distribution({"type": "lognormal", "mean": 50, "sd": 10})
    x = dist.sample(np.random.default_rng(3), N)
    assert dist.mean() == pytest.approx(50.0)
    assert math.sqrt(dist.variance()) == pytest.approx(10.0)
    assert x.mean() == pytest.approx(50.0, rel=3e-3)
    assert x.std() == pytest.approx(10.0, rel=2e-2)
    # equivalent mu/sigma form gives identical parameters
    mu, sigma = dist.params["mu"], dist.params["sigma"]
    assert parse_distribution({"type": "lognormal", "mu": mu, "sigma": sigma}) == dist


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "triangular", "min": 5, "mode": 4, "max": 9},  # mode below min
        {"type": "triangular", "min": 5, "mode": 5, "max": 5},  # degenerate
        {"type": "pert", "min": 1, "mode": 2, "max": 3, "lambda": 0},
        {"type": "uniform", "min": 3, "max": 1},
        {"type": "lognormal", "mean": 10},  # missing sd
        {"type": "lognormal", "mean": 10, "sd": 2, "mu": 1, "sigma": 1},
        {"type": "weibull", "shape": 2},
        {"type": "fixed", "value": "ten"},
        {"type": "triangular", "min": 1, "mode": 2, "max": 3, "peak": 2},  # unknown key
    ],
)
def test_invalid_distribution_specs_are_rejected(spec):
    with pytest.raises(DistributionError):
        parse_distribution(spec)


# -------------------------------------------------------------------- rank helpers
def test_rankdata_and_spearman_hand_values():
    assert rankdata(np.array([10.0, 20.0, 10.0, 30.0])).tolist() == [1.5, 3.0, 1.5, 4.0]
    assert spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 100]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
    # classic hand example: d = (0, 1, -1, 1, -1) -> rho = 1 - 6*4 / (5*24) = 0.8
    assert spearman([1, 2, 3, 4, 5], [1, 3, 2, 5, 4]) == pytest.approx(0.8)
    assert math.isnan(spearman([1, 2, 3], [7, 7, 7]))


# ------------------------------------------------------------------------ schedule
def _schedule_project(durations: dict[str, float]):
    """A -> (B, C) -> D network with fixed durations."""
    return project_from_dict(
        {
            "name": "cpm",
            "activities": [
                {"id": "A", "duration": durations["A"]},
                {"id": "B", "duration": durations["B"], "predecessors": ["A"]},
                {"id": "C", "duration": durations["C"], "predecessors": ["A"]},
                {"id": "D", "duration": durations["D"], "predecessors": ["B", {"activity": "C", "lag": 2}]},
            ],
        }
    )


def test_deterministic_critical_path_matches_hand_calculation():
    # Paths: A-B-D = 3 + 5 + 4 = 12 ; A-C-(lag 2)-D = 3 + 2 + 2 + 4 = 11
    project = _schedule_project({"A": 3, "B": 5, "C": 2, "D": 4})
    result = run_simulation(project, iterations=50, seed=0)
    assert np.allclose(result.duration, 12.0)
    crit = {row["id"]: row["criticality_index"] for row in result.summary["criticality"]}
    assert crit == {"A": 1.0, "B": 1.0, "C": 0.0, "D": 1.0}
    assert result.summary["schedule"]["base_estimate"] == pytest.approx(12.0)
    assert "cost" not in result.summary  # schedule-only project


def test_critical_path_function_handles_ties_and_merges():
    durations = np.array([[2.0, 3.0, 3.0, 1.0], [2.0, 1.0, 6.0, 1.0]])
    preds = [[], [(0, 0.0)], [(0, 0.0)], [(1, 0.0), (2, 0.0)]]
    finish, critical = critical_path(durations, preds, [0, 1, 2, 3])
    assert finish.tolist() == [6.0, 9.0]
    assert critical[0].tolist() == [True, True, True, True]  # tie: both branches critical
    assert critical[1].tolist() == [True, False, True, True]


def test_parallel_identical_activities_are_each_critical_about_half_the_time():
    dist = {"type": "triangular", "min": 10, "mode": 20, "max": 30}
    project = project_from_dict(
        {"activities": [{"id": "X", "duration": dist}, {"id": "Y", "duration": dist}]}
    )
    result = run_simulation(project, iterations=40_000, seed=5)
    crit = [row["criticality_index"] for row in result.summary["criticality"]]
    assert crit[0] == pytest.approx(0.5, abs=0.02)
    assert crit[0] + crit[1] == pytest.approx(1.0, abs=1e-9)  # continuous durations: no ties
    # E[max of two iid] exceeds the single-activity mean ("merge bias")
    assert result.duration.mean() > 20.0 + 1.0


# ---------------------------------------------------------------------------- cost
def test_fixed_inputs_give_exact_totals_and_zero_contingency():
    project = project_from_dict(
        {
            "budget": 100,
            "cost_items": [
                {"id": "a", "distribution": {"type": "fixed", "value": 40}},
                {"id": "b", "distribution": 35.5},
            ],
            "risk_events": [{"id": "r", "probability": 1.0, "cost_impact": 4.5}],
        }
    )
    result = run_simulation(project, iterations=100, seed=0)
    assert np.allclose(result.total_cost, 80.0)
    cost = result.summary["cost"]
    assert cost["p10"] == cost["p90"] == pytest.approx(80.0)
    assert cost["base_estimate"] == pytest.approx(75.5)
    assert cost["contingency"] == pytest.approx(4.5)
    assert cost["prob_exceed_budget"] == 0.0


def test_uniform_cost_exceedance_probability_and_contingency_are_analytic():
    project = project_from_dict(
        {"budget": 175, "cost_items": [{"id": "u", "distribution": {"type": "uniform", "min": 100, "max": 200}}]}
    )
    result = run_simulation(project, iterations=N, seed=7, confidence=0.9)
    cost = result.summary["cost"]
    assert cost["prob_exceed_budget"] == pytest.approx(0.25, abs=0.005)  # P(U > 175) = 0.25
    assert cost["p50"] == pytest.approx(150.0, abs=0.5)
    assert cost["value_at_confidence"] == pytest.approx(190.0, abs=0.5)  # P90 of U(100, 200)
    assert cost["contingency"] == pytest.approx(190.0 - 150.0, abs=0.5)  # base = midpoint


def test_risk_event_expected_cost_and_delay():
    project = project_from_dict(
        {
            "cost_items": [{"id": "base", "distribution": 100}],
            "activities": [{"id": "A", "duration": 10}],
            "risk_events": [
                {"id": "r", "probability": 0.3, "cost_impact": 20, "delay_impact": 5, "activity": "A"}
            ],
        }
    )
    result = run_simulation(project, iterations=N, seed=11)
    assert result.total_cost.mean() == pytest.approx(100 + 0.3 * 20, abs=0.1)
    assert result.duration.mean() == pytest.approx(10 + 0.3 * 5, abs=0.03)
    assert set(np.unique(result.total_cost)) == {100.0, 120.0}
    # cost and delay stem from the same occurrence
    assert np.array_equal(result.total_cost > 100, result.duration > 10)
    assert result.summary["risk_events"][0]["observed_frequency"] == pytest.approx(0.3, abs=0.005)


def test_rank_correlation_hits_target_and_preserves_marginals():
    rng = np.random.default_rng(21)
    independent = np.column_stack([rng.triangular(0, 1, 5, 50_000), rng.lognormal(0, 1, 50_000)])
    target = np.array([[1.0, 0.7], [0.7, 1.0]])
    correlated = induce_rank_correlation(independent, target, rng)
    assert spearman(correlated[:, 0], correlated[:, 1]) == pytest.approx(0.7, abs=0.01)
    for j in range(2):  # same values, different pairing
        assert np.array_equal(np.sort(correlated[:, j]), np.sort(independent[:, j]))


def test_positive_correlation_widens_total_cost_distribution():
    items = [
        {"id": "a", "distribution": {"type": "triangular", "min": 80, "mode": 100, "max": 150}},
        {"id": "b", "distribution": {"type": "triangular", "min": 80, "mode": 100, "max": 150}},
    ]
    independent = run_simulation(project_from_dict({"cost_items": items}), 50_000, seed=3)
    correlated = run_simulation(
        project_from_dict({"cost_items": items, "correlations": [{"items": ["a", "b"], "rho": 0.8}]}),
        50_000,
        seed=3,
    )
    assert correlated.total_cost.mean() == pytest.approx(independent.total_cost.mean(), rel=5e-3)
    assert correlated.total_cost.std() > 1.25 * independent.total_cost.std()
    assert correlated.summary["cost"]["p90"] > independent.summary["cost"]["p90"]


def test_sensitivity_ranks_the_widest_input_first():
    project = project_from_dict(
        {
            "cost_items": [
                {"id": "narrow", "distribution": {"type": "uniform", "min": 99, "max": 101}},
                {"id": "wide", "distribution": {"type": "uniform", "min": 50, "max": 150}},
                {"id": "const", "distribution": 10},
            ]
        }
    )
    rows = run_simulation(project, 20_000, seed=9).summary["cost_sensitivity"]
    assert [r["id"] for r in rows] == ["wide", "narrow", "const"]
    assert rows[0]["spearman"] > 0.99
    assert math.isnan(rows[2]["spearman"])


# ----------------------------------------------------------------- reproducibility
def test_same_seed_reproduces_and_different_seed_differs():
    project = load_project(EXAMPLE)
    a = run_simulation(project, 2_000, seed=42)
    b = run_simulation(project, 2_000, seed=42)
    c = run_simulation(project, 2_000, seed=43)
    assert np.array_equal(a.total_cost, b.total_cost)
    assert np.array_equal(a.duration, b.duration)
    assert a.to_dict() == b.to_dict()
    assert not np.array_equal(a.total_cost, c.total_cost)


# ---------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "data, message",
    [
        ({}, "at least one"),
        ({"cost_items": [{"id": "a", "distribution": 1}, {"id": "a", "distribution": 2}]}, "duplicate"),
        ({"activities": [{"id": "A", "duration": 1, "predecessors": ["Z"]}]}, "unknown predecessor"),
        (
            {
                "activities": [
                    {"id": "A", "duration": 1, "predecessors": ["B"]},
                    {"id": "B", "duration": 1, "predecessors": ["A"]},
                ]
            },
            "cycle",
        ),
        ({"activities": [{"id": "A", "duration": {"type": "uniform", "min": -5, "max": 5}}]}, "negative"),
        (
            {"cost_items": [{"id": "a", "distribution": 1}], "risk_events": [{"id": "r", "probability": 1.5, "cost_impact": 1}]},
            "probability",
        ),
        (
            {"cost_items": [{"id": "a", "distribution": 1}], "risk_events": [{"id": "r", "probability": 0.5, "delay_impact": 3}]},
            "activity",
        ),
        (
            {"cost_items": [{"id": "a", "distribution": 1}], "correlations": [{"items": ["a", "zzz"], "rho": 0.2}]},
            "unknown cost item",
        ),
        ({"cost_items": [{"id": "a", "distribution": 1}], "bugdet": 5}, "unknown top-level"),
    ],
)
def test_invalid_projects_raise_helpful_errors(data, message):
    with pytest.raises(ProjectError, match=message):
        project_from_dict(data)


def test_inconsistent_correlation_matrix_is_rejected():
    tri = {"type": "triangular", "min": 1, "mode": 2, "max": 4}
    data = {
        "cost_items": [{"id": i, "distribution": tri} for i in "abc"],
        "correlations": [
            {"items": ["a", "b"], "rho": 0.95},
            {"items": ["b", "c"], "rho": 0.95},
            {"items": ["a", "c"], "rho": -0.95},
        ],
    }
    with pytest.raises(ProjectError, match="positive definite"):
        project_from_dict(data)


def test_run_simulation_argument_validation():
    project = project_from_dict({"cost_items": [{"id": "a", "distribution": 1}]})
    with pytest.raises(ValueError, match="iterations"):
        run_simulation(project, iterations=1)
    with pytest.raises(ValueError, match="confidence"):
        run_simulation(project, confidence=1.0)


# ----------------------------------------------------------------------------- CLI
def test_cli_run_writes_json_and_csv(tmp_path, capsys):
    json_path, csv_path = tmp_path / "out.json", tmp_path / "samples.csv"
    code = main(
        ["run", str(EXAMPLE), "--iterations", "500", "--seed", "42", "--json", str(json_path), "--csv", str(csv_path)]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "TOTAL COST" in out and "SCHEDULE CRITICALITY INDEX" in out
    out.encode("ascii")  # report is plain ASCII

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert summary["iterations"] == 500 and summary["seed"] == 42
    assert summary["cost"]["p10"] <= summary["cost"]["p50"] <= summary["cost"]["p80"] <= summary["cost"]["p90"]
    assert 0.0 <= summary["schedule"]["prob_exceed_deadline"] <= 1.0

    with open(csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][:3] == ["iteration", "total_cost", "project_duration"]
    assert len(rows) == 501
    header = rows[0]
    cost_cols = [i for i, h in enumerate(header) if h.startswith(("cost:", "risk_cost:"))]
    first = rows[1]
    assert sum(float(first[i]) for i in cost_cols) == pytest.approx(float(first[1]))


def test_cli_reports_errors_with_exit_code_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"cost_items": [{"id": "a", "distribution": {"type": "triangular", "min": 3, "mode": 2, "max": 9}}]}')
    assert main(["run", str(bad)]) == 2
    assert "min <= mode <= max" in capsys.readouterr().err
    assert main(["validate", str(tmp_path / "missing.json")]) == 2
    assert main(["validate", str(EXAMPLE)]) == 0
