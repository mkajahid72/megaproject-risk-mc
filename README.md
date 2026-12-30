# megaproject-risk-mc

Monte Carlo cost and schedule risk assessment for mega real estate projects.

`megarisk` is a small Python package and command-line tool. You describe a
project in a JSON file — cost line items, schedule activities with precedence
links, and discrete risk events, each with a probability distribution — and it
simulates the project many times to answer questions such as:

- What are the P10 / P50 / P80 / P90 total cost and completion duration?
- How likely is the project to exceed its budget or its deadline?
- How much contingency is needed to reach a chosen confidence level?
- Which inputs drive the cost and schedule risk?
- Which activities are most often on the critical path?

The only runtime dependency is `numpy`.

## The problem it addresses

Large real estate developments — towers, mixed-use districts, industrial parks,
economic zones — are routinely planned around single-point ("most likely")
estimates. Single-point estimates hide the spread of possible outcomes, ignore
the fact that cost items tend to overrun together, and understate schedule
duration wherever parallel work streams merge. The consequences are familiar:
delays, cost overruns, under-funded contingencies and feasibility studies that
looked sound on paper. Quantitative risk analysis replaces the single number
with a distribution, so that budgets, deadlines and contingencies can be set at
an explicit level of confidence.

## Background

This tool implements methods discussed in the author's article *"Quantitative
Risk Assessment of Mega Real Estate Projects: A Monte Carlo Simulation
Approach"* (Journal of Sustainable Development and Policy, 2022).

Related work by the author: *"An AI-Enhanced Probabilistic Risk Screening Tool
for Industrial Megasites and Large-Scale Real Estate Developments"* (American
Journal of Data Science and Analytics, 2026).

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/mkajahid72/megaproject-risk-mc.git
cd megaproject-risk-mc
pip install -e .
```

To run the tests: `pip install -e ".[test]"` and then `pytest`.

## Quickstart

The repository ships one example, `examples/mixed_use_tower.json`. **It is
synthetic, illustrative data**: every figure was invented to demonstrate the
input format and does not describe any real project.

```bash
megarisk run examples/mixed_use_tower.json --iterations 20000 --seed 42
```

Output of that command:

```text
==============================================================================
MEGARISK - Monte Carlo cost and schedule risk assessment
==============================================================================
Project    : Illustrative mixed-use tower (synthetic example)
Note       : SYNTHETIC, ILLUSTRATIVE DATA ONLY - all figures are invented to demonstrate the input format and do not describe any real project.
Iterations : 20,000    Seed: 42    Confidence level: 80.0%

TOTAL COST (USD million)
------------------------------------------------------------------------------
  Base estimate (most likely values) :          359.3
  Mean                               :          378.2
  Standard deviation                 :           16.9
  P10                                :          357.0
  P50                                :          377.4
  P80                                :          392.4
  P90                                :          400.7
  Budget                             :          385.0
  Probability of exceeding budget    :          33.0%
  Value at P80 confidence            :          392.4
  Contingency required at P80        :           33.1  (9.2% of base)

COMPLETION DURATION (days)
------------------------------------------------------------------------------
  Base estimate (most likely values) :        1,140.0
  Mean                               :        1,273.9
  Standard deviation                 :           65.3
  P10                                :        1,192.5
  P50                                :        1,270.3
  P80                                :        1,328.7
  P90                                :        1,360.7
  Deadline                           :        1,250.0
  Probability of exceeding deadline  :          62.3%
  Value at P80 confidence            :        1,328.7
  Contingency required at P80        :          188.7  (16.6% of base)

Probability of exceeding budget OR deadline: 73.9%

COST SENSITIVITY (Spearman rank correlation with total cost)
------------------------------------------------------------------------------
  Rank Input                                 Type         Spearman
  1    Superstructure                        cost item      +0.707  ++++++++++++++
  2    MEP services                          cost item      +0.518  ++++++++++
  3    Facade and envelope                   cost item      +0.505  ++++++++++
  4    Substructure and foundations          cost item      +0.348  +++++++
  5    Financing costs                       cost item      +0.334  +++++++
  6    Interior fit-out                      cost item      +0.283  ++++++
  7    Main contractor default               risk event     +0.220  ++++
  8    Steel price shock                     risk event     +0.215  ++++
  9    Unforeseen ground conditions          risk event     +0.164  +++
  10   Professional fees                     cost item      +0.110  ++
  -    Land and site preparation             cost item         n/a  (no variation)
  -    Permits and statutory charges         cost item         n/a  (no variation)

SCHEDULE CRITICALITY INDEX (share of iterations on the critical path)
------------------------------------------------------------------------------
  Activity                                    Criticality   Mean duration
  Design development                               100.0%           197.0
  Permits and approvals                            100.0%           122.3
  Excavation and foundations                       100.0%           176.8
  Superstructure - podium and lower floors         100.0%           208.2
  Superstructure - upper floors                      7.4%           235.7
  Facade installation                               48.0%           250.1
  MEP installation                                  44.6%           268.4
  Interior fit-out works                           100.0%           216.7
  Testing, commissioning and handover              100.0%            68.5

SCHEDULE SENSITIVITY (Spearman rank correlation with completion duration)
------------------------------------------------------------------------------
  Rank Input                                 Type         Spearman
  1    Regulatory approval delay             risk event     +0.453  +++++++++
  2    Design development                    activity       +0.362  +++++++
  3    Permits and approvals                 activity       +0.354  +++++++
  4    Interior fit-out works                activity       +0.348  +++++++
  5    Unforeseen ground conditions          risk event     +0.274  +++++
  6    Excavation and foundations            activity       +0.273  +++++
  7    Superstructure - podium and lower flo activity       +0.232  +++++
  8    Main contractor default               risk event     +0.185  ++++
  9    Facade installation                   activity       +0.172  +++
  10   Testing, commissioning and handover   activity       +0.163  +++
  11   MEP installation                      activity       +0.134  +++
  12   Superstructure - upper floors         activity       +0.015

RISK EVENTS
------------------------------------------------------------------------------
  Event                                P(input)  Observed  Mean cost Mean delay
  Unforeseen ground conditions            25.0%     24.9%       1.57       10.0
  Regulatory approval delay               30.0%     30.5%       0.00       18.9
  Steel price shock                       15.0%     14.9%       1.49        0.0
  Main contractor default                  5.0%      5.3%       0.93        5.8
  (mean impacts are averaged over all iterations, including non-occurrence)

==============================================================================
```

Reading the example: the sum of most-likely costs (359.3) sits near the 10th
percentile of the simulated distribution, so a budget set at the "base
estimate" would be exceeded roughly nine times out of ten in this synthetic
case; and the deterministic critical-path duration (1,140 days) is well below
even the P10 duration because of right-skewed inputs, risk events and the
merging of three parallel work streams before fit-out.

Exact figures depend on the numpy version's random generator; with the same
seed, inputs and numpy version the results are reproducible.

### Command-line options

```text
megarisk run PROJECT.json [--iterations N] [--seed S] [--confidence C]
                          [--json OUT.json] [--csv SAMPLES.csv] [--quiet]
megarisk validate PROJECT.json
```

| Option | Meaning |
| --- | --- |
| `--iterations`, `-n` | Number of Monte Carlo iterations (default 10000). |
| `--seed` | Integer seed for reproducible results. |
| `--confidence` | Confidence level in (0, 1) for the contingency calculation (default 0.80). |
| `--json PATH` | Also write the summary results as JSON. |
| `--csv PATH` | Also write per-iteration samples (totals, every cost item, risk impact and activity duration). |
| `--quiet`, `-q` | Suppress the text report. |

### Python API

```python
from megarisk import load_project, run_simulation, format_report

project = load_project("examples/mixed_use_tower.json")
result = run_simulation(project, iterations=20_000, seed=42, confidence=0.80)

print(format_report(result))
result.summary["cost"]["p80"]        # summary statistics (dict)
result.total_cost, result.duration   # raw numpy sample arrays
```

## Methods

**Sampling.** Each iteration draws one value for every cost item, activity
duration and risk event, using `numpy.random.default_rng(seed)`.

| Distribution | Parameters | Definition |
| --- | --- | --- |
| `fixed` | `value` | Constant. |
| `uniform` | `min`, `max` | Uniform on [a, b]; mean (a + b) / 2. |
| `triangular` | `min`, `mode`, `max` | Triangular on [a, b] with mode m; mean (a + m + b) / 3. |
| `pert` | `min`, `mode`, `max`, optional `lambda` (default 4) | X = a + (b − a) · Beta(α, β) with α = 1 + λ(m − a)/(b − a), β = 1 + λ(b − m)/(b − a); mean (a + λm + b)/(λ + 2). |
| `lognormal` | `mean`, `sd` **or** `mu`, `sigma` | ln X ~ N(μ, σ²). Given the mean M and standard deviation S of X: σ² = ln(1 + S²/M²), μ = ln M − σ²/2. |

**Correlated cost items (Gaussian copula by rank reordering).** Pairwise
correlations between cost items are interpreted as target Spearman rank
correlations ρ_s. The implementation follows the Iman–Conover idea with a
Gaussian copula:

1. sample every cost item independently from its own distribution;
2. draw correlated standard-normal scores Z = E·Cᵀ, where E is an
   iterations × items matrix of independent N(0, 1) draws and C is the Cholesky
   factor of the Pearson matrix R with r_ij = 2·sin(π·ρ_s,ij / 6) — the exact
   relation between Pearson and Spearman correlation for a bivariate normal;
3. reorder each item's samples so that their ranks match the ranks of the
   corresponding score column.

Step 3 only changes how values are paired across items, so each marginal
distribution is preserved exactly while the rank correlation matches the
target up to sampling error. Pairs not listed are treated as uncorrelated, and
the resulting matrix R must be positive definite (otherwise an error is
raised). Activity durations and risk events are sampled independently.

**Risk events.** Event k occurs in an iteration with probability p_k
(Bernoulli draw). When it occurs, its sampled cost impact is added to the total
cost and its sampled delay is added to the duration of the affected activity;
a single occurrence drives both.

**Total cost.** C = Σ_i X_i + Σ_k B_k·I_k, where X_i are cost items, B_k is
the occurrence indicator and I_k the cost impact of risk event k.

**Schedule (critical path method).** For each iteration, with finish-to-start
links and lags, in topological order:

- forward pass: ES_j = max over predecessors p of (EF_p + lag_pj), with ES_j = 0
  for activities without predecessors; EF_j = ES_j + d_j;
- project duration T = max_j EF_j;
- backward pass: LF_j = min over successors s of (LS_s − lag_js), with LF_j = T
  for activities without successors; LS_j = LF_j − d_j;
- activity j is critical when its total float LS_j − ES_j is zero.

The **criticality index** of an activity is the fraction of iterations in
which it is critical.

**Outputs.**

- Percentiles P10, P50, P80, P90 (linear interpolation of the empirical
  distribution), mean and standard deviation of C and T.
- Probability of exceeding budget: the fraction of iterations with C > budget;
  likewise T > deadline.
- Contingency at confidence level q: max(0, P_q(C) − base estimate), where the
  base estimate is the sum of each cost item's `base` value (by default its
  most likely value: the mode of a triangular / PERT / lognormal distribution,
  the midpoint of a uniform, or the fixed value). Risk events contribute
  nothing to the base estimate. Schedule contingency is defined the same way
  using the deterministic critical-path duration at most-likely durations.
- Sensitivity (tornado ranking): the Spearman rank correlation between each
  input's samples and the output, ρ = corr(rank(x), rank(y)) with average ranks
  for ties, sorted by absolute value. For cost, the inputs are the cost items
  and each risk event's realised cost (zero when it does not occur); for
  schedule, the activity durations (before risk delays) and each risk event's
  realised delay.

## Input schema reference

A project file is a JSON object. Unknown top-level fields are rejected to catch
typos.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `name` | string | no | Project name shown in the report. |
| `note` | string | no | Free-text note (e.g. data provenance). |
| `currency` | string | no | Label for cost units, e.g. `"USD million"`. |
| `time_unit` | string | no | Label for duration units, e.g. `"days"`. |
| `budget` | number | no | Budget for the exceedance probability. |
| `deadline` | number | no | Deadline (same unit as durations). |
| `cost_items` | list | * | Cost line items (see below). |
| `correlations` | list | no | Pairwise rank correlations between cost items. |
| `activities` | list | * | Schedule activities (see below). |
| `risk_events` | list | no | Discrete risk events (see below). |

\* At least one of `cost_items` or `activities` must be non-empty. A project
may be cost-only or schedule-only.

**Distribution object** — a bare number (treated as fixed) or one of:

```json
{"type": "fixed", "value": 42}
{"type": "uniform", "min": 10, "max": 20}
{"type": "triangular", "min": 22, "mode": 28, "max": 40}
{"type": "pert", "min": 85, "mode": 95, "max": 125, "lambda": 4}
{"type": "lognormal", "mean": 30, "sd": 6}
{"type": "lognormal", "mu": 3.38, "sigma": 0.2}
```

**`cost_items[]`**

| Field | Required | Description |
| --- | --- | --- |
| `id` | yes | Unique identifier. |
| `name` | no | Display name (defaults to `id`). |
| `distribution` | yes | Distribution object. |
| `base` | no | Base estimate for this item; defaults to the most likely value. |

**`correlations[]`**

| Field | Required | Description |
| --- | --- | --- |
| `items` | yes | List of exactly two cost item ids. |
| `rho` | yes | Target Spearman rank correlation, strictly between −1 and 1. |

**`activities[]`**

| Field | Required | Description |
| --- | --- | --- |
| `id` | yes | Unique identifier. |
| `name` | no | Display name. |
| `duration` | yes | Distribution object; must be non-negative. |
| `predecessors` | no | List of activity ids, or objects `{"activity": id, "lag": number}` (finish-to-start, lag ≥ 0). The network must be acyclic. |

**`risk_events[]`**

| Field | Required | Description |
| --- | --- | --- |
| `id` | yes | Unique identifier. |
| `name` | no | Display name. |
| `probability` | yes | Probability of occurrence, in [0, 1]. |
| `cost_impact` | † | Distribution of the cost added when the event occurs. |
| `delay_impact` | † | Distribution of the delay added when the event occurs (non-negative). |
| `activity` | with `delay_impact` | Id of the delayed activity. |

† At least one of `cost_impact` or `delay_impact` is required.

## Limitations and assumptions

- **Results are only as good as the inputs.** The distributions, correlations
  and risk probabilities are the analyst's judgement; the tool propagates them,
  it does not validate them. The bundled example is synthetic.
- Correlation is modelled between cost items only. Activity durations are
  independent of each other and of costs, and risk events occur independently
  of one another. There is no automatic link from schedule delay to cost
  (e.g. time-dependent overheads, escalation or financing carry); such effects
  have to be represented through cost items or risk-event cost impacts.
- A Gaussian copula has no tail dependence, so joint extreme overruns may be
  understated relative to reality.
- The schedule model supports finish-to-start links with non-negative lags
  only: no start-to-start / finish-to-finish links, calendars, resource
  constraints, or probabilistic / conditional branching.
- Each risk event occurs at most once per iteration and delays a single
  activity.
- Costs are undiscounted totals in a single currency; there is no cash-flow
  timing, inflation or exchange-rate modelling.
- Percentiles are Monte Carlo estimates and carry sampling error, particularly
  in the tails; increase `--iterations` and compare seeds to judge stability.
- Spearman sensitivity measures monotonic association with the output; for
  correlated inputs it reflects shared variation, not an isolated causal
  contribution.
- This is version 0.1.0 of an independent open-source tool. It is not a
  substitute for professional cost, schedule or investment advice.

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2026 MKA Shahinoor Rahman Jahid.
