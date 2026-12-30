"""Probability distributions used for cost items, durations and risk impacts.

Supported ``type`` values in a distribution specification:

``fixed``
    ``{"type": "fixed", "value": v}`` (a bare number is also accepted).
``uniform``
    ``{"type": "uniform", "min": a, "max": b}``.
``triangular``
    ``{"type": "triangular", "min": a, "mode": m, "max": b}``.
``pert``
    ``{"type": "pert", "min": a, "mode": m, "max": b, "lambda": 4}``; a beta
    distribution rescaled to ``[a, b]`` with shape parameters
    ``alpha = 1 + lambda (m - a) / (b - a)`` and
    ``beta = 1 + lambda (b - m) / (b - a)``.
``lognormal``
    Either ``{"type": "lognormal", "mean": M, "sd": S}`` (mean and standard
    deviation of the variable itself) or ``{"type": "lognormal", "mu": mu,
    "sigma": sigma}`` (parameters of the underlying normal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Mapping

import numpy as np

__all__ = ["Distribution", "DistributionError", "parse_distribution", "SUPPORTED_TYPES"]

SUPPORTED_TYPES = ("fixed", "uniform", "triangular", "pert", "lognormal")


class DistributionError(ValueError):
    """Raised when a distribution specification is invalid."""


@dataclass(frozen=True)
class Distribution:
    """A validated univariate distribution.

    Instances are created with :func:`parse_distribution`; ``params`` holds the
    canonical parameters for ``kind``.
    """

    kind: str
    params: Mapping[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ sampling
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw ``size`` independent samples as a 1-D float array."""
        p = self.params
        if self.kind == "fixed":
            return np.full(size, p["value"], dtype=float)
        if self.kind == "uniform":
            return rng.uniform(p["min"], p["max"], size)
        if self.kind == "triangular":
            return rng.triangular(p["min"], p["mode"], p["max"], size)
        if self.kind == "pert":
            alpha, beta = self._pert_shapes()
            return p["min"] + (p["max"] - p["min"]) * rng.beta(alpha, beta, size)
        if self.kind == "lognormal":
            return rng.lognormal(p["mu"], p["sigma"], size)
        raise DistributionError(f"unsupported distribution kind {self.kind!r}")

    # ---------------------------------------------------------------- properties
    def _pert_shapes(self) -> tuple[float, float]:
        p = self.params
        span = p["max"] - p["min"]
        alpha = 1.0 + p["lambda"] * (p["mode"] - p["min"]) / span
        beta = 1.0 + p["lambda"] * (p["max"] - p["mode"]) / span
        return alpha, beta

    def mean(self) -> float:
        """Analytic mean of the distribution."""
        p = self.params
        if self.kind == "fixed":
            return p["value"]
        if self.kind == "uniform":
            return (p["min"] + p["max"]) / 2.0
        if self.kind == "triangular":
            return (p["min"] + p["mode"] + p["max"]) / 3.0
        if self.kind == "pert":
            return (p["min"] + p["lambda"] * p["mode"] + p["max"]) / (p["lambda"] + 2.0)
        if self.kind == "lognormal":
            return math.exp(p["mu"] + p["sigma"] ** 2 / 2.0)
        raise DistributionError(f"unsupported distribution kind {self.kind!r}")

    def variance(self) -> float:
        """Analytic variance of the distribution."""
        p = self.params
        if self.kind == "fixed":
            return 0.0
        if self.kind == "uniform":
            return (p["max"] - p["min"]) ** 2 / 12.0
        if self.kind == "triangular":
            a, m, b = p["min"], p["mode"], p["max"]
            return (a * a + m * m + b * b - a * m - a * b - m * b) / 18.0
        if self.kind == "pert":
            alpha, beta = self._pert_shapes()
            span = p["max"] - p["min"]
            return span**2 * alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1.0))
        if self.kind == "lognormal":
            s2 = p["sigma"] ** 2
            return (math.exp(s2) - 1.0) * math.exp(2.0 * p["mu"] + s2)
        raise DistributionError(f"unsupported distribution kind {self.kind!r}")

    def most_likely(self) -> float:
        """Most likely value, used as the deterministic "base estimate".

        The mode for triangular, PERT and lognormal distributions, the midpoint
        for a uniform distribution and the value itself for a fixed quantity.
        """
        p = self.params
        if self.kind == "fixed":
            return p["value"]
        if self.kind == "uniform":
            return (p["min"] + p["max"]) / 2.0
        if self.kind in ("triangular", "pert"):
            return p["mode"]
        if self.kind == "lognormal":
            return math.exp(p["mu"] - p["sigma"] ** 2)
        raise DistributionError(f"unsupported distribution kind {self.kind!r}")

    def lower_bound(self) -> float:
        """Smallest value the distribution can produce."""
        if self.kind == "fixed":
            return self.params["value"]
        if self.kind == "lognormal":
            return 0.0
        return self.params["min"]

    def is_constant(self) -> bool:
        """True when the distribution has zero variance."""
        return self.kind == "fixed"

    def describe(self) -> str:
        """Short human-readable description, e.g. ``triangular(22, 28, 40)``."""
        p = self.params
        if self.kind == "fixed":
            return f"fixed({p['value']:g})"
        if self.kind == "uniform":
            return f"uniform({p['min']:g}, {p['max']:g})"
        if self.kind == "triangular":
            return f"triangular({p['min']:g}, {p['mode']:g}, {p['max']:g})"
        if self.kind == "pert":
            return f"pert({p['min']:g}, {p['mode']:g}, {p['max']:g}; lambda={p['lambda']:g})"
        return f"lognormal(mu={p['mu']:.4g}, sigma={p['sigma']:.4g})"


def _number(spec: Mapping[str, Any], key: str, where: str) -> float:
    if key not in spec:
        raise DistributionError(f"{where}: missing required field '{key}'")
    value = spec[key]
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise DistributionError(f"{where}: field '{key}' must be a finite number, got {value!r}")
    return float(value)


def _check_keys(spec: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(spec) - allowed - {"type"})
    if unknown:
        raise DistributionError(
            f"{where}: unknown field(s) {unknown} for distribution type "
            f"'{spec.get('type')}'; allowed: {sorted(allowed)}"
        )


def parse_distribution(spec: Any, where: str = "distribution") -> Distribution:
    """Validate a distribution specification and return a :class:`Distribution`.

    Parameters
    ----------
    spec:
        A mapping with a ``type`` key (see module docstring) or a bare number,
        which is treated as a fixed value.
    where:
        Label used in error messages, e.g. ``"cost_items[2] 'facade'"``.
    """
    if isinstance(spec, Real) and not isinstance(spec, bool):
        if not math.isfinite(spec):
            raise DistributionError(f"{where}: value must be finite, got {spec!r}")
        return Distribution("fixed", {"value": float(spec)})
    if not isinstance(spec, Mapping):
        raise DistributionError(
            f"{where}: expected a number or an object with a 'type' field, got {type(spec).__name__}"
        )
    kind = spec.get("type")
    if not isinstance(kind, str) or kind.lower() not in SUPPORTED_TYPES:
        raise DistributionError(
            f"{where}: unknown distribution type {kind!r}; supported types: {', '.join(SUPPORTED_TYPES)}"
        )
    kind = kind.lower()

    if kind == "fixed":
        _check_keys(spec, {"value"}, where)
        return Distribution("fixed", {"value": _number(spec, "value", where)})

    if kind == "uniform":
        _check_keys(spec, {"min", "max"}, where)
        lo, hi = _number(spec, "min", where), _number(spec, "max", where)
        if not lo < hi:
            raise DistributionError(f"{where}: uniform requires min < max (got min={lo:g}, max={hi:g})")
        return Distribution("uniform", {"min": lo, "max": hi})

    if kind in ("triangular", "pert"):
        allowed = {"min", "mode", "max"} | ({"lambda"} if kind == "pert" else set())
        _check_keys(spec, allowed, where)
        lo, mode, hi = (_number(spec, k, where) for k in ("min", "mode", "max"))
        if not lo < hi:
            raise DistributionError(
                f"{where}: {kind} requires min < max (got min={lo:g}, max={hi:g}); "
                "use type 'fixed' for a quantity with no uncertainty"
            )
        if not lo <= mode <= hi:
            raise DistributionError(
                f"{where}: {kind} requires min <= mode <= max (got min={lo:g}, mode={mode:g}, max={hi:g})"
            )
        params = {"min": lo, "mode": mode, "max": hi}
        if kind == "pert":
            lam = _number(spec, "lambda", where) if "lambda" in spec else 4.0
            if lam <= 0:
                raise DistributionError(f"{where}: pert 'lambda' must be positive (got {lam:g})")
            params["lambda"] = lam
        return Distribution(kind, params)

    # lognormal
    _check_keys(spec, {"mean", "sd", "mu", "sigma"}, where)
    has_moments = "mean" in spec or "sd" in spec
    has_log = "mu" in spec or "sigma" in spec
    if has_moments == has_log:
        raise DistributionError(
            f"{where}: lognormal requires either ('mean' and 'sd') or ('mu' and 'sigma'), not both"
        )
    if has_moments:
        mean, sd = _number(spec, "mean", where), _number(spec, "sd", where)
        if mean <= 0 or sd <= 0:
            raise DistributionError(f"{where}: lognormal 'mean' and 'sd' must be positive")
        sigma2 = math.log(1.0 + (sd / mean) ** 2)
        mu, sigma = math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)
    else:
        mu, sigma = _number(spec, "mu", where), _number(spec, "sigma", where)
        if sigma <= 0:
            raise DistributionError(f"{where}: lognormal 'sigma' must be positive")
    return Distribution("lognormal", {"mu": mu, "sigma": sigma})
