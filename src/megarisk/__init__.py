"""megarisk: Monte Carlo cost and schedule risk assessment for mega real estate projects."""

from .distributions import Distribution, parse_distribution
from .model import (
    Activity,
    CostItem,
    Project,
    ProjectError,
    RiskEvent,
    load_project,
    project_from_dict,
)
from .report import format_report
from .simulate import SimulationResult, critical_path, run_simulation
from .stats import rankdata, spearman

__version__ = "0.1.0"

__all__ = [
    "Activity",
    "CostItem",
    "Distribution",
    "Project",
    "ProjectError",
    "RiskEvent",
    "SimulationResult",
    "critical_path",
    "format_report",
    "load_project",
    "parse_distribution",
    "project_from_dict",
    "rankdata",
    "run_simulation",
    "spearman",
    "__version__",
]
