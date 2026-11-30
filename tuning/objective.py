"""Objective vectors, noise calibration, and constraint evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tuning.trial_runner import TrialObjectives


@dataclass(frozen=True)
class CalibrationStats:
    method: str
    protocol: str
    n_seeds: int
    ranks: tuple[int, ...]
    sigma_ce: float
    sigma_kl: float
    sigma_forgetting: float
    mean_ce: float
    mean_kl: float
    mean_forgetting: float | None
    mean_wall_time_s: float
    max_wall_time_s: float
    forgetting_uninformative: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "protocol": self.protocol,
            "n_seeds": self.n_seeds,
            "ranks": list(self.ranks),
            "sigma_ce": self.sigma_ce,
            "sigma_kl": self.sigma_kl,
            "sigma_forgetting": self.sigma_forgetting,
            "mean_ce": self.mean_ce,
            "mean_kl": self.mean_kl,
            "mean_forgetting": self.mean_forgetting,
            "mean_wall_time_s": self.mean_wall_time_s,
            "max_wall_time_s": self.max_wall_time_s,
            "forgetting_uninformative": self.forgetting_uninformative,
            "warnings": list(self.warnings),
        }


def compute_calibration_stats(
    *,
    method: str,
    protocol: str,
    ranks: Sequence[int],
    n_seeds: int,
    outcomes: Sequence[TrialObjectives],
    wall_times_s: Sequence[float],
) -> CalibrationStats:
    if not outcomes:
        raise ValueError("Cannot compute calibration stats from empty outcomes.")

    ces = np.array([o.ce for o in outcomes], dtype=float)
    kls = np.array([o.kl for o in outcomes], dtype=float)

    sigma_ce = float(np.std(ces, ddof=1)) if len(ces) > 1 else 0.0
    sigma_kl = float(np.std(kls, ddof=1)) if len(kls) > 1 else 0.0

    mean_forg: float | None = None
    sigma_forg = 0.0
    forgetting_uninformative = False
    warnings: list[str] = []

    if protocol == "sequential":
        forgs = np.array(
            [0.0 if o.forgetting is None else o.forgetting for o in outcomes],
            dtype=float,
        )
        mean_forg = float(np.mean(forgs))
        sigma_forg = float(np.std(forgs, ddof=1)) if len(forgs) > 1 else 0.0
        if abs(mean_forg) < 1.0e-4 and sigma_forg < 1.0e-4:
            forgetting_uninformative = True
            msg = (
                f"Forgetting near zero across calibration runs (mean={mean_forg:.2e}, "
                f"sigma={sigma_forg:.2e}); expect forgetting to be tied on ROCStories."
            )
            warnings.append(msg)

    times = np.array(list(wall_times_s), dtype=float) if wall_times_s else np.array([0.0])

    return CalibrationStats(
        method=method,
        protocol=protocol,
        n_seeds=n_seeds,
        ranks=tuple(ranks),
        sigma_ce=sigma_ce,
        sigma_kl=sigma_kl,
        sigma_forgetting=sigma_forg,
        mean_ce=float(np.mean(ces)),
        mean_kl=float(np.mean(kls)),
        mean_forgetting=mean_forg,
        mean_wall_time_s=float(np.mean(times)),
        max_wall_time_s=float(np.max(times)),
        forgetting_uninformative=forgetting_uninformative,
        warnings=warnings,
    )


def objectives_to_vector(obj: TrialObjectives, *, protocol: str) -> list[float]:
    """Return minimized objective vector for Optuna multi-objective study."""
    if protocol == "sequential":
        forg = 0.0 if obj.forgetting is None else float(obj.forgetting)
        return [forg, float(obj.ce), float(obj.kl)]
    return [float(obj.ce), float(obj.kl)]


def ce_constraint_value(
    ce: float, baseline_ce: float | None, sigma_ce: float
) -> float:
    """Constraint <= 0 is feasible: ce - (baseline_ce + 2 * sigma_ce)."""
    if baseline_ce is None or not math.isfinite(baseline_ce):
        return 0.0
    tol = 2.0 * max(float(sigma_ce), 0.0)
    return float(ce - (baseline_ce + tol))
