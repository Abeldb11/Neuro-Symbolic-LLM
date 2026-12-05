"""Noise estimates, Pareto front, shortlist and the winner rule.

All targets are minimised. ``sigma`` is the single-run seed noise of a target at a
rank; every "better" claim below must exceed ``2 * sigma`` (conservative: it ignores
the averaging over seeds).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .spaces import OBJECTIVES, SECONDARY, param_distance

Sigma = dict[str, dict[int, float]]  # target -> rank -> sigma
PerRank = dict[int, dict[str, float]]  # rank -> target -> value
N_SIGMA = 2.0


def sigma_from_runs(
    runs: Mapping[int, Mapping[Any, Mapping[str, float]]], targets: Sequence[str]
) -> Sigma:
    """Per-rank standard deviation (ddof=1) over seed replicates of one config."""
    out: Sigma = {t: {} for t in targets}
    for rank, by_seed in runs.items():
        for t in targets:
            values = [r[t] for r in by_seed.values()]
            if len(values) >= 2:
                out[t][int(rank)] = float(np.std(values, ddof=1))
    return out


def merge_sigma(primary: Sigma, fallback: Sigma) -> Sigma:
    """``primary`` where it has a value, else ``fallback`` (per target and rank)."""
    out: Sigma = {}
    for t in set(primary) | set(fallback):
        out[t] = {**fallback.get(t, {}), **primary.get(t, {})}
    return out


def mean_runs(runs: Mapping[int, Mapping[Any, Mapping[str, float]]]) -> PerRank:
    """Average over seeds: rank -> target -> value."""
    out: PerRank = {}
    for rank, by_seed in runs.items():
        keys = next(iter(by_seed.values())).keys()
        out[int(rank)] = {
            k: float(np.mean([r[k] for r in by_seed.values()])) for k in keys
        }
    return out


def rank_mean(per_rank: PerRank, target: str) -> float:
    return float(np.mean([v[target] for v in per_rank.values()]))


def sigma_mean(sigma: Sigma, target: str) -> float:
    """Noise of a rank-mean target: the mean per-rank sigma (conservative)."""
    values = list(sigma.get(target, {}).values())
    return float(np.mean(values)) if values else 0.0


def pareto_front(points: Sequence[Sequence[float]]) -> list[int]:
    """Indices of non-dominated points (all objectives minimised)."""
    pts = np.asarray(points, dtype=float)
    keep = []
    for i, p in enumerate(pts):
        dominated = np.any(np.all(pts <= p, axis=1) & np.any(pts < p, axis=1))
        if not dominated:
            keep.append(i)
    return keep


def select_spread(order: Sequence[int], n: int) -> list[int]:
    """``n`` entries of ``order`` spread evenly (both ends included)."""
    if len(order) <= n:
        return list(order)
    picks = np.linspace(0, len(order) - 1, n).round().astype(int)
    seen: list[int] = []
    for i in picks:
        if order[i] not in seen:
            seen.append(order[i])
    return seen


def _feasible(
    cand: PerRank, lr_only: PerRank, sigma: Sigma
) -> tuple[bool, dict[str, bool]]:
    """Gate: beats the zero-shot model and is not worse than lr-only, at every rank."""
    beats_base, vs_lr = True, True
    for rank, values in cand.items():
        s = sigma["task"].get(rank, 0.0)
        if not values["base_task"] - values["task"] > N_SIGMA * s:
            beats_base = False
        if values["task"] > lr_only[rank]["task"] + N_SIGMA * s:
            vs_lr = False
    return beats_base and vs_lr, {"beats_base": beats_base, "not_worse_than_lr": vs_lr}


def _ordinal_ranks(values: Sequence[float]) -> list[float]:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks.tolist()


def decide(
    method: str,
    candidates: Mapping[str, Mapping[str, Any]],
    sigma: Sigma,
) -> dict[str, Any]:
    """Apply the winner rule.

    ``candidates`` maps a name to ``{"params": ..., "per_rank": PerRank}``. It must
    contain ``default`` and ``lr_only``. Returns the decision record; ``status`` is

    * ``tuned``: the winner beats the lr-only baseline by > 2 sigma on a target;
    * ``lr_only``: nothing beats lr-only, so the lr-only config is kept (the
      auxiliary terms / extra hyperparameters did not help);
    * ``defaults_kept``: no candidate passed the gate, or the default itself won.
    """
    for name in ("default", "lr_only"):
        if name not in candidates:
            raise ValueError(f"candidates must include {name!r}")
    objectives, secondary = OBJECTIVES[method], SECONDARY[method]
    per = {n: c["per_rank"] for n, c in candidates.items()}
    mean = {n: {t: rank_mean(per[n], t) for t in objectives} for n in candidates}
    lr_only = per["lr_only"]

    gates = {n: _feasible(per[n], lr_only, sigma) for n in candidates}
    feasible = [n for n in candidates if gates[n][0]]

    record: dict[str, Any] = {
        "method": method,
        "rank_mean": mean,
        "gates": {n: g[1] | {"feasible": g[0]} for n, g in gates.items()},
        "sigma": {t: sigma_mean(sigma, t) for t in objectives},
        "winner": None,
        "status": "defaults_kept",
        "note": "",
    }
    if not feasible:
        record["winner"] = "default"
        record["note"] = "no candidate passed the gate; defaults kept"
        return record

    # Score on the secondary targets: the value itself for one, rank-sum for several.
    names = list(feasible)
    if len(secondary) == 1:
        score = {n: mean[n][secondary[0]] for n in names}
    else:
        ranks = [_ordinal_ranks([mean[n][t] for n in names]) for t in secondary]
        score = {n: float(sum(r[i] for r in ranks)) for i, n in enumerate(names)}
    pick = min(names, key=lambda n: (score[n], mean[n]["task"]))

    # Everything within noise of the pick on every secondary target is a tie.
    tie = [
        n
        for n in names
        if all(
            abs(mean[n][t] - mean[pick][t]) <= N_SIGMA * sigma_mean(sigma, t)
            for t in secondary
        )
    ]
    default_params = candidates["default"]["params"]

    # Within the tie group, only CE differences beyond noise separate candidates.
    best_task = min(mean[n]["task"] for n in tie)
    near = [
        n
        for n in tie
        if mean[n]["task"] - best_task <= N_SIGMA * sigma_mean(sigma, "task")
    ]

    def tie_key(n: str) -> tuple[float, float, float]:
        params = candidates[n]["params"]
        steps = float(params.get("infer_steps", 0)) if method == "a3" else 0.0
        return (steps, mean[n]["task"], param_distance(method, params, default_params))

    winner = min(near, key=tie_key)

    record["tie_group"] = sorted(tie)
    record["winner"] = winner
    if winner == "default":
        record["status"] = "defaults_kept"
        record["note"] = "the default configuration won"
    elif winner == "lr_only":
        record["status"] = "lr_only"
        record["note"] = "the lr-only configuration won; no extra tuning helped"
    else:
        gains = {
            t: mean["lr_only"][t] - mean[winner][t]
            for t in objectives
            if mean["lr_only"][t] - mean[winner][t] > N_SIGMA * sigma_mean(sigma, t)
        }
        record["gains_over_lr_only"] = gains
        if gains:
            record["status"] = "tuned"
        else:
            record["status"] = "lr_only"
            record["winner"] = "lr_only"
            record["note"] = (
                "winner does not beat lr-only by more than noise on any target"
            )
    return record
