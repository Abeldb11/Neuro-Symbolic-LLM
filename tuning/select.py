"""Multi-objective candidate selection with tie redistribution and rank averaging."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "sequential": {"forgetting": 0.50, "ce": 0.35, "kl": 0.15},
    "joint": {"ce": 0.70, "kl": 0.30},
}


@dataclass(frozen=True)
class CandidateEval:
    candidate_id: str
    overrides: dict[str, Any]
    # Map rank -> list of dicts (one per seed), each containing {"ce": ..., "kl": ..., "forgetting": ...}
    by_rank: dict[int, list[dict[str, float]]]


@dataclass(frozen=True)
class SelectionResult:
    winner_id: str | None
    scores: list[dict[str, Any]]
    tied_objectives: list[str]
    effective_weights: dict[str, float]
    disqualified_ids: list[str]


def _minmax_norm(values: Sequence[float], tied: bool) -> list[float]:
    if tied or len(values) <= 1:
        return [0.0 for _ in values]
    lo = float(min(values))
    hi = float(max(values))
    span = hi - lo
    if span <= 1.0e-12:
        return [0.0 for _ in values]
    return [(float(v) - lo) / span for v in values]


def select_candidate(
    candidates: Sequence[CandidateEval],
    *,
    protocol: str,
    baseline_by_rank: Mapping[int, Mapping[str, float]],
    sigma_by_obj: Mapping[str, float],
    weights: Mapping[str, float] | None = None,
    selector: str = "weighted",
) -> SelectionResult:
    """Rank, filter, and score finalists across ranks and seeds (Section 4.2 & 4.3)."""
    raw_weights = dict(weights or DEFAULT_WEIGHTS[protocol])
    active_keys = (
        ["forgetting", "ce", "kl"] if protocol == "sequential" else ["ce", "kl"]
    )
    filtered_weights = {k: float(raw_weights.get(k, 0.0)) for k in active_keys}

    # Compute rank-relative mean metrics per candidate
    cand_means: dict[str, dict[str, float]] = {}
    disqualified: list[str] = []

    for c in candidates:
        per_obj_vals: dict[str, list[float]] = {k: [] for k in active_keys}
        is_disq = False

        for rank, seed_rows in c.by_rank.items():
            base_row = baseline_by_rank.get(rank, {})
            base_ce = float(base_row.get("ce", 0.0))
            base_kl = float(base_row.get("kl", 0.0))
            base_forg = float(base_row.get("forgetting", 0.0))

            for row in seed_rows:
                ce_val = float(row["ce"])
                kl_val = float(row["kl"])
                forg_val = float(row.get("forgetting", 0.0))

                # Disqualify if CE exceeds untuned default by > 2 * sigma_ce at any rank
                sigma_ce = max(float(sigma_by_obj.get("ce", 0.0)), 0.0)
                if ce_val > base_ce + 2.0 * sigma_ce:
                    is_disq = True

                per_obj_vals["ce"].append(ce_val - base_ce)
                per_obj_vals["kl"].append(kl_val - base_kl)
                if "forgetting" in per_obj_vals:
                    per_obj_vals["forgetting"].append(forg_val - base_forg)

        if is_disq:
            disqualified.append(c.candidate_id)
        cand_means[c.candidate_id] = {
            k: float(np.mean(v)) if v else 0.0 for k, v in per_obj_vals.items()
        }

    feasible = [c for c in candidates if c.candidate_id not in set(disqualified)]
    pool = feasible if feasible else list(candidates)
    if not pool:
        return SelectionResult(
            winner_id=None,
            scores=[],
            tied_objectives=[],
            effective_weights=filtered_weights,
            disqualified_ids=disqualified,
        )

    # Detect tied objectives across pool (Section 4.3)
    tied_objectives: list[str] = []
    for k in active_keys:
        vals = [cand_means[c.candidate_id][k] for c in pool]
        spread = (max(vals) - min(vals)) if len(vals) > 1 else 0.0
        noise_floor = max(float(sigma_by_obj.get(k, 0.0)), 1.0e-6)
        if spread < noise_floor:
            tied_objectives.append(k)

    tied_set = set(tied_objectives)
    active_untied = [k for k in active_keys if k not in tied_set]
    if active_untied:
        untied_sum = sum(max(filtered_weights[k], 0.0) for k in active_untied)
        if untied_sum > 0:
            eff_weights = {
                k: (0.0 if k in tied_set else filtered_weights[k] / untied_sum)
                for k in active_keys
            }
        else:
            even = 1.0 / len(active_untied)
            eff_weights = {
                k: (0.0 if k in tied_set else even) for k in active_keys
            }
    else:
        eff_weights = {k: 0.0 for k in active_keys}

    if selector == "lexicographic" and "forgetting" in active_keys:
        best_ce = min(cand_means[c.candidate_id]["ce"] for c in pool)
        sigma_ce = max(float(sigma_by_obj.get("ce", 0.0)), 0.0)
        near_best = [
            c
            for c in pool
            if cand_means[c.candidate_id]["ce"] <= best_ce + sigma_ce
        ] or pool
        winner = min(
            near_best, key=lambda c: cand_means[c.candidate_id]["forgetting"]
        )
        scored_rows = [
            {
                "candidate_id": c.candidate_id,
                "score": cand_means[c.candidate_id]["forgetting"],
                "metrics": cand_means[c.candidate_id],
            }
            for c in pool
        ]
        scored_rows.sort(key=lambda r: r["score"])
        return SelectionResult(
            winner_id=winner.candidate_id,
            scores=scored_rows,
            tied_objectives=tied_objectives,
            effective_weights=eff_weights,
            disqualified_ids=disqualified,
        )

    normed_by_obj: dict[str, list[float]] = {}
    for k in active_keys:
        vals = [cand_means[c.candidate_id][k] for c in pool]
        normed_by_obj[k] = _minmax_norm(vals, tied=(k in tied_set))

    scored_rows = []
    for idx, c in enumerate(pool):
        total = sum(
            eff_weights[k] * normed_by_obj[k][idx] for k in active_keys
        )
        scored_rows.append(
            {
                "candidate_id": c.candidate_id,
                "score": float(total),
                "metrics": cand_means[c.candidate_id],
            }
        )
    scored_rows.sort(key=lambda r: r["score"])
    winner_id = scored_rows[0]["candidate_id"]
    return SelectionResult(
        winner_id=winner_id,
        scores=scored_rows,
        tied_objectives=tied_objectives,
        effective_weights=eff_weights,
        disqualified_ids=disqualified,
    )
