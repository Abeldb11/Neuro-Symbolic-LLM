"""Read the tuning targets out of a run's ``results.json``."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np


def _mean(values: list[float]) -> float:
    return float(np.mean(values))


def extract_targets(
    method: str, results: Mapping[str, Any], arm: str | None = None
) -> dict[str, float]:
    """Validation targets of one run, averaged over its evaluation domains.

    ``task`` is the validation CE and ``kl`` the unweighted KL to the base model,
    both after the last training step. ``base_task`` is the zero-shot CE of the
    frozen model. A2 adds ``hid`` (held-out relative hidden-prediction error against
    the corrected teacher) and ``cpc`` (held-out contrastive future loss), except for
    the auxiliary-free reference arm ``a1_mode``, which has neither; A3 adds
    ``pc`` (held-out unscaled PC term). Raises ``ValueError`` when a needed value
    is missing or not finite.
    """
    domains = list(results["domains"])
    out: dict[str, float] = {
        "task": _mean(list(results["loss"][-1])),
        "kl": _mean(list(results["kl"][-1])),
        "base_task": _mean(list(results["base_loss"])),
    }
    if method == "a2" and arm != "a1_mode":
        final = (results.get("a2_diagnostics") or {}).get("final") or {}
        out["hid"] = _per_domain(final, domains, "pred_rel_mean", method)
        out["cpc"] = _per_domain(final, domains, "cpc_ref", method)
    elif method == "a3":
        final = (results.get("a3_heldout") or {}).get("final") or {}
        out["pc"] = _per_domain(final, domains, "pc_unscaled", method)
    bad = [k for k, v in out.items() if not math.isfinite(v)]
    if bad:
        raise ValueError(f"non-finite targets: {bad}")
    return out


def _per_domain(
    final: Mapping[str, Mapping[str, Any]],
    domains: list[str],
    key: str,
    method: str,
) -> float:
    values = []
    for d in domains:
        value = (final.get(d) or {}).get(key)
        if value is None:
            raise ValueError(
                f"{method}: held-out '{key}' missing for domain {d!r} in results.json"
            )
        values.append(float(value))
    return _mean(values)
