"""Reporting helpers comparing tuned vs untuned benchmark runs (R7, R10, R12)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_runs(root_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not root_dir.is_dir():
        return runs
    for results_file in sorted(root_dir.rglob("results.json")):
        run_dir = results_file.parent
        res = _load_json_if_exists(results_file) or {}
        meta = _load_json_if_exists(run_dir / "meta.json") or {}
        loss_rows = res.get("loss") or []
        kl_rows = res.get("kl") or []
        forg_list = res.get("mean_forgetting") or []
        ce = float(np.mean(loss_rows[-1])) if loss_rows else math.nan
        kl = float(np.mean(kl_rows[-1])) if kl_rows else math.nan
        forg_val = forg_list[-1] if (forg_list and forg_list[-1] is not None) else 0.0
        forg = float(forg_val)
        runs.append(
            {
                "run_dir": str(run_dir),
                "ce": ce,
                "kl": kl,
                "forgetting": forg,
                "tuned_sha256": meta.get("tuned_sha256"),
                "meta": meta,
            }
        )
    return runs


def generate_comparison_report(
    *,
    tuned_dir: Path,
    untuned_dir: Path,
    sigma_ce: float = 0.0,
    sigma_kl: float = 0.0,
    sigma_forgetting: float = 0.0,
    protocol: str = "sequential",
) -> str:
    tuned_runs = _collect_runs(tuned_dir)
    untuned_runs = _collect_runs(untuned_dir)

    lines: list[str] = [
        "# Hyperparameter Tuning Benchmark Report (Tuned vs Untuned)",
        "",
        "Note: On ROCStories shared validation, `mean_forgetting` acts as a "
        "**stability/overfitting penalty** (R12).",
        "",
    ]

    if not tuned_runs or not untuned_runs:
        lines.append(
            f"Found {len(tuned_runs)} tuned runs in `{tuned_dir}` and "
            f"{len(untuned_runs)} untuned runs in `{untuned_dir}`."
        )
        return "\n".join(lines) + "\n"

    t_ce = float(np.nanmean([r["ce"] for r in tuned_runs]))
    u_ce = float(np.nanmean([r["ce"] for r in untuned_runs]))
    t_kl = float(np.nanmean([r["kl"] for r in tuned_runs]))
    u_kl = float(np.nanmean([r["kl"] for r in untuned_runs]))

    gain_ce = u_ce - t_ce
    gain_over_sigma = (
        gain_ce / sigma_ce if sigma_ce > 1.0e-12 else float("nan")
    )
    detectable = (
        abs(gain_ce) >= 2.0 * sigma_ce if sigma_ce > 1.0e-12 else True
    )

    lines.extend(
        [
            "| Metric | Untuned | Tuned | Gain (Untuned - Tuned) | Sigma | Gain / Sigma |",
            "|---|---:|---:|---:|---:|---:|",
            f"| CE | {u_ce:.4f} | {t_ce:.4f} | {gain_ce:+.4f} | {sigma_ce:.4f} | {gain_over_sigma:+.2f} |",
            f"| KL | {u_kl:.4f} | {t_kl:.4f} | {u_kl - t_kl:+.4f} | {sigma_kl:.4f} | - |",
        ]
    )

    if protocol == "sequential":
        t_f = float(np.nanmean([r["forgetting"] for r in tuned_runs]))
        u_f = float(np.nanmean([r["forgetting"] for r in untuned_runs]))
        lines.append(
            f"| Forgetting (stability) | {u_f:.4f} | {t_f:.4f} | {u_f - t_f:+.4f} | {sigma_forgetting:.4f} | - |"
        )

    lines.extend(
        [
            "",
            f"- **Significance:** {'gain >= 2*sigma' if detectable else 'no detectable improvement (< 2*sigma)'}",
            f"- **Tuned runs:** {len(tuned_runs)} | **Untuned runs:** {len(untuned_runs)}",
        ]
    )
    return "\n".join(lines) + "\n"
