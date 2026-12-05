"""Synthetic stand-in for a training run (no GPU, no model).

Targets are smooth functions of the hyperparameters plus seed noise, so that the
search has a real trade-off to find: a learning rate that is best for the task
loss, a KL that grows with it, auxiliary losses that fall with their weights while
the task loss pays a little for it, and so on.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from tuning.trials import Job


def _noise(job: Job, tag: str, scale: float) -> float:
    h = hashlib.sha256(f"{job.seed}-{job.rank}-{tag}".encode()).digest()
    return (int.from_bytes(h[:4], "big") / 2**32 - 0.5) * 2 * scale


def execute(job: Job, run_dir: Path) -> dict[str, Any]:
    p = job.params
    lr = p["lr"]
    base = 3.5
    task = 3.0 + 0.15 * math.log10(lr / 4e-4) ** 2 + 0.02 / math.sqrt(job.rank)
    task += 0.05 * (p.get("lambda_kl", 0.0) + 10 * p.get("lambda_wd", 0.0))
    kl = 0.3 * (lr / 1e-3) / (1 + 5 * p.get("lambda_kl", 0.0))
    out: dict[str, Any] = {"domains": ["d"]}
    if job.method == "a2":
        if job.arm == "a1_mode":
            pass
        else:
            task += 0.02 * (p["lambda_hid"] + p["lambda_cp"] + p["lambda_stab"])
    if job.method == "a3":
        k = p["infer_steps"]
        task -= 0.01 * math.log2(k)
    task += _noise(job, "task", 0.003)
    kl += _noise(job, "kl", 0.003)
    out["base_loss"] = [base]
    out["loss"] = [[base], [task]]
    out["kl"] = [[0.0], [kl]]
    if job.method == "a2" and job.arm != "a1_mode":
        hid = 0.5 / (1 + 3 * p["lambda_hid"]) + _noise(job, "hid", 0.003)
        cpc = 2.0 / (1 + 3 * p["lambda_cp"]) + _noise(job, "cpc", 0.003)
        out["a2_diagnostics"] = {"final": {"d": {"pred_rel_mean": hid, "cpc_ref": cpc}}}
    if job.method == "a3":
        steps_eta = p["infer_steps"] * p["eta_z"]
        pc = steps_eta * 0.4 / (1 + p["sigma2"]) + _noise(job, "pc", 0.003)
        out["a3_heldout"] = {"final": {"d": {"pc_unscaled": pc}}}
    return out


def failing(job: Job, run_dir: Path) -> dict[str, Any]:
    if job.params["lr"] > 2.5e-3:
        raise RuntimeError("diverged")
    return execute(job, run_dir)
