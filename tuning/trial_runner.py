"""Execute single tuning trials and extract validation-only objectives."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

METHOD_SCRIPTS = {
    "a1": REPO_ROOT / "experiments" / "run_stage_a1.py",
    "a2": REPO_ROOT / "experiments" / "run_stage_a2.py",
    "a3": REPO_ROOT / "experiments" / "run_stage_a3.py",
}

METHOD_DEFAULT_CONFIGS = {
    "a1": REPO_ROOT / "configs" / "stage_A" / "a1_lora_baseline.yaml",
    "a2": REPO_ROOT / "configs" / "stage_A" / "a2_pc_inspired.yaml",
    "a3": REPO_ROOT / "configs" / "stage_A" / "a3_hybrid_pc.yaml",
}


@dataclass(frozen=True)
class TrialObjectives:
    ce: float
    kl: float
    forgetting: float | None = None


@dataclass(frozen=True)
class TrialOutcome:
    ok: bool
    objectives: TrialObjectives | None = None
    failure_reason: str | None = None
    wall_time_s: float = 0.0
    run_dir: Path | None = None


def extract_validation_objectives(
    results: Mapping[str, Any], *, protocol: str
) -> TrialObjectives:
    """Read validation-only objectives from a run's results.json (R1)."""
    loss_rows = results.get("loss")
    kl_rows = results.get("kl")
    if not loss_rows or not kl_rows:
        raise ValueError("results.json is missing validation 'loss' or 'kl' rows.")

    ce = float(np.mean(loss_rows[-1]))
    kl = float(np.mean(kl_rows[-1]))
    if not (math.isfinite(ce) and math.isfinite(kl)):
        raise ValueError(f"Non-finite validation metrics: ce={ce}, kl={kl}")

    forgetting: float | None = None
    if protocol == "sequential":
        forg_list = results.get("mean_forgetting")
        if not forg_list or forg_list[-1] is None:
            raise ValueError("Sequential run missing final 'mean_forgetting'.")
        forgetting = float(forg_list[-1])
        if not math.isfinite(forgetting):
            raise ValueError(f"Non-finite forgetting: {forgetting}")

    return TrialObjectives(ce=ce, kl=kl, forgetting=forgetting)


def build_trial_command(
    *,
    method: str,
    protocol: str,
    config_path: Path,
    output_dir: Path,
    run_name: str,
    rank: int,
    seed: int,
    eval_batches: int = 32,
    epochs: int | None = None,
    runtime_source: str = "stories",
    a3_k: int = 4,
) -> list[str]:
    script = METHOD_SCRIPTS[method]
    cmd = [
        sys.executable,
        str(script),
        "--config",
        str(config_path),
        "--rank",
        str(rank),
        "--output-dir",
        str(output_dir),
        "--run-name",
        run_name,
        "--eval-batches",
        str(eval_batches),
        "--runtime-source",
        runtime_source,
        "--training-mode",
        protocol,
        "--tuned",
        "off",
        "--skip-test",
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if method == "a2":
        cmd.extend(["--arm", "full", "--seed", str(seed)])
    elif method == "a3":
        cmd.extend(["--K", str(a3_k)])
    return cmd


def _cleanup_checkpoints(run_dir: Path) -> None:
    params_dir = run_dir / "params"
    if params_dir.is_dir():
        shutil.rmtree(params_dir, ignore_errors=True)


def run_trial(
    *,
    method: str,
    protocol: str,
    trial_dir: Path,
    materialized_config: Mapping[str, Any],
    rank: int,
    seed: int,
    eval_batches: int = 32,
    epochs: int | None = None,
    runtime_source: str = "stories",
    a3_k: int = 4,
    keep_checkpoints: bool = False,
    retry_on_crash: bool = True,
) -> TrialOutcome:
    """Materialize a trial config, execute the stage runner, and parse results."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    config_path = trial_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(dict(materialized_config), sort_keys=False),
        encoding="utf-8",
    )

    run_name = "run"
    cmd = build_trial_command(
        method=method,
        protocol=protocol,
        config_path=config_path,
        output_dir=trial_dir,
        run_name=run_name,
        rank=rank,
        seed=seed,
        eval_batches=eval_batches,
        epochs=epochs,
        runtime_source=runtime_source,
        a3_k=a3_k,
    )

    attempts = 2 if retry_on_crash else 1
    last_error = "unknown failure"
    start = time.time()

    for attempt in range(attempts):
        run_dir = trial_dir / run_name
        if attempt > 0 and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)

        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            results_path = run_dir / "results.json"
            if not results_path.is_file():
                last_error = "results.json not found after exit 0"
                continue
            try:
                results = json.loads(results_path.read_text(encoding="utf-8"))
                objectives = extract_validation_objectives(results, protocol=protocol)
            except Exception as exc:
                return TrialOutcome(
                    ok=False,
                    failure_reason=f"invalid_metrics: {exc}",
                    wall_time_s=time.time() - start,
                    run_dir=run_dir,
                )
            if not keep_checkpoints:
                _cleanup_checkpoints(run_dir)
            return TrialOutcome(
                ok=True,
                objectives=objectives,
                wall_time_s=time.time() - start,
                run_dir=run_dir,
            )

        stderr = (proc.stderr or "").strip()
        if "RESOURCE_EXHAUSTED" in stderr or "OutOfMemoryError" in stderr:
            return TrialOutcome(
                ok=False,
                failure_reason="oom",
                wall_time_s=time.time() - start,
                run_dir=run_dir,
            )
        last_error = f"exit_{proc.returncode}: {stderr.splitlines()[-1] if stderr else 'no stderr'}"

    return TrialOutcome(
        ok=False,
        failure_reason=last_error,
        wall_time_s=time.time() - start,
        run_dir=trial_dir / run_name,
    )
