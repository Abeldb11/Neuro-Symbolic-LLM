"""Run one training run (one configuration, rank and seed) and read its targets.

Runs are cached on disk by a hash of everything that defines them, so every phase
is resumable and a repeated configuration is never trained twice.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .spaces import ARMS, apply_params
from .targets import extract_targets

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_CONFIG = ROOT / "configs" / "runtime_datasets.yaml"
DEFAULT_STAGE_CONFIGS = {
    "a1": ROOT / "configs" / "stage_A" / "a1_lora_baseline.yaml",
    "a2": ROOT / "configs" / "stage_A" / "a2_pc_inspired.yaml",
    "a3": ROOT / "configs" / "stage_A" / "a3_hybrid_pc.yaml",
}


@dataclass(frozen=True)
class Job:
    """Everything that defines one training run."""

    method: str
    protocol: str
    params: Mapping[str, Any]
    rank: int
    seed: int
    epochs: int
    arm: str | None
    runtime_source: str
    runtime_config: str

    def key(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


Executor = Callable[[Job, Path], dict[str, Any]]


def stage_yaml(method: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Default stage yaml of ``method`` with ``params`` written in."""
    config = yaml.safe_load(DEFAULT_STAGE_CONFIGS[method].read_text(encoding="utf-8"))
    config = copy.deepcopy(config) or {}
    apply_params(method, config, dict(params))
    return config


def subprocess_executor(job: Job, run_dir: Path) -> dict[str, Any]:
    """Train through the benchmark's own config materialisation and runner command."""
    from benchmark import benchmark as bm  # imported lazily; no model stack needed

    base = run_dir / "base.yaml"
    base.write_text(
        yaml.safe_dump(stage_yaml(job.method, job.params), sort_keys=False),
        encoding="utf-8",
    )
    spec = bm.RunSpec(
        method=job.method,
        seed=job.seed,
        protocol=job.protocol,
        run_id="run",
        config=str(base),
        output_dir=str(run_dir / "out"),
        run_name="run",
        k=None,
        rank=job.rank,
        runtime_source=job.runtime_source,
        runtime_config=job.runtime_config,
        a2_arm=job.arm,
    )
    config = bm._materialize(spec, run_dir, job.epochs)
    runtime = bm._materialize_runtime(spec, run_dir)
    command = bm._command(spec, config, runtime)
    with (run_dir / "log.txt").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"run failed (exit {proc.returncode}); see {run_dir}/log.txt"
        )
    found = sorted((run_dir / "out").glob("*/results.json"))
    if not found:
        raise RuntimeError(f"no results.json under {run_dir}/out")
    return json.loads(found[-1].read_text(encoding="utf-8"))


def load_executor() -> Executor:
    """``TUNING_EXECUTOR=package.module:function`` replaces the real runner (tests)."""
    spec = os.environ.get("TUNING_EXECUTOR")
    if not spec:
        return subprocess_executor
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def run_job(
    job: Job, work_dir: Path, executor: Executor | None = None
) -> dict[str, float]:
    """Targets of ``job``; trains only if there is no cached result."""
    run_dir = work_dir / "runs" / job.key()
    cached = run_dir / "targets.json"
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "job.json").write_text(
        json.dumps(asdict(job), indent=2, default=str), encoding="utf-8"
    )
    start = time.time()
    results = (executor or load_executor())(job, run_dir)
    targets = extract_targets(job.method, results, job.arm)
    targets["seconds"] = round(time.time() - start, 3)
    cached.write_text(json.dumps(targets, indent=2), encoding="utf-8")
    return targets


def make_job(
    method: str,
    protocol: str,
    params: Mapping[str, Any],
    *,
    rank: int,
    seed: int,
    epochs: int,
    runtime_source: str,
    runtime_config: str | Path | None = None,
    arm: str | None = "default",
) -> Job:
    return Job(
        method=method,
        protocol=protocol,
        params=dict(params),
        rank=rank,
        seed=seed,
        epochs=epochs,
        arm=ARMS[method] if arm == "default" else arm,
        runtime_source=runtime_source,
        runtime_config=str(runtime_config or DEFAULT_RUNTIME_CONFIG),
    )
