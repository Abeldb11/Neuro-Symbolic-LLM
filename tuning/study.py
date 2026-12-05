"""The tuning phases for one method and one protocol.

calibrate -> lr_sweep -> search -> shortlist -> confirm -> decide

Every phase writes a json file under ``<work>/<method>/<protocol>/`` and is
resumable: finished training runs are cached and finished phases are skipped.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from . import stats
from .spaces import (
    LR_GRID,
    OBJECTIVES,
    REFERENCE_ARM,
    SPACES,
    default_params,
    default_trial_params,
    suggest,
)
from .trials import ROOT, Executor, make_job, run_job, stage_yaml

log = logging.getLogger("tuning")


@dataclass
class Settings:
    method: str
    protocol: str
    work_dir: Path = Path("runs/tuning")
    tuned_dir: Path = Path("configs/tuned")
    ranks: tuple[int, ...] = (4, 8, 16)
    runtime_source: str = "stories"
    runtime_config: Path | None = None
    proxy_epochs: int = 1
    epochs: int = 10
    calib_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    search_seed: int = 0
    confirm_seeds: tuple[int, ...] = (10, 11, 12)
    n_trials: int | None = None
    shortlist_n: int = 4
    sampler_seed: int = 0
    executor: Executor | None = field(default=None, repr=False)

    @property
    def dir(self) -> Path:
        return Path(self.work_dir) / self.method / self.protocol

    def trials_budget(self) -> int:
        """About 10 trials per search dimension unless ``n_trials`` is given."""
        if self.n_trials is not None:
            return self.n_trials
        return 10 * len(SPACES[self.method])


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_config(
    s: Settings, params: dict[str, Any], *, epochs: int, seeds, arm: str = "default"
) -> dict[int, dict[int, dict[str, float]]]:
    """Targets for ``params`` at every rank and seed: rank -> seed -> targets."""
    out: dict[int, dict[int, dict[str, float]]] = {}
    for rank in s.ranks:
        out[rank] = {}
        for seed in seeds:
            job = make_job(
                s.method,
                s.protocol,
                params,
                rank=rank,
                seed=seed,
                epochs=epochs,
                runtime_source=s.runtime_source,
                runtime_config=s.runtime_config,
                arm=arm,
            )
            out[rank][seed] = run_job(job, s.dir, s.executor)
    return out


# --------------------------------------------------------------------- calibrate


def calibrate(s: Settings) -> dict[str, Any]:
    """Seed noise of every target at every rank, from the default configuration."""
    path = s.dir / "calibration.json"
    if path.is_file():
        return _read(path)
    runs = run_config(
        s, default_params(s.method), epochs=s.proxy_epochs, seeds=s.calib_seeds
    )
    objectives = OBJECTIVES[s.method]
    sigma = stats.sigma_from_runs(runs, objectives)
    data = {
        "epochs": s.proxy_epochs,
        "seeds": list(s.calib_seeds),
        "sigma": {t: {str(r): v for r, v in d.items()} for t, d in sigma.items()},
        "mean": {str(r): v for r, v in stats.mean_runs(runs).items()},
    }
    _write(path, data)
    return data


def load_sigma(data: dict[str, Any]) -> stats.Sigma:
    return {t: {int(r): v for r, v in d.items()} for t, d in data["sigma"].items()}


# --------------------------------------------------------------------- lr sweep


def lr_sweep(s: Settings) -> dict[str, Any]:
    """Learning-rate-only sweep: the "simple tuning" baseline (and A2's reference)."""
    path = s.dir / "lr_sweep.json"
    if path.is_file():
        return _read(path)
    arms = {"default": "default"}
    if s.method in REFERENCE_ARM:
        arms["reference"] = REFERENCE_ARM[s.method]
    out: dict[str, Any] = {"epochs": s.proxy_epochs, "seed": s.search_seed}
    for label, arm in arms.items():
        rows = []
        for lr in LR_GRID:
            params = {**default_params(s.method), "lr": lr}
            runs = run_config(
                s, params, epochs=s.proxy_epochs, seeds=(s.search_seed,), arm=arm
            )
            per_rank = stats.mean_runs(runs)
            rows.append(
                {
                    "lr": lr,
                    "task": stats.rank_mean(per_rank, "task"),
                    "per_rank": {str(r): v for r, v in per_rank.items()},
                }
            )
        best = min(rows, key=lambda r: r["task"])
        out[label] = {"arm": arm, "rows": rows, "best_lr": best["lr"]}
    _write(path, out)
    return out


# ------------------------------------------------------------------------ search


def search(s: Settings) -> dict[str, Any]:
    """Multi-objective Optuna search at proxy fidelity; trial 0 is the default."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    objectives = OBJECTIVES[s.method]
    s.dir.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=f"{s.method}-{s.protocol}",
        storage=f"sqlite:///{(s.dir / 'study.db').resolve()}",
        load_if_exists=True,
        directions=["minimize"] * len(objectives),
        sampler=optuna.samplers.TPESampler(
            multivariate=True, seed=s.sampler_seed, n_startup_trials=10
        ),
    )
    states = optuna.trial.TrialState
    finished = sum(
        t.state in (states.COMPLETE, states.FAIL)
        for t in study.get_trials(deepcopy=False)
    )
    if finished == 0 and not study.get_trials(deepcopy=False):
        study.enqueue_trial(default_trial_params(s.method), skip_if_exists=False)

    budget = s.trials_budget()
    while finished < budget:
        trial = study.ask()
        params = suggest(trial, s.method)
        try:
            runs = run_config(s, params, epochs=s.proxy_epochs, seeds=(s.search_seed,))
            per_rank = stats.mean_runs(runs)
            values = [stats.rank_mean(per_rank, t) for t in objectives]
        except Exception as exc:  # a failed run fails the trial, not the study
            log.warning("trial %d failed: %s", trial.number, exc)
            study.tell(trial, state=states.FAIL)
            finished += 1
            continue
        trial.set_user_attr("params", params)
        trial.set_user_attr("per_rank", {str(r): v for r, v in per_rank.items()})
        study.tell(trial, values)
        finished += 1
        log.info(
            "trial %d: %s", trial.number, dict(zip(objectives, values, strict=True))
        )
    return export_trials(s, study)


def export_trials(s: Settings, study: Any) -> dict[str, Any]:
    import optuna

    objectives = OBJECTIVES[s.method]
    rows = []
    for t in study.get_trials(deepcopy=False):
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        rows.append(
            {
                "number": t.number,
                "params": t.user_attrs["params"],
                "per_rank": t.user_attrs["per_rank"],
                "values": dict(zip(objectives, t.values, strict=True)),
            }
        )
    data = {"objectives": list(objectives), "trials": rows}
    _write(s.dir / "trials.json", data)
    return data


# --------------------------------------------------------------------- shortlist


def shortlist(s: Settings) -> dict[str, Any]:
    """Pareto front of the search, a spread of it, plus the lr-only and default."""
    path = s.dir / "shortlist.json"
    if path.is_file():
        return _read(path)
    objectives = OBJECTIVES[s.method]
    trials = _read(s.dir / "trials.json")["trials"]
    if not trials:
        raise RuntimeError("no completed trials; run the search first")
    points = [[t["values"][o] for o in objectives] for t in trials]
    front = stats.pareto_front(points)
    _write(
        s.dir / "pareto.json",
        {"objectives": list(objectives), "front": [trials[i] for i in front]},
    )
    by_task = sorted(front, key=lambda i: trials[i]["values"]["task"])
    picks = stats.select_spread(by_task, s.shortlist_n)

    sweep = lr_sweep(s)
    lr_params = {**default_params(s.method), "lr": sweep["default"]["best_lr"]}
    cands: dict[str, Any] = {
        "default": {"params": default_params(s.method)},
        "lr_only": {"params": lr_params},
    }
    seen = [default_params(s.method), lr_params]
    for i in picks:
        params = trials[i]["params"]
        if params in seen:  # a duplicate of the default, lr-only or an earlier pick
            continue
        seen.append(params)
        cands[f"trial_{trials[i]['number']:04d}"] = {"params": params}
    data = {"candidates": cands, "front_size": len(front)}
    _write(path, data)
    return data


# ----------------------------------------------------------------------- confirm


def confirm(s: Settings) -> dict[str, Any]:
    """Full-length runs of every candidate over ranks and fresh seeds. No tuning."""
    path = s.dir / "confirm.json"
    cands = _read(s.dir / "shortlist.json")["candidates"]
    result: dict[str, Any] = _read(path) if path.is_file() else {}
    for name, cand in cands.items():
        if name in result:
            continue
        runs = run_config(s, cand["params"], epochs=s.epochs, seeds=s.confirm_seeds)
        result[name] = {
            "params": cand["params"],
            "runs": {
                str(r): {str(k): v for k, v in d.items()} for r, d in runs.items()
            },
        }
        _write(path, result)  # after each candidate, so a stop loses little
    if s.method in REFERENCE_ARM:
        key = "reference_arm"
        if key not in result:
            params = {
                **default_params(s.method),
                "lr": _read(s.dir / "lr_sweep.json")["reference"]["best_lr"],
            }
            runs = run_config(
                s,
                params,
                epochs=s.epochs,
                seeds=s.confirm_seeds,
                arm=REFERENCE_ARM[s.method],
            )
            result[key] = {
                "params": params,
                "runs": {
                    str(r): {str(k): v for k, v in d.items()} for r, d in runs.items()
                },
            }
            _write(path, result)
    return result


# ------------------------------------------------------------------------ decide


def _runs(entry: dict[str, Any]) -> dict[int, dict[str, dict[str, float]]]:
    return {int(r): d for r, d in entry["runs"].items()}


def decide(s: Settings) -> dict[str, Any]:
    """Apply the winner rule and save the tuned config for the benchmark."""
    conf = _read(s.dir / "confirm.json")
    objectives = OBJECTIVES[s.method]
    calib = load_sigma(calibrate(s))
    full = stats.sigma_from_runs(_runs(conf["default"]), objectives)
    sigma = stats.merge_sigma(full, calib)

    cands = {
        name: {"params": e["params"], "per_rank": stats.mean_runs(_runs(e))}
        for name, e in conf.items()
        if name != "reference_arm"
    }
    record = stats.decide(s.method, cands, sigma)
    record["sigma_source"] = {
        t: "full-length replicates" if full.get(t) else "calibration (proxy)"
        for t in objectives
    }
    if "reference_arm" in conf:
        ref = stats.mean_runs(_runs(conf["reference_arm"]))
        record["reference_arm"] = {
            "arm": REFERENCE_ARM[s.method],
            "task": stats.rank_mean(ref, "task"),
        }
    winner = record["winner"]
    params = cands[winner]["params"]

    out_yaml = Path(s.tuned_dir) / s.method / f"{s.protocol}.yaml"
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Tuned {s.method.upper()} ({s.protocol}); status: {record['status']}.\n"
        f"# Written by `python -m tuning`; see {out_yaml.stem}.meta.json.\n"
    )
    out_yaml.write_text(
        header + yaml.safe_dump(stage_yaml(s.method, params), sort_keys=False),
        encoding="utf-8",
    )
    meta = {
        "method": s.method,
        "protocol": s.protocol,
        "status": record["status"],
        "winner": winner,
        "params": params,
        "ranks": list(s.ranks),
        "epochs": s.epochs,
        "runtime_source": s.runtime_source,
        "confirm_seeds": list(s.confirm_seeds),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "benchmark_hint": ({"k": params["infer_steps"]} if s.method == "a3" else {}),
        "decision": record,
    }
    _write(out_yaml.with_suffix(".meta.json"), meta)
    _write(s.dir / "decision.json", record)
    return meta


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
