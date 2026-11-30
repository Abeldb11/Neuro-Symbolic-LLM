"""CLI entry point for hyperparameter tuning (`python -m tuning ...`)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from stages.stage_A.a1 import A1Config
from stages.stage_A.a2 import A2Config
from stages.stage_A.a3 import A3HybridConfig
from stages.stage_base import load_configs
from tuning.objective import (
    ce_constraint_value,
    compute_calibration_stats,
    objectives_to_vector,
)
from tuning.report import generate_comparison_report
from tuning.select import (
    DEFAULT_WEIGHTS,
    CandidateEval,
    select_candidate,
)
from tuning.spaces import (
    default_trial_params,
    load_search_space,
    materialize_trial_config,
    sample_trial_params,
    sampled_to_overrides,
)
from tuning.store import resolve_tuned, save_tuned, tuned_paths
from tuning.trial_runner import (
    METHOD_DEFAULT_CONFIGS,
    TrialObjectives,
    run_trial,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TUNING_SEEDS = (100, 101, 102)
REFERENCE_RANK = 16
CALIBRATION_RANKS = (4, 8, 16)

log = logging.getLogger("tuning")

OBJECTIVE_CLASSES = {
    "a1": (A1Config, "objective"),
    "a2": (A2Config, "objective"),
    "a3": (A3HybridConfig, "a3_hybrid"),
}


def _load_base_config_dict(method: str, *, rank: int = REFERENCE_RANK) -> dict[str, Any]:
    obj_cls, obj_section = OBJECTIVE_CLASSES[method]
    cfg_path = METHOD_DEFAULT_CONFIGS[method]
    cfg = load_configs(cfg_path, obj_cls, objective_section=obj_section, tuned="off")
    d = cfg.to_dict()
    d["adapter"]["rank"] = int(rank)
    if obj_section == "a3_hybrid":
        d["a3_hybrid"] = d.pop("objective")
    return d


def _study_dir(method: str, protocol: str, runs_root: Path) -> Path:
    return runs_root / "tuning" / f"{method}-{protocol}"


def _study_db_url(study_dir: Path) -> str:
    study_dir.mkdir(parents=True, exist_ok=True)
    db_path = (study_dir / "study.db").resolve()
    return f"sqlite:///{db_path}"


def _read_calibration_sigma(study_dir: Path) -> dict[str, float]:
    cal_path = study_dir / "calibration.json"
    if not cal_path.is_file():
        return {"ce": 0.0, "kl": 0.0, "forgetting": 0.0}
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    return {
        "ce": float(data.get("sigma_ce", 0.0)),
        "kl": float(data.get("sigma_kl", 0.0)),
        "forgetting": float(data.get("sigma_forgetting", 0.0)),
    }


def _import_optuna():
    try:
        import optuna
    except ImportError as exc:
        raise ImportError(
            "Optuna is required for tuning commands. Install it with `pip install optuna`."
        ) from exc
    return optuna


def _parse_weights(spec: str | None, protocol: str) -> dict[str, float]:
    if not spec:
        return dict(DEFAULT_WEIGHTS[protocol])
    parsed: dict[str, float] = {}
    for item in spec.split(","):
        if "=" not in item:
            raise ValueError(f"Invalid weight token {item!r}; expected key=val.")
        k, v = item.split("=", 1)
        parsed[k.strip()] = float(v.strip())
    return parsed


def cmd_calibrate(args: argparse.Namespace) -> int:
    study_dir = _study_dir(args.method, args.protocol, args.runs_root)
    study_dir.mkdir(parents=True, exist_ok=True)

    outcomes: list[TrialObjectives] = []
    wall_times: list[float] = []
    seeds = list(TUNING_SEEDS[: args.seeds])

    for r_idx, rank in enumerate(CALIBRATION_RANKS):
        for s_idx, seed in enumerate(seeds):
            trial_dir = study_dir / "calibration" / f"r{rank}_s{seed}"
            base_cfg = _load_base_config_dict(args.method, rank=rank)
            outcome = run_trial(
                method=args.method,
                protocol=args.protocol,
                trial_dir=trial_dir,
                materialized_config=base_cfg,
                rank=rank,
                seed=seed,
                eval_batches=args.eval_batches,
                epochs=args.epochs,
                runtime_source="stories",
                keep_checkpoints=False,
            )
            if not outcome.ok or outcome.objectives is None:
                log.warning(
                    "Calibration run r=%d seed=%d failed: %s",
                    rank,
                    seed,
                    outcome.failure_reason,
                )
                continue
            outcomes.append(outcome.objectives)
            wall_times.append(outcome.wall_time_s)
            if r_idx == 0 and s_idx == 0:
                space = load_search_space(args.method)
                per_study_runs = 15 + 21 + space.default_budget + 72
                projected_s = outcome.wall_time_s * per_study_runs
                log.info(
                    "First run took %.2fs (budget=%d runs/study -> ~%.1fs per study, ~%.1fs across 6 studies)",
                    outcome.wall_time_s,
                    per_study_runs,
                    projected_s,
                    projected_s * 6.0,
                )

    if not outcomes:
        raise RuntimeError("All calibration runs failed; cannot compute noise stats.")

    stats = compute_calibration_stats(
        method=args.method,
        protocol=args.protocol,
        ranks=CALIBRATION_RANKS,
        n_seeds=len(seeds),
        outcomes=outcomes,
        wall_times_s=wall_times,
    )
    for w in stats.warnings:
        log.warning("%s", w)

    out_path = study_dir / "calibration.json"
    out_path.write_text(json.dumps(stats.to_dict(), indent=2) + "\n", encoding="utf-8")
    log.info("Wrote calibration stats to %s", out_path)
    return 0


def cmd_lr_sweep(args: argparse.Namespace) -> int:
    study_dir = _study_dir(args.method, args.protocol, args.runs_root)
    sweep_dir = study_dir / "lr_sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    space = load_search_space(args.method)
    low, high = space.lr_bounds
    grid = np.geomspace(low, high, num=args.points).tolist()
    seed = TUNING_SEEDS[0]

    best_lr = grid[0]
    best_ce = float("inf")
    records: list[dict[str, Any]] = []

    for idx, lr in enumerate(grid):
        mat_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
        mat_cfg["training"]["learning_rate"] = float(lr)
        outcome = run_trial(
            method=args.method,
            protocol=args.protocol,
            trial_dir=sweep_dir / f"lr_{idx}_{lr:.2e}",
            materialized_config=mat_cfg,
            rank=REFERENCE_RANK,
            seed=seed,
            eval_batches=args.eval_batches,
            epochs=args.epochs,
            runtime_source="stories",
            keep_checkpoints=False,
        )
        ce = outcome.objectives.ce if (outcome.ok and outcome.objectives) else float("inf")
        records.append({"lr": float(lr), "ce": ce, "ok": outcome.ok})
        if ce < best_ce:
            best_ce = ce
            best_lr = float(lr)

    if math.isclose(best_lr, low, rel_tol=1e-4) and not args.no_extend:
        ext_lr = low * 0.1
        mat_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
        mat_cfg["training"]["learning_rate"] = float(ext_lr)
        out = run_trial(
            method=args.method,
            protocol=args.protocol,
            trial_dir=sweep_dir / f"lr_ext_low_{ext_lr:.2e}",
            materialized_config=mat_cfg,
            rank=REFERENCE_RANK,
            seed=seed,
            eval_batches=args.eval_batches,
            epochs=args.epochs,
            runtime_source="stories",
            keep_checkpoints=False,
        )
        if out.ok and out.objectives and out.objectives.ce < best_ce:
            best_ce = out.objectives.ce
            best_lr = ext_lr
            low = ext_lr
    elif math.isclose(best_lr, high, rel_tol=1e-4) and not args.no_extend:
        ext_lr = high * 10.0
        mat_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
        mat_cfg["training"]["learning_rate"] = float(ext_lr)
        out = run_trial(
            method=args.method,
            protocol=args.protocol,
            trial_dir=sweep_dir / f"lr_ext_high_{ext_lr:.2e}",
            materialized_config=mat_cfg,
            rank=REFERENCE_RANK,
            seed=seed,
            eval_batches=args.eval_batches,
            epochs=args.epochs,
            runtime_source="stories",
            keep_checkpoints=False,
        )
        if out.ok and out.objectives and out.objectives.ce < best_ce:
            best_ce = out.objectives.ce
            best_lr = ext_lr
            high = ext_lr

    idx_best = min(range(len(grid)), key=lambda i: abs(grid[i] - best_lr))
    narrow_low = float(grid[max(0, idx_best - 1)])
    narrow_high = float(grid[min(len(grid) - 1, idx_best + 1)])
    if best_lr < narrow_low:
        narrow_low = best_lr
    if best_lr > narrow_high:
        narrow_high = best_lr

    alpha_probe: dict[str, Any] = {"ran": False, "include_alpha": False}
    if not args.skip_alpha_probe:
        sigma_ce = _read_calibration_sigma(study_dir)["ce"]
        alpha_ces: dict[int, float] = {}
        for alpha_val in (8, 16, 32):
            mat_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
            mat_cfg["training"]["learning_rate"] = float(best_lr)
            mat_cfg["adapter"]["alpha"] = int(alpha_val)
            out = run_trial(
                method=args.method,
                protocol=args.protocol,
                trial_dir=sweep_dir / f"alpha_{alpha_val}",
                materialized_config=mat_cfg,
                rank=REFERENCE_RANK,
                seed=seed,
                eval_batches=args.eval_batches,
                epochs=args.epochs,
                runtime_source="stories",
                keep_checkpoints=False,
            )
            if out.ok and out.objectives:
                alpha_ces[alpha_val] = out.objectives.ce
        ce_16 = alpha_ces.get(16, best_ce)
        best_other = min(
            (v for k, v in alpha_ces.items() if k != 16), default=ce_16
        )
        include_alpha = (ce_16 - best_other) > (2.0 * max(sigma_ce, 0.0))
        alpha_probe = {
            "ran": True,
            "ces_by_alpha": alpha_ces,
            "include_alpha": include_alpha,
        }

    result = {
        "best_lr": best_lr,
        "best_ce": best_ce,
        "narrowed_lr_bounds": [narrow_low, narrow_high],
        "grid_records": records,
        "alpha_probe": alpha_probe,
    }
    out_path = study_dir / "lr_sweep.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log.info(
        "LR sweep complete: best_lr=%.2e, narrowed=[%.2e, %.2e] -> %s",
        best_lr,
        narrow_low,
        narrow_high,
        out_path,
    )
    return 0


def _build_sampler(optuna, sampler_name: str, seed: int):
    if sampler_name == "nsga2":
        return optuna.samplers.NSGAIISampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed, multivariate=True)


def _trial_json_path(study_dir: Path, trial_number: int) -> Path:
    return study_dir / "trials" / f"trial_{trial_number:04d}" / "trial.json"


def _write_trial_record(
    study_dir: Path, trial_number: int, payload: dict[str, Any]
) -> None:
    p = _trial_json_path(study_dir, trial_number)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def cmd_search(args: argparse.Namespace) -> int:
    space = load_search_space(args.method)
    sweep_path = _study_dir(args.method, args.protocol, args.runs_root) / "lr_sweep.json"
    if sweep_path.is_file() and not args.full_lr_range:
        sweep_data = json.loads(sweep_path.read_text(encoding="utf-8"))
        bounds = sweep_data.get("narrowed_lr_bounds")
        if isinstance(bounds, list) and len(bounds) == 2:
            space = space.with_lr_bounds(float(bounds[0]), float(bounds[1]))

    study_dir = _study_dir(args.method, args.protocol, args.runs_root)
    if args.refine:
        resolved = resolve_tuned(
            args.method,
            args.protocol,
            mode="auto",
            epochs=args.epochs,
            rank=REFERENCE_RANK,
        )
        if resolved.overrides:
            space = space.refined_around(resolved.overrides)

    if args.dry_run:
        base_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
        sample_defaults = default_trial_params(space)
        _ = materialize_trial_config(base_cfg, space, sample_defaults)
        log.info(
            "Dry-run valid for method=%s protocol=%s dims=%d default_budget=%d: %s",
            args.method,
            args.protocol,
            space.num_dims,
            space.default_budget,
            yaml.safe_dump(
                sampled_to_overrides(space, sample_defaults), sort_keys=False
            ).strip(),
        )
        return 0

    optuna = _import_optuna()
    n_trials = space.default_budget if args.trials in (None, "auto") else int(args.trials)
    directions = (
        ["minimize", "minimize", "minimize"]
        if args.protocol == "sequential"
        else ["minimize", "minimize"]
    )
    sigma_ce = _read_calibration_sigma(study_dir)["ce"]

    storage_url = _study_db_url(study_dir)
    study_name = f"{args.method}_{args.protocol}"
    sampler = _build_sampler(optuna, args.sampler, TUNING_SEEDS[0])

    def _constraints(trial):
        vals = trial.user_attrs.get("constraints")
        return list(vals) if vals is not None else [0.0]

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        load_if_exists=True,
        directions=directions,
        sampler=sampler,
        constraints_func=_constraints,
    )

    if len(study.trials) == 0:
        study.enqueue_trial(default_trial_params(space))

    baseline_ce: float | None = None
    for t in study.trials:
        if t.number == 0 and t.values is not None:
            baseline_ce = float(
                t.values[1] if args.protocol == "sequential" else t.values[0]
            )
            break

    seed = TUNING_SEEDS[0]
    penalized = (
        [1.0e9, 1.0e9, 1.0e9]
        if args.protocol == "sequential"
        else [1.0e9, 1.0e9]
    )

    def objective(trial: Any) -> list[float]:
        nonlocal baseline_ce
        sampled = sample_trial_params(space, trial)
        base_cfg = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
        mat_cfg = materialize_trial_config(base_cfg, space, sampled)
        trial_dir = study_dir / "trials" / f"trial_{trial.number:04d}"

        outcome = run_trial(
            method=args.method,
            protocol=args.protocol,
            trial_dir=trial_dir,
            materialized_config=mat_cfg,
            rank=REFERENCE_RANK,
            seed=seed,
            eval_batches=args.eval_batches,
            epochs=args.epochs,
            runtime_source="stories",
            keep_checkpoints=False,
        )

        if not outcome.ok or outcome.objectives is None:
            trial.set_user_attr("status", "failed")
            trial.set_user_attr("failure_reason", outcome.failure_reason or "unknown")
            trial.set_user_attr("constraints", [1.0e6])
            _write_trial_record(
                study_dir,
                trial.number,
                {
                    "trial": trial.number,
                    "status": "failed",
                    "failure_reason": outcome.failure_reason,
                    "params": sampled,
                    "overrides": sampled_to_overrides(space, sampled),
                },
            )
            return penalized

        ce_val = outcome.objectives.ce
        if trial.number == 0 and baseline_ce is None:
            baseline_ce = ce_val

        c_val = ce_constraint_value(ce_val, baseline_ce, sigma_ce)
        trial.set_user_attr("status", "complete")
        trial.set_user_attr("constraints", [c_val])
        trial.set_user_attr("wall_time_s", outcome.wall_time_s)

        _write_trial_record(
            study_dir,
            trial.number,
            {
                "trial": trial.number,
                "status": "complete",
                "params": sampled,
                "overrides": sampled_to_overrides(space, sampled),
                "objectives": {
                    "forgetting": outcome.objectives.forgetting,
                    "ce": outcome.objectives.ce,
                    "kl": outcome.objectives.kl,
                },
                "constraint_ce_delta": c_val,
                "wall_time_s": outcome.wall_time_s,
            },
        )
        return objectives_to_vector(outcome.objectives, protocol=args.protocol)

    existing_done = sum(
        1 for t in study.trials if t.state.name in ("COMPLETE", "FAIL")
    )
    remaining = max(0, n_trials - existing_done)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    return 0


def _collect_completed_trials(study_dir: Path) -> list[dict[str, Any]]:
    trials_dir = study_dir / "trials"
    if not trials_dir.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for p in sorted(trials_dir.glob("trial_*/trial.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") == "complete" and "objectives" in rec:
            records.append(rec)
    return records


def cmd_finalize(args: argparse.Namespace) -> int:
    study_dir = _study_dir(args.method, args.protocol, args.runs_root)
    completed = _collect_completed_trials(study_dir)
    if not completed:
        raise RuntimeError(f"No completed trials found in {study_dir}")

    # Rank candidates by CE + KL (or forgetting on sequential) and take top-K finalists
    def _rank_key(rec: dict[str, Any]) -> float:
        obj = rec["objectives"]
        ce = float(obj["ce"])
        kl = float(obj["kl"])
        forg = float(obj.get("forgetting") or 0.0)
        return (0.5 * forg + 0.35 * ce + 0.15 * kl) if args.protocol == "sequential" else (0.7 * ce + 0.3 * kl)

    ranked = sorted(completed, key=_rank_key)[: args.top_k]
    sigmas = _read_calibration_sigma(study_dir)
    weights = _parse_weights(args.weights, args.protocol)

    # Evaluate untuned baseline and finalists across ranks {4, 8, 16} x 3 seeds (R2)
    eval_seeds = list(TUNING_SEEDS)
    baseline_by_rank: dict[int, dict[str, float]] = {}
    for rank in CALIBRATION_RANKS:
        rows_for_rank: list[dict[str, float]] = []
        for seed in eval_seeds:
            b_cfg = _load_base_config_dict(args.method, rank=rank)
            out = run_trial(
                method=args.method,
                protocol=args.protocol,
                trial_dir=study_dir / "finalize" / f"baseline_r{rank}_s{seed}",
                materialized_config=b_cfg,
                rank=rank,
                seed=seed,
                eval_batches=args.eval_batches,
                epochs=args.epochs,
                runtime_source="stories",
                keep_checkpoints=False,
            )
            if out.ok and out.objectives:
                rows_for_rank.append(
                    {
                        "ce": out.objectives.ce,
                        "kl": out.objectives.kl,
                        "forgetting": out.objectives.forgetting or 0.0,
                    }
                )
        if rows_for_rank:
            baseline_by_rank[rank] = {
                k: float(np.mean([r[k] for r in rows_for_rank])) for k in rows_for_rank[0]
            }

    candidates: list[CandidateEval] = []
    for rec in ranked:
        cid = f"trial_{int(rec['trial']):04d}"
        overrides = rec.get("overrides") or {}
        by_rank: dict[int, list[dict[str, float]]] = {}
        for rank in CALIBRATION_RANKS:
            rank_rows: list[dict[str, float]] = []
            for seed in eval_seeds:
                base_cfg = _load_base_config_dict(args.method, rank=rank)
                mat_cfg = {**base_cfg}
                for sec, sec_vals in overrides.items():
                    if isinstance(sec_vals, dict) and sec in mat_cfg and isinstance(mat_cfg[sec], dict):
                        mat_cfg[sec] = {**mat_cfg[sec], **sec_vals}
                out = run_trial(
                    method=args.method,
                    protocol=args.protocol,
                    trial_dir=study_dir / "finalize" / f"{cid}_r{rank}_s{seed}",
                    materialized_config=mat_cfg,
                    rank=rank,
                    seed=seed,
                    eval_batches=args.eval_batches,
                    epochs=args.epochs,
                    runtime_source="stories",
                    keep_checkpoints=False,
                )
                if out.ok and out.objectives:
                    rank_rows.append(
                        {
                            "ce": out.objectives.ce,
                            "kl": out.objectives.kl,
                            "forgetting": out.objectives.forgetting or 0.0,
                        }
                    )
            by_rank[rank] = rank_rows
        candidates.append(
            CandidateEval(candidate_id=cid, overrides=overrides, by_rank=by_rank)
        )

    sel = select_candidate(
        candidates,
        protocol=args.protocol,
        baseline_by_rank=baseline_by_rank,
        sigma_by_obj=sigmas,
        weights=weights,
        selector=args.selector,
    )
    if sel.winner_id is None:
        raise RuntimeError("No candidate selected during finalize.")

    winner_cand = next(c for c in candidates if c.candidate_id == sel.winner_id)
    base_cfg_ref = _load_base_config_dict(args.method, rank=REFERENCE_RANK)
    meta = {
        "method": args.method,
        "protocol": args.protocol,
        "winner_id": sel.winner_id,
        "epochs": args.epochs or base_cfg_ref["training"]["epochs"],
        "batch_size": base_cfg_ref["training"]["batch_size"],
        "seq_len": base_cfg_ref["training"]["seq_len"],
        "model": base_cfg_ref["training"]["model"],
        "runtime_source": "stories",
        "ranks_validated": list(CALIBRATION_RANKS),
        "seeds_validated": list(eval_seeds),
        "weights": sel.effective_weights,
        "tied_objectives": sel.tied_objectives,
        "sigma": sigmas,
        "candidates_scored": sel.scores,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    yaml_path, meta_path = save_tuned(
        args.method,
        args.protocol,
        winner_cand.overrides,
        meta,
        repo_root=REPO_ROOT,
    )
    (study_dir / "selection.json").write_text(
        json.dumps(
            {
                "winner_id": sel.winner_id,
                "tied_objectives": sel.tied_objectives,
                "effective_weights": sel.effective_weights,
                "disqualified_ids": sel.disqualified_ids,
                "scores": sel.scores,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log.info("Wrote winner (%s) to %s and %s", sel.winner_id, yaml_path, meta_path)
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    study_dir = _study_dir(args.method, args.protocol, args.runs_root)
    completed = _collect_completed_trials(study_dir)
    if not completed:
        raise RuntimeError(f"No completed trials in {study_dir}")

    sigmas = _read_calibration_sigma(study_dir)
    weights = _parse_weights(args.weights, args.protocol)
    candidates = [
        CandidateEval(
            candidate_id=f"trial_{int(rec['trial']):04d}",
            overrides=rec.get("overrides") or {},
            by_rank={
                REFERENCE_RANK: [
                    {
                        "ce": float(rec["objectives"]["ce"]),
                        "kl": float(rec["objectives"]["kl"]),
                        "forgetting": float(rec["objectives"].get("forgetting") or 0.0),
                    }
                ]
            },
        )
        for rec in completed
    ]
    baseline_by_rank = {REFERENCE_RANK: {"ce": 0.0, "kl": 0.0, "forgetting": 0.0}}
    for rec in completed:
        if int(rec["trial"]) == 0:
            baseline_by_rank = {
                REFERENCE_RANK: {
                    "ce": float(rec["objectives"]["ce"]),
                    "kl": float(rec["objectives"]["kl"]),
                    "forgetting": float(rec["objectives"].get("forgetting") or 0.0),
                }
            }
            break

    sel = select_candidate(
        candidates,
        protocol=args.protocol,
        baseline_by_rank=baseline_by_rank,
        sigma_by_obj=sigmas,
        weights=weights,
        selector=args.selector,
    )
    print(
        json.dumps(
            {
                "winner_id": sel.winner_id,
                "tied_objectives": sel.tied_objectives,
                "effective_weights": sel.effective_weights,
                "top_5": sel.scores[:5],
            },
            indent=2,
        )
    )
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    yaml_path, meta_path = tuned_paths(args.method, args.protocol, repo_root=REPO_ROOT)
    print(f"Tuned YAML: {yaml_path} (exists={yaml_path.is_file()})")
    if yaml_path.is_file():
        print(yaml_path.read_text(encoding="utf-8").strip())
    print(f"Tuned Meta: {meta_path} (exists={meta_path.is_file()})")
    if meta_path.is_file():
        print(meta_path.read_text(encoding="utf-8").strip())
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    sigmas = {"ce": 0.0, "kl": 0.0, "forgetting": 0.0}
    if args.method and args.protocol:
        sigmas = _read_calibration_sigma(
            _study_dir(args.method, args.protocol, args.runs_root)
        )
    md = generate_comparison_report(
        tuned_dir=args.tuned_dir,
        untuned_dir=args.untuned_dir,
        sigma_ce=sigmas["ce"],
        sigma_kl=sigmas["kl"],
        sigma_forgetting=sigmas["forgetting"],
        protocol=args.protocol or "sequential",
    )
    if args.out:
        args.out.write_text(md, encoding="utf-8")
        log.info("Wrote report to %s", args.out)
    else:
        print(md)
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    for method in args.methods:
        for protocol in args.protocols:
            common = argparse.Namespace(
                method=method,
                protocol=protocol,
                epochs=args.epochs,
                eval_batches=args.eval_batches,
                runs_root=args.runs_root,
                seeds=5,
                points=7,
                no_extend=False,
                skip_alpha_probe=False,
                trials="auto",
                sampler="tpe",
                refine=False,
                full_lr_range=False,
                rank_mode="reference",
                dry_run=args.dry_run,
                top_k=8,
                weights=None,
                selector="weighted",
            )
            cmd_calibrate(common)
            cmd_lr_sweep(common)
            cmd_search(common)
            if not args.dry_run:
                cmd_finalize(common)
    return 0


def _common_study_parser(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--method", choices=("a1", "a2", "a3"), required=True)
    sub.add_argument(
        "--protocol", choices=("sequential", "joint"), required=True
    )
    sub.add_argument("--epochs", type=int, default=None)
    sub.add_argument("--eval-batches", type=int, default=32)
    sub.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tuning", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_cal = subparsers.add_parser("calibrate", help="Calibrate score noise sigma")
    _common_study_parser(p_cal)
    p_cal.add_argument("--seeds", type=int, default=5)
    p_cal.set_defaults(func=cmd_calibrate)

    p_lr = subparsers.add_parser("lr-sweep", help="Sweep learning rate and probe alpha")
    _common_study_parser(p_lr)
    p_lr.add_argument("--points", type=int, default=7)
    p_lr.add_argument("--no-extend", action="store_true", default=False)
    p_lr.add_argument("--skip-alpha-probe", action="store_true", default=False)
    p_lr.set_defaults(func=cmd_lr_sweep)

    p_search = subparsers.add_parser("search", help="Run multi-objective search")
    _common_study_parser(p_search)
    p_search.add_argument("--trials", type=str, default="auto")
    p_search.add_argument("--sampler", choices=("tpe", "nsga2"), default="tpe")
    p_search.add_argument("--refine", action="store_true", default=False)
    p_search.add_argument("--full-lr-range", action="store_true", default=False)
    p_search.add_argument(
        "--rank-mode", choices=("reference", "average"), default="reference"
    )
    p_search.add_argument("--dry-run", action="store_true", default=False)
    p_search.set_defaults(func=cmd_search)

    p_fin = subparsers.add_parser("finalize", help="Replicate top-k finalists and save winner")
    _common_study_parser(p_fin)
    p_fin.add_argument("--top-k", type=int, default=8)
    p_fin.add_argument("--weights", type=str, default=None)
    p_fin.add_argument(
        "--selector", choices=("weighted", "lexicographic"), default="weighted"
    )
    p_fin.set_defaults(func=cmd_finalize)

    p_sel = subparsers.add_parser("select", help="Re-select without retraining")
    _common_study_parser(p_sel)
    p_sel.add_argument("--weights", type=str, default=None)
    p_sel.add_argument(
        "--selector", choices=("weighted", "lexicographic"), default="weighted"
    )
    p_sel.set_defaults(func=cmd_select)

    p_show = subparsers.add_parser("show", help="Show active tuned config and metadata")
    p_show.add_argument("--method", choices=("a1", "a2", "a3"), required=True)
    p_show.add_argument("--protocol", choices=("sequential", "joint"), required=True)
    p_show.set_defaults(func=cmd_show)

    p_rep = subparsers.add_parser("report", help="Compare tuned vs untuned benchmark runs")
    p_rep.add_argument("--tuned-dir", type=Path, required=True)
    p_rep.add_argument("--untuned-dir", type=Path, required=True)
    p_rep.add_argument("--method", choices=("a1", "a2", "a3"), default=None)
    p_rep.add_argument("--protocol", choices=("sequential", "joint"), default=None)
    p_rep.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p_rep.add_argument("--out", type=Path, default=None)
    p_rep.set_defaults(func=cmd_report)

    p_all = subparsers.add_parser("all", help="Run full tuning workflow across studies")
    p_all.add_argument("--methods", nargs="+", default=["a1", "a2", "a3"])
    p_all.add_argument("--protocols", nargs="+", default=["sequential", "joint"])
    p_all.add_argument("--epochs", type=int, default=None)
    p_all.add_argument("--eval-batches", type=int, default=32)
    p_all.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    p_all.add_argument("--dry-run", action="store_true", default=False)
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
