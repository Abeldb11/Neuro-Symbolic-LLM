"""Search spaces, targets and default values, one entry per method.

The three methods are tuned independently: nothing here is shared between them
except the learning-rate parameter definition.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

METHODS = ("a1", "a2", "a3")

# Targets minimised by each study (all measured on validation, unweighted).
OBJECTIVES: dict[str, tuple[str, ...]] = {
    "a1": ("task", "kl"),
    "a2": ("task", "hid", "cpc"),
    "a3": ("task", "pc"),
}
# Targets other than task loss; the winner is chosen on these inside the gate.
SECONDARY: dict[str, tuple[str, ...]] = {
    m: tuple(t for t in objs if t != "task") for m, objs in OBJECTIVES.items()
}

# Settings that change what a loss term means; fixed in the main study.
ARMS = {"a1": None, "a2": "full", "a3": None}
REFERENCE_ARM = {"a2": "a1_mode"}  # A2 with every auxiliary term off


@dataclass(frozen=True)
class Param:
    """One hyperparameter.

    ``kind``: ``log`` (log-uniform float), ``log0`` (log-uniform float, or exactly 0
    when switched off) or ``cat`` (categorical). ``path`` is the dotted location in
    the stage yaml.
    """

    name: str
    path: str
    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None


_LR = Param("lr", "training.learning_rate", "log", 1e-3, 1e-4, 3e-3)

SPACES: dict[str, tuple[Param, ...]] = {
    "a1": (
        _LR,
        Param("lambda_kl", "objective.lambda_kl", "log0", 0.0, 1e-3, 1.0),
        Param("lambda_wd", "objective.lambda_wd", "log0", 0.0, 1e-6, 1e-2),
    ),
    "a2": (
        _LR,
        Param("lambda_kl", "objective.lambda_kl", "log0", 0.0, 1e-3, 1.0),
        Param("lambda_wd", "objective.lambda_wd", "log0", 0.0, 1e-6, 1e-2),
        # Auxiliary weights stay strictly positive: a weight of 0 switches the term
        # (and its predictor / heads) off, so its target would not exist.
        Param("lambda_hid", "objective.hid.weight", "log", 0.1, 1e-3, 1.0),
        Param("lambda_cp", "objective.cpc.weight", "log", 0.05, 1e-3, 0.5),
        Param("lambda_stab", "objective.stab.weight", "log", 0.1, 1e-3, 1.0),
        Param(
            "ff_dim",
            "objective.hid.predictor.ff_dim",
            "cat",
            256,
            choices=(128, 256, 512),
        ),
        Param(
            "predictor_lr_mult",
            "objective.hid.predictor_lr_mult",
            "log",
            1.0,
            0.3,
            10.0,
        ),
        Param(
            "predict_delta",
            "objective.hid.predictor.predict_delta",
            "cat",
            False,
            choices=(False, True),
        ),
    ),
    "a3": (
        _LR,
        Param("infer_steps", "a3_hybrid.infer_steps", "cat", 4, choices=(2, 4, 8)),
        Param("eta_z", "a3_hybrid.eta_z", "log", 0.1, 0.02, 0.5),
        Param("sigma2", "a3_hybrid.sigma2", "log", 1.0, 0.1, 10.0),
        Param("lambda_kl", "a3_hybrid.lambda_kl", "log0", 0.0, 1e-3, 1.0),
        Param(
            "predictor_init_std", "a3_hybrid.predictor_init_std", "log", 1e-3, 1e-4, 0.1
        ),
        Param(
            "projection_init_std",
            "a3_hybrid.projection_init_std",
            "log",
            0.1,
            1e-2,
            0.5,
        ),
    ),
}

LR_GRID = (1e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 3e-3)


def default_params(method: str) -> dict[str, Any]:
    return {p.name: p.default for p in SPACES[method]}


def suggest(trial: Any, method: str) -> dict[str, Any]:
    """Sample one configuration from an Optuna trial (define-by-run)."""
    out: dict[str, Any] = {}
    for p in SPACES[method]:
        if p.kind == "log":
            out[p.name] = trial.suggest_float(p.name, p.low, p.high, log=True)
        elif p.kind == "log0":
            on = trial.suggest_categorical(f"{p.name}__on", [False, True])
            out[p.name] = (
                trial.suggest_float(p.name, p.low, p.high, log=True) if on else 0.0
            )
        elif p.kind == "cat":
            out[p.name] = trial.suggest_categorical(p.name, list(p.choices))
        else:
            raise ValueError(f"unknown param kind {p.kind!r}")
    return out


def default_trial_params(method: str) -> dict[str, Any]:
    """Optuna-side encoding of the default configuration (trial 0)."""
    out: dict[str, Any] = {}
    for p in SPACES[method]:
        if p.kind == "log0":
            out[f"{p.name}__on"] = bool(p.default)
            if p.default:
                out[p.name] = p.default
        else:
            out[p.name] = p.default
    return out


def param_distance(method: str, a: dict[str, Any], b: dict[str, Any]) -> float:
    """Normalised distance between two configurations (0 = identical)."""
    total = 0.0
    for p in SPACES[method]:
        x, y = a[p.name], b[p.name]
        if p.kind == "cat":
            total += 0.0 if x == y else 1.0
        else:
            lo = math.log10(p.low)
            span = math.log10(p.high) - lo
            fx = math.log10(x) if x > 0 else lo - 1.0
            fy = math.log10(y) if y > 0 else lo - 1.0
            total += abs(fx - fy) / span
    return total


def set_path(config: dict[str, Any], path: str, value: Any) -> None:
    node = config
    *parents, leaf = path.split(".")
    for key in parents:
        nxt = node.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            node[key] = nxt
        node = nxt
    node[leaf] = value


def apply_params(method: str, config: dict[str, Any], params: dict[str, Any]) -> None:
    """Write ``params`` into a stage-yaml dict in place."""
    known = {p.name: p for p in SPACES[method]}
    unknown = sorted(set(params) - set(known))
    if unknown:
        raise KeyError(f"unknown {method} hyperparameters: {unknown}")
    for name, value in params.items():
        set_path(config, known[name].path, value)
