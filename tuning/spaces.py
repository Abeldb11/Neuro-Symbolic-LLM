"""Search space definitions, sampling, warm-start, and config materialization."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tuning.store import deep_merge

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ParamSpec:
    name: str
    kind: str  # "float" | "gated_float"
    path: str
    low: float
    high: float
    log: bool
    default: Any
    off_value: float = 0.0
    default_enabled: bool = False


@dataclass(frozen=True)
class SearchSpace:
    method: str
    params: tuple[ParamSpec, ...]
    lr_bounds: tuple[float, float] = (1.0e-5, 1.0e-2)
    extra: dict[str, Any] | None = None

    @property
    def num_dims(self) -> int:
        return len(self.params)

    @property
    def default_budget(self) -> int:
        return 20 * self.num_dims

    def with_lr_bounds(self, low: float, high: float) -> SearchSpace:
        updated = []
        for p in self.params:
            if p.name == "learning_rate":
                updated.append(
                    ParamSpec(
                        name=p.name,
                        kind=p.kind,
                        path=p.path,
                        low=float(low),
                        high=float(high),
                        log=p.log,
                        default=p.default,
                        off_value=p.off_value,
                        default_enabled=p.default_enabled,
                    )
                )
            else:
                updated.append(p)
        return SearchSpace(
            method=self.method,
            params=tuple(updated),
            lr_bounds=(float(low), float(high)),
            extra=copy.deepcopy(self.extra),
        )

    def refined_around(
        self, center_overrides: Mapping[str, Any], factor: float = 0.25
    ) -> SearchSpace:
        """Narrow continuous bounds around a saved best configuration."""
        flat = flatten_overrides(center_overrides)
        updated = []
        for p in self.params:
            val = flat.get(p.path)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                if p.log:
                    span = (math.log10(p.high) - math.log10(p.low)) * factor
                    c = math.log10(float(val))
                    new_low = max(p.low, 10.0 ** (c - span))
                    new_high = min(p.high, 10.0 ** (c + span))
                else:
                    span = (p.high - p.low) * factor
                    new_low = max(p.low, float(val) - span)
                    new_high = min(p.high, float(val) + span)
                if new_high <= new_low:
                    new_low, new_high = p.low, p.high
                updated.append(
                    ParamSpec(
                        name=p.name,
                        kind=p.kind,
                        path=p.path,
                        low=new_low,
                        high=new_high,
                        log=p.log,
                        default=p.default,
                        off_value=p.off_value,
                        default_enabled=p.default_enabled,
                    )
                )
            else:
                updated.append(p)
        return SearchSpace(
            method=self.method,
            params=tuple(updated),
            lr_bounds=self.lr_bounds,
            extra=copy.deepcopy(self.extra),
        )


def set_nested_path(target: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    cur = target
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def get_nested_path(source: Mapping[str, Any], dotted_path: str, default: Any = None) -> Any:
    parts = dotted_path.split(".")
    cur: Any = source
    for part in parts:
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def flatten_overrides(nested: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in nested.items():
        full = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(flatten_overrides(v, full))
        else:
            out[full] = v
    return out


def load_search_space(method: str, *, repo_root: Path | None = None) -> SearchSpace:
    root = repo_root or REPO_ROOT
    path = root / "configs" / "tuning" / f"{method}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Search space config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw_params = raw.get("params") or {}
    specs: list[ParamSpec] = []
    for name, cfg in raw_params.items():
        specs.append(
            ParamSpec(
                name=name,
                kind=cfg["type"],
                path=cfg["path"],
                low=float(cfg["low"]),
                high=float(cfg["high"]),
                log=bool(cfg.get("log", False)),
                default=cfg.get("default"),
                off_value=float(cfg.get("off_value", 0.0)),
                default_enabled=bool(cfg.get("default_enabled", False)),
            )
        )
    lr_bounds_raw = raw.get("lr_bounds", [1.0e-5, 1.0e-2])
    known_keys = {"method", "params", "lr_bounds"}
    extra = {k: v for k, v in raw.items() if k not in known_keys}
    return SearchSpace(
        method=raw.get("method", method),
        params=tuple(specs),
        lr_bounds=(float(lr_bounds_raw[0]), float(lr_bounds_raw[1])),
        extra=extra,
    )


def default_trial_params(space: SearchSpace) -> dict[str, Any]:
    """Return parameter values representing the untuned default (trial 0)."""
    out: dict[str, Any] = {}
    for p in space.params:
        if p.kind == "gated_float":
            out[f"{p.name}_enabled"] = bool(p.default_enabled)
            out[f"{p.name}_val"] = float(p.default if p.default else p.low)
        else:
            out[p.name] = float(p.default)
    return out


def sample_trial_params(space: SearchSpace, trial: Any) -> dict[str, Any]:
    """Sample candidate parameters from an Optuna trial according to SearchSpace."""
    sampled: dict[str, Any] = {}
    for p in space.params:
        if p.kind == "gated_float":
            enabled = trial.suggest_categorical(f"{p.name}_enabled", [False, True])
            val = trial.suggest_float(
                f"{p.name}_val", p.low, p.high, log=p.log
            )
            sampled[f"{p.name}_enabled"] = bool(enabled)
            sampled[f"{p.name}_val"] = float(val)
        elif p.kind == "float":
            val = trial.suggest_float(p.name, p.low, p.high, log=p.log)
            sampled[p.name] = float(val)
        else:
            raise ValueError(f"Unsupported parameter type: {p.kind!r}")
    return sampled


def sampled_to_overrides(space: SearchSpace, sampled: Mapping[str, Any]) -> dict[str, Any]:
    """Convert sampled flat trial dict into nested config overrides."""
    overrides: dict[str, Any] = {}
    for p in space.params:
        if p.kind == "gated_float":
            enabled = bool(sampled.get(f"{p.name}_enabled", False))
            if enabled:
                val = float(sampled[f"{p.name}_val"])
            else:
                val = float(p.off_value)
            set_nested_path(overrides, p.path, val)
        else:
            set_nested_path(overrides, p.path, float(sampled[p.name]))
    return overrides


def materialize_trial_config(
    base_config: Mapping[str, Any],
    space: SearchSpace,
    sampled: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply sampled trial overrides onto a base stage config dictionary."""
    overrides = sampled_to_overrides(space, sampled)
    return deep_merge(base_config, overrides)
