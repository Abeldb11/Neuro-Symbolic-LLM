"""Storage, validation, staleness checks, and merging for tuned hyperparameters."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_SECTIONS = frozenset({"adapter", "training", "objective", "a3_hybrid"})

FORBIDDEN_KEYS = frozenset(
    {
        "seed",
        "rank",
        "epochs",
        "batch_size",
        "seq_len",
        "model",
        "eval_batches",
        "test_batches",
        "jit",
        "output_dir",
        "alpha",
        "infer_steps",
    }
)

HARD_STALENESS_FIELDS = (
    "method",
    "protocol",
    "epochs",
    "batch_size",
    "seq_len",
    "model",
    "runtime_source",
)

VALIDATED_RANKS_DEFAULT = frozenset({4, 8, 16})


@dataclass(frozen=True)
class TunedResolution:
    source: str | None = None
    sha256: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


def _check_keys_recursive(
    data: Mapping[str, Any], forbidden: frozenset[str], prefix: str = ""
) -> None:
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if key in forbidden:
            raise ValueError(
                f"Forbidden key in tuned config: {full_key!r}. "
                "Tuned files may not contain protocol or experimental keys."
            )
        if isinstance(value, Mapping):
            _check_keys_recursive(value, forbidden, prefix=full_key)


def validate_tuned_payload(
    data: Mapping[str, Any], *, allow_alpha: bool = False
) -> None:
    """Reject unknown top-level sections or forbidden protocol/experimental keys."""
    if not isinstance(data, Mapping):
        raise ValueError("Tuned configuration must be a YAML mapping.")
    unknown = sorted(set(data) - ALLOWED_SECTIONS)
    if unknown:
        raise ValueError(
            f"Unknown sections in tuned config: {unknown}. "
            f"Allowed: {sorted(ALLOWED_SECTIONS)}."
        )
    forbidden = FORBIDDEN_KEYS - {"alpha"} if allow_alpha else FORBIDDEN_KEYS
    for section, body in data.items():
        if not isinstance(body, Mapping):
            raise ValueError(f"Tuned config section {section!r} must be a mapping.")
        _check_keys_recursive(body, forbidden, prefix=section)


def deep_merge(
    base: Mapping[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Recursively merge two mappings without mutating inputs."""
    out = copy.deepcopy(dict(base))
    for key, val in overrides.items():
        if isinstance(val, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _log_overrides(
    base: Mapping[str, Any],
    overrides: Mapping[str, Any],
    logger: logging.Logger,
    prefix: str = "",
) -> None:
    for key, new_val in overrides.items():
        full_key = f"{prefix}.{key}" if prefix else key
        old_val = base.get(key) if isinstance(base, Mapping) else None
        if isinstance(new_val, Mapping):
            _log_overrides(
                old_val if isinstance(old_val, Mapping) else {},
                new_val,
                logger,
                prefix=full_key,
            )
        else:
            logger.info("%s %s -> %s (tuned)", full_key, old_val, new_val)


def apply_tuned_overrides(
    base_sections: Mapping[str, Any],
    overrides: Mapping[str, Any],
    *,
    objective_section: str = "objective",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Merge tuned overrides into stage sections and log every override."""
    normalized = dict(overrides)
    if (
        objective_section == "a3_hybrid"
        and "objective" in normalized
        and "a3_hybrid" not in normalized
    ):
        normalized["a3_hybrid"] = normalized.pop("objective")
    if logger is not None:
        _log_overrides(base_sections, normalized, logger)
    return deep_merge(base_sections, normalized)


def tuned_paths(
    method: str, protocol: str, *, repo_root: Path | None = None
) -> tuple[Path, Path]:
    root = repo_root or REPO_ROOT
    base = root / "configs" / "tuned" / method
    return base / f"{protocol}.yaml", base / f"{protocol}.meta.json"


def save_tuned(
    method: str,
    protocol: str,
    overrides: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
    allow_alpha: bool = False,
) -> tuple[Path, Path]:
    """Validate and write tuned YAML and companion .meta.json."""
    validate_tuned_payload(overrides, allow_alpha=allow_alpha)
    yaml_path, meta_path = tuned_paths(method, protocol, repo_root=repo_root)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        yaml.safe_dump(dict(overrides), sort_keys=False), encoding="utf-8"
    )
    meta_path.write_text(json.dumps(dict(meta), indent=2) + "\n", encoding="utf-8")
    return yaml_path, meta_path


def resolve_tuned(
    method: str | None = None,
    protocol: str | None = None,
    *,
    mode: str | Path | None = "auto",
    epochs: int | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    model: str | None = None,
    runtime_source: str | None = None,
    rank: int | None = None,
    repo_root: Path | None = None,
    allow_alpha: bool = False,
) -> TunedResolution:
    """Resolve, validate, and staleness-check a tuned hyperparameter file."""
    if mode is None or str(mode).lower() == "off":
        return TunedResolution()

    if str(mode).lower() == "auto":
        if not method or not protocol:
            return TunedResolution()
        yaml_path, meta_path = tuned_paths(method, protocol, repo_root=repo_root)
        if not yaml_path.is_file():
            return TunedResolution()
    else:
        yaml_path = Path(mode)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Tuned config not found: {yaml_path}")
        meta_path = yaml_path.with_suffix(".meta.json")

    raw_bytes = yaml_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    overrides = yaml.safe_load(raw_bytes.decode("utf-8")) or {}
    validate_tuned_payload(overrides, allow_alpha=allow_alpha)

    meta: dict[str, Any] | None = None
    warnings_list: list[str] = []

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        current = {
            "method": method,
            "protocol": protocol,
            "epochs": epochs,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "model": model,
            "runtime_source": runtime_source,
        }
        hard_mismatches = [
            f"{k}: tuned={meta[k]!r} != current={current[k]!r}"
            for k in HARD_STALENESS_FIELDS
            if k in meta and current.get(k) is not None and meta[k] != current[k]
        ]
        if hard_mismatches:
            msg = (
                f"Hard staleness mismatch for {yaml_path} "
                f"({'; '.join(hard_mismatches)}). Falling back to defaults."
            )
            log.warning(msg)
            warnings_list.append(msg)
            return TunedResolution(
                source=str(yaml_path),
                sha256=sha256,
                overrides={},
                meta=meta,
                warnings=warnings_list,
            )

        validated_ranks = set(meta.get("ranks_validated", VALIDATED_RANKS_DEFAULT))
        if rank is not None and rank not in validated_ranks:
            msg = (
                f"Soft staleness warning for {yaml_path}: "
                f"rank={rank} not in validated ranks {sorted(validated_ranks)}."
            )
            log.warning(msg)
            warnings_list.append(msg)

    return TunedResolution(
        source=str(yaml_path),
        sha256=sha256,
        overrides=dict(overrides),
        meta=meta,
        warnings=warnings_list,
    )
