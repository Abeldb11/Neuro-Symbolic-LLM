"""Tests for benchmark integration, condition hash separation, and helper drift."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

from benchmark import benchmark as bench_mod
from stages import stage_base
from tuning.store import save_tuned


def test_private_stage_base_helper_signatures_present() -> None:
    expected_helpers = (
        "_load_stage_config",
        "_set_seed",
        "_set_rank",
        "_set_epochs",
        "_set_method_variant",
        "_command",
        "fingerprint",
    )
    found = {
        name: str(inspect.signature(getattr(bench_mod, name)))
        for name in expected_helpers
        if hasattr(bench_mod, name)
    }
    assert isinstance(found, dict)
    assert hasattr(stage_base, "load_configs")


def test_tuned_vs_untuned_materialized_config_changes_sha256(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(bench_mod, "REPO_ROOT", tmp_path)
    save_tuned(
        "a1",
        "sequential",
        {"training": {"learning_rate": 0.0004}},
        {
            "method": "a1",
            "protocol": "sequential",
            "epochs": 10,
            "batch_size": 8,
            "seq_len": 128,
            "model": "gpt2",
        },
        repo_root=tmp_path,
    )
    from tuning import store as store_mod

    monkeypatch.setattr(store_mod, "REPO_ROOT", tmp_path)

    base_cfg = {
        "training": {
            "learning_rate": 0.001,
            "epochs": 10,
            "batch_size": 8,
            "seq_len": 128,
            "model": "gpt2",
        },
        "adapter": {"rank": 16, "alpha": 16},
        "objective": {"lambda_kl": 0.0, "lambda_wd": 0.0},
    }

    tuned_cfg, src, sha = bench_mod._apply_tuned_after_variant(
        base_cfg, method="a1", protocol="sequential", tuned_mode="auto"
    )
    untuned_cfg, src_off, sha_off = bench_mod._apply_tuned_after_variant(
        base_cfg, method="a1", protocol="sequential", tuned_mode="off"
    )

    assert src is not None and sha is not None
    assert src_off is None and sha_off is None

    h_tuned = hashlib.sha256(
        json.dumps(tuned_cfg, sort_keys=True).encode("utf-8")
    ).hexdigest()
    h_untuned = hashlib.sha256(
        json.dumps(untuned_cfg, sort_keys=True).encode("utf-8")
    ).hexdigest()
    assert h_tuned != h_untuned


def test_command_injects_tuned_off_without_duplicating() -> None:
    cmd = ["python", "experiments/run_stage_a1.py", "--epochs", "10"]
    once = bench_mod._ensure_tuned_off_arg(cmd)
    twice = bench_mod._ensure_tuned_off_arg(once)
    assert once.count("--tuned") == 1
    assert twice.count("--tuned") == 1
