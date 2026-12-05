"""The tuning package drives the benchmark's own config and command builders."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from benchmark import benchmark as bm
from tuning import trials
from tuning.spaces import default_params


def _spec(method="a2", arm="full"):
    return bm.RunSpec(
        method=method,
        seed=0,
        protocol="sequential",
        run_id="r",
        config="",
        output_dir="o",
        run_name="n",
        a2_arm=arm,
    )


def test_arm_full_keeps_tuned_weights_but_still_defaults_when_unset():
    cfg = {
        "objective": {
            "cpc": {"weight": 0.3},
            "hid": {"weight": 0.02},
            "stab": {"weight": 0.0},
        }
    }
    bm._set_method_variant(cfg, _spec())
    obj = cfg["objective"]
    assert obj["cpc"]["weight"] == 0.3 and obj["hid"]["weight"] == 0.02
    assert obj["stab"]["weight"] == 0.1  # unset -> the benchmark default
    assert obj["cpc"]["positive"] == "base" and obj["hid_detach_input"] is False
    empty = {}
    bm._set_method_variant(empty, _spec())
    assert (
        empty["objective"]["cpc"]["weight"],
        empty["objective"]["hid"]["weight"],
    ) == (0.05, 0.1)


def test_stage_config_uses_the_tuned_dir_when_set(tmp_path, monkeypatch):
    (tmp_path / "a1").mkdir()
    (tmp_path / "a1" / "joint.yaml").write_text("training: {learning_rate: 0.0003}\n")
    monkeypatch.delenv("BENCHMARK_TUNED_DIR", raising=False)
    assert bm._stage_config("a1", "joint") == bm.DEFAULT_CONFIGS["a1"]
    monkeypatch.setenv("BENCHMARK_TUNED_DIR", str(tmp_path))
    assert bm._stage_config("a1", "joint") == tmp_path / "a1" / "joint.yaml"
    assert bm._stage_config("a1", "sequential") == bm.DEFAULT_CONFIGS["a1"]
    assert bm._stage_config("a2", "joint") == bm.DEFAULT_CONFIGS["a2"]


def test_default_expand_specs_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCHMARK_TUNED_DIR", raising=False)
    specs = bm.expand_specs(
        tmp_path,
        seeds=[0],
        methods=["a1", "a2"],
        k_values=[4],
        rank_values=[4],
        runtime_source="stories",
    )
    assert {s.config for s in specs} == {
        str(bm.DEFAULT_CONFIGS["a1"]),
        str(bm.DEFAULT_CONFIGS["a2"]),
    }


@pytest.mark.parametrize(
    "method,arm", [("a1", None), ("a2", "full"), ("a2", "a1_mode"), ("a3", None)]
)
def test_subprocess_executor_builds_the_benchmark_command(
    tmp_path, monkeypatch, method, arm
):
    seen = {}

    def fake_run(command, **kw):
        seen["command"] = command
        out = tmp_path / "out" / "run"
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps({"ok": True}))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(trials.subprocess, "run", fake_run)
    params = {**default_params(method), "lr": 5e-4}
    job = trials.make_job(
        method,
        "joint",
        params,
        rank=8,
        seed=3,
        epochs=2,
        runtime_source="stories",
        arm="default" if arm is None or method != "a2" else arm,
    )
    if method == "a2":
        params = {**params, "lambda_cp": 0.2}
        job = trials.make_job(
            method,
            "joint",
            params,
            rank=8,
            seed=3,
            epochs=2,
            runtime_source="stories",
            arm=arm,
        )
    tmp_path.mkdir(exist_ok=True)
    assert trials.subprocess_executor(job, tmp_path) == {"ok": True}
    cmd = seen["command"]
    cfg = yaml.safe_load(Path(cmd[cmd.index("--config") + 1]).read_text())
    assert cfg["training"]["learning_rate"] == 5e-4
    assert cfg["adapter"]["rank"] == 8 and cfg["training"]["epochs"] == 2
    assert cmd[cmd.index("--training-mode") + 1] == "joint"
    assert cmd[cmd.index("--runtime-source") + 1] == "stories"
    if method == "a2":
        assert cmd[cmd.index("--arm") + 1] == arm
        if arm == "full":
            assert cfg["objective"]["cpc"]["weight"] == 0.2
    else:
        assert "--arm" not in cmd
