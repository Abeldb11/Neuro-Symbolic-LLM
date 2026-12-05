import json
import os

import pytest
import yaml

from tuning import study
from tuning.spaces import SPACES


@pytest.fixture(autouse=True)
def fake(monkeypatch):
    monkeypatch.setenv("TUNING_EXECUTOR", "tests.tuning.fake_executor:execute")


def settings(tmp_path, method, protocol="sequential", **kw):
    return study.Settings(
        method=method,
        protocol=protocol,
        work_dir=tmp_path / "work",
        tuned_dir=tmp_path / "tuned",
        n_trials=kw.pop("n_trials", 16),
        calib_seeds=(0, 1, 2),
        confirm_seeds=(10, 11),
        **kw,
    )


@pytest.mark.parametrize("method", ["a1", "a2", "a3"])
def test_all_phases_end_to_end(tmp_path, method):
    s = settings(tmp_path, method)
    for phase in (
        study.calibrate,
        study.lr_sweep,
        study.search,
        study.shortlist,
        study.confirm,
        study.decide,
    ):
        phase(s)
    meta = json.loads(
        (tmp_path / "tuned" / method / "sequential.meta.json").read_text()
    )
    assert meta["status"] in {"tuned", "lr_only", "defaults_kept"}
    assert meta["ranks"] == [4, 8, 16] and meta["epochs"] == 10
    cfg = yaml.safe_load((tmp_path / "tuned" / method / "sequential.yaml").read_text())
    assert "training" in cfg
    # the fake task loss is best near lr 4e-4, so tuning must move away from 1e-3
    assert meta["params"]["lr"] < 1e-3
    pareto = json.loads((s.dir / "pareto.json").read_text())
    assert pareto["front"]
    if method == "a3":
        assert meta["benchmark_hint"] == {"k": meta["params"]["infer_steps"]}
    if method == "a2":
        assert "reference_arm" in meta["decision"]


def test_trial_zero_is_the_default_and_ranks_are_all_three(tmp_path):
    s = settings(tmp_path, "a1", n_trials=3)
    data = study.search(s)
    first = min(data["trials"], key=lambda t: t["number"])
    assert first["number"] == 0
    assert first["params"]["lr"] == 1e-3 and first["params"]["lambda_kl"] == 0.0
    assert set(first["per_rank"]) == {"4", "8", "16"}


def test_runs_are_cached_and_phases_are_resumable(tmp_path):
    s = settings(tmp_path, "a1", n_trials=6)
    study.calibrate(s)
    n = len(list((s.dir / "runs").glob("*/targets.json")))
    study.calibrate(s)
    assert len(list((s.dir / "runs").glob("*/targets.json"))) == n
    study.search(s)
    study.search(s)  # second call finds the budget already met
    assert len(json.loads((s.dir / "trials.json").read_text())["trials"]) == 6


def test_failed_runs_fail_the_trial_not_the_study(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNING_EXECUTOR", "tests.tuning.fake_executor:failing")
    s = settings(tmp_path, "a1", n_trials=14)
    data = study.search(s)
    assert 0 < len(data["trials"]) <= 14
    assert all(t["params"]["lr"] <= 2.5e-3 for t in data["trials"])


def test_confirmation_uses_fresh_seeds_and_full_epochs(tmp_path):
    s = settings(tmp_path, "a1", n_trials=6)
    for phase in (
        study.calibrate,
        study.lr_sweep,
        study.search,
        study.shortlist,
        study.confirm,
    ):
        phase(s)
    jobs = [json.loads(p.read_text()) for p in (s.dir / "runs").glob("*/job.json")]
    confirm_jobs = [j for j in jobs if j["epochs"] == 10]
    assert confirm_jobs and {j["seed"] for j in confirm_jobs} == {10, 11}
    assert all(j["epochs"] == 1 for j in jobs if j["seed"] not in (10, 11))


def test_a2_jobs_use_arm_full_and_reference_uses_a1_mode(tmp_path):
    s = settings(tmp_path, "a2", n_trials=3)
    for phase in (
        study.calibrate,
        study.lr_sweep,
        study.search,
        study.shortlist,
        study.confirm,
    ):
        phase(s)
    arms = {
        json.loads(p.read_text())["arm"] for p in (s.dir / "runs").glob("*/job.json")
    }
    assert arms == {"full", "a1_mode"}


def test_search_space_dimensions_match_the_plan():
    assert [len(SPACES[m]) for m in ("a1", "a2", "a3")] == [3, 9, 7]
    assert os.environ.get("TUNING_EXECUTOR")
