import pytest

from tuning import stats
from tuning.spaces import default_params

RANKS = (4, 8, 16)


def per_rank(task, base=3.5, **targets):
    return {r: {"task": task, "base_task": base, **targets} for r in RANKS}


def sigma(**kw):
    kw.setdefault("task", 0.01)
    return {t: dict.fromkeys(RANKS, v) for t, v in kw.items()}


def test_pareto_front_minimises_all():
    pts = [[1, 3], [2, 2], [3, 1], [2, 3], [3, 3]]
    assert stats.pareto_front(pts) == [0, 1, 2]


def test_sigma_from_runs_uses_ddof_1():
    runs = {4: {0: {"task": 1.0}, 1: {"task": 3.0}}}
    assert stats.sigma_from_runs(runs, ["task"])["task"][4] == pytest.approx(2**0.5)


def test_select_spread_keeps_both_ends():
    assert stats.select_spread(list(range(10)), 4) == [0, 3, 6, 9]
    assert stats.select_spread([5, 6], 4) == [5, 6]


def a1_cands(**over):
    d = default_params("a1")
    c = {
        "default": {"params": d, "per_rank": per_rank(3.30, kl=0.30)},
        "lr_only": {"params": {**d, "lr": 4e-4}, "per_rank": per_rank(3.10, kl=0.30)},
        "t1": {
            "params": {**d, "lr": 4e-4, "lambda_kl": 0.1},
            "per_rank": per_rank(3.105, kl=0.10),
        },
    }
    c.update(over)
    return c


def test_a1_tuned_when_kl_gain_exceeds_noise_and_task_holds():
    rec = stats.decide("a1", a1_cands(), sigma(kl=0.01))
    assert rec["winner"] == "t1" and rec["status"] == "tuned"
    assert "kl" in rec["gains_over_lr_only"]


def test_a1_gate_rejects_candidate_with_worse_task_loss():
    bad = {"params": default_params("a1"), "per_rank": per_rank(3.20, kl=0.01)}
    rec = stats.decide("a1", a1_cands(t1=bad), sigma(kl=0.01))
    assert rec["gates"]["t1"]["not_worse_than_lr"] is False
    assert rec["winner"] != "t1"


def test_gate_rejects_an_adapter_that_does_not_beat_the_base_model():
    d = default_params("a1")
    c = {
        n: {"params": d, "per_rank": per_rank(3.499, kl=0.1)}
        for n in ("default", "lr_only")
    }
    rec = stats.decide("a1", c, sigma(kl=0.01))
    assert rec["status"] == "defaults_kept" and rec["winner"] == "default"


def test_gate_is_checked_at_every_rank_not_on_average():
    d = default_params("a1")
    t1 = per_rank(3.10, kl=0.05)
    t1[4] = {**t1[4], "task": 3.30}  # fine on average, bad at rank 4
    rec = stats.decide(
        "a1",
        a1_cands(t1={"params": {**d, "lambda_kl": 0.1}, "per_rank": t1}),
        sigma(kl=0.01),
    )
    assert rec["gates"]["t1"]["feasible"] is False


def test_lr_only_is_kept_when_nothing_beats_it():
    c = a1_cands()
    c["t1"]["per_rank"] = per_rank(3.10, kl=0.299)  # same KL within noise
    rec = stats.decide("a1", c, sigma(kl=0.01))
    assert rec["status"] == "lr_only"


def a3_cands(k_task):
    d = default_params("a3")
    c = {
        "default": {"params": d, "per_rank": per_rank(3.30, pc=0.50)},
        "lr_only": {"params": {**d, "lr": 4e-4}, "per_rank": per_rank(3.10, pc=0.50)},
    }
    for k, task in k_task.items():
        c[f"k{k}"] = {
            "params": {**d, "lr": 4e-4, "infer_steps": k, "eta_z": 0.05},
            "per_rank": per_rank(task, pc=0.20),
        }
    return c


def test_a3_prefers_the_smallest_k_among_ties():
    rec = stats.decide("a3", a3_cands({2: 3.105, 4: 3.100, 8: 3.100}), sigma(pc=0.01))
    assert rec["winner"] == "k2" and rec["status"] == "tuned"


def test_a3_a_clearly_better_task_loss_beats_a_smaller_k():
    rec = stats.decide("a3", a3_cands({2: 3.20, 4: 3.15, 8: 3.05}), sigma(pc=0.01))
    # k2 and k4 are within the gate of lr_only (3.10 + 0.02)? no: 3.15, 3.20 fail it
    assert rec["winner"] == "k8"


def a2_cands():
    d = default_params("a2")
    mk = lambda task, hid, cpc: per_rank(task, hid=hid, cpc=cpc)  # noqa: E731
    return {
        "default": {"params": d, "per_rank": mk(3.30, 0.40, 2.0)},
        "lr_only": {"params": {**d, "lr": 4e-4}, "per_rank": mk(3.10, 0.40, 2.0)},
        "good": {
            "params": {**d, "lr": 4e-4, "lambda_hid": 0.5},
            "per_rank": mk(3.11, 0.20, 1.5),
        },
        "half": {
            "params": {**d, "lr": 4e-4, "lambda_cp": 0.3},
            "per_rank": mk(3.10, 0.40, 1.4),
        },
    }


def test_a2_uses_rank_sum_over_both_secondary_targets():
    rec = stats.decide("a2", a2_cands(), sigma(hid=0.01, cpc=0.02))
    assert rec["winner"] == "good" and rec["status"] == "tuned"


def test_decide_needs_default_and_lr_only():
    with pytest.raises(ValueError):
        stats.decide("a1", {"default": a1_cands()["default"]}, sigma())
