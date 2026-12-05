"""Held-out target hooks added to the A2 and A3 stages (need the model stack)."""

import jax
import pytest

pytest.importorskip("torch")
jnp = pytest.importorskip("jax.numpy")

from stages.stage_A.a2 import a2 as a2_module  # noqa: E402
from stages.stage_A.a3.a3_model import A3Model  # noqa: E402


class _Cfg:
    def __init__(self, enabled):
        self.cpc = type("C", (), {"enabled": enabled})()


def test_a2_heldout_cpc_averages_the_unweighted_term(monkeypatch):
    calls = []

    def fake_objective(params, **kw):
        calls.append(kw["input_ids"].shape)
        return 0.0, {"cpc": jnp.asarray(float(kw["input_ids"][0, 0]))}

    monkeypatch.setattr(a2_module, "_a2_objective", fake_objective)
    batches = [jnp.full((2, 4), 1), jnp.full((2, 4), 3), jnp.full((1, 4), 9)]
    out = a2_module.a2_heldout_cpc(None, None, _Cfg(True), {}, batches, jit=False)
    assert out == pytest.approx(2.0)  # the single-sequence batch is skipped
    assert len(calls) == 2


def test_a2_heldout_cpc_is_none_when_off_or_empty():
    assert (
        a2_module.a2_heldout_cpc(None, None, _Cfg(False), {}, [jnp.ones((2, 4))])
        is None
    )
    assert a2_module.a2_heldout_cpc(None, None, _Cfg(True), {}, []) is None


def test_a3_heldout_pc_term_removes_precision_and_the_half():
    model = object.__new__(A3Model)
    model.cfg = type("C", (), {"sigma2": 4.0})()
    model.train_grads = lambda params, ids, key: (None, {"spring": jnp.asarray(0.5)})
    out = model.heldout_pc_term({}, [jnp.ones((2, 4))] * 3, key=jax.random.PRNGKey(0))
    # spring = 0.5 * (1/sigma2) * sum||dz||^2  ->  sum||dz||^2 = 2 * sigma2 * spring
    assert out["pc_spring"] == pytest.approx(0.5)
    assert out["pc_unscaled"] == pytest.approx(2 * 4.0 * 0.5)
    assert model.heldout_pc_term({}, [], key=jax.random.PRNGKey(0)) == {
        "pc_spring": 0.0,
        "pc_unscaled": 0.0,
    }
