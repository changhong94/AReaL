# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from areal.engine.phase_budget import select_protection, stage_limit
from areal.engine.stage_activations import stage_activations
from areal.trainer.colocation_memory import GIB, GroupColocationMemoryPolicy
from areal.utils.functional.vocab_parallel import (
    _rematerialize,
    gather_logprobs_entropy,
    rematerialize_token_statistics,
)

LIMITS = dict(workspace=16, margin=2, cap=None)


def snapshot(**changes):
    return dict(
        dict(
            total_bytes=60,
            free_bytes=50,
            fsdp_model_bytes=16,
            fsdp_logits_bytes=2,
            bytes=dict(actor_weights=8, actor_optimizer=0),
            gradient_bytes=6,
            future_optimizer_bytes=12,
            restore_bytes=0,
            missing_gradient_bytes=6,
            publication_workspace_bytes=16,
        ),
        **changes,
    )


def test_profiles():
    actor = snapshot()
    assert not select_protection([actor], LIMITS, 1).enabled
    assert select_protection([actor], dict(LIMITS, cap=59), 1).resident
    assert not select_protection([actor], dict(LIMITS, cap=59), 2).enabled
    mature = snapshot(
        bytes=dict(actor_weights=8, actor_optimizer=12), future_optimizer_bytes=0
    )
    assert not select_protection([mature], LIMITS, 1).enabled
    assert select_protection([mature], dict(LIMITS, cap=59), 1).resident
    pressure = select_protection([actor, snapshot(fsdp_logits_bytes=3)], LIMITS, 1)
    assert pressure.projection and not pressure.resident


def test_phase_budget():
    actor = snapshot(restore_bytes=4)
    assert stage_limit("entry", actor, LIMITS) == (28, 50)
    assert stage_limit("forward_backward", actor, LIMITS) == (24, 50)
    assert stage_limit("optimizer", actor, LIMITS) == (14, 50)
    assert stage_limit("publication", actor, LIMITS) == (18, 50)
    actor.update(missing_gradient_bytes=0, future_optimizer_bytes=0)
    assert stage_limit("optimizer", actor, dict(LIMITS, cap=40)) == (2, 30)
    assert stage_limit("forward_backward", actor, LIMITS) == (18, 50)


@pytest.mark.parametrize("pressure", [True, False])
def test_group_install(pressure):
    installed = []

    def actor(action, device_rank, memory_protection=None):
        if memory_protection:
            installed.append((device_rank, memory_protection))
        return snapshot(total_bytes=59 if pressure and device_rank else 60)

    config = SimpleNamespace(
        device_budget_gib=None, train_workspace_gib=16 / GIB, safety_margin_gib=2 / GIB
    )
    group = GroupColocationMemoryPolicy(
        config, actor, lambda *a, **kw: None, lambda msg: None, 2
    )
    group.initial_inference(0.2)
    assert group.protected == pressure
    assert [i for i, _ in installed] == ([0, 1] if pressure else [])
    if pressure:
        assert installed[0][1] == installed[1][1]
        assert not group.concurrent_train()
        group.policies[0].rollout = lambda action: snapshot(
            resident_bytes={"weights": 12}
        )
        with pytest.raises(RuntimeError, match="Incomplete inference"):
            group.train()


def test_rematerialization_scope_and_gradients(monkeypatch):
    from areal.utils.functional import vocab_parallel as vp

    fn = vp._gather_logprobs_entropy
    monkeypatch.setattr(
        vp, "_gather_logprobs_entropy", getattr(fn, "_torchdynamo_orig_callable", fn)
    )
    logits = torch.randn(11, 17, requires_grad=True)
    labels = torch.arange(11)

    def run():
        lp, ent = gather_logprobs_entropy(logits, labels, temperature=0.8, chunk_size=4)
        return lp, ent, torch.autograd.grad((lp + 0.3 * ent).sum(), logits)[0]

    expected = run()
    with rematerialize_token_statistics():
        assert _rematerialize.get()
        actual = run()
    assert not _rematerialize.get()
    torch.testing.assert_close(actual, expected)


def test_staging_on_host():
    x = torch.randn(2, 4, 8, requires_grad=True)
    with stage_activations(8, SimpleNamespace(info=lambda *a: None), device_type="cpu"):
        y = (2 * x).square().sum()
    y.backward()
    torch.testing.assert_close(x.grad, 8 * x)


@pytest.mark.parametrize("paused", [False, True])
def test_projection_only_skips_live_weights(paused):
    calls = []

    def rollout(action, **kwargs):
        calls.append(action)
        return snapshot(
            resident_bytes={"weights": 12 if action == "status" else 0},
            restore_bytes=0 if action == "status" else 12,
            dynamic_kv={"paused": paused},
        )

    group = GroupColocationMemoryPolicy(
        SimpleNamespace(), lambda *a, **kw: None, rollout, lambda msg: None, 1
    )
    group.policies[0]._evacuate_inference_weights(required=False)
    assert calls == (["status"] if paused else ["status", "offload"])


def test_non_fsdp_path():
    calls = []

    def actor(action, **kwargs):
        calls.append(action)
        return dict(total_bytes=60, free_bytes=50)

    config = SimpleNamespace(device_budget_gib=None, safety_margin_gib=2 / GIB)
    group = GroupColocationMemoryPolicy(
        config, actor, lambda *a, **kw: None, lambda msg: None, 2
    )
    group.initial_inference(0.2)
    assert not group.protected
    assert calls == ["status", "status"]


def test_do_not_discard_live_kv_without_pause():
    def rollout(action, **kwargs):
        assert action == "status"
        return snapshot(
            resident_bytes={"weights": 12},
            dynamic_kv={"paused": False, "live_blocks": 5},
        )

    group = GroupColocationMemoryPolicy(
        SimpleNamespace(), lambda *a, **kw: None, rollout, lambda msg: None, 1
    )
    with pytest.raises(RuntimeError, match="retained pause"):
        group.policies[0]._evacuate_inference_weights(required=True)
