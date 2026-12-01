"""Exercise the production GRPO loss and its gradient for eligible trajectories."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from areal.engine.fsdp_engine import FSDPPPOActor
from areal.trainer.ppo import actor


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("m2", [None, 1.5])
def test_matches_two_forward_loss_and_gradient(monkeypatch, level, m2):
    monkeypatch.setattr(actor, "stats_tracker", MagicMock())
    base = torch.tensor([0.5, -1.1, 0.3, 0.4, -0.6])
    features = torch.tensor([0.2, 0.4, 0.9, 0.5, 0.3])

    def run(shared):
        p = torch.nn.Parameter(base.clone())
        current = torch.nn.functional.logsigmoid(p * features)
        data = dict(
            advantages=torch.tensor([-1.0, 0.5, 0.0, 2.0, -1.0]),
            logprobs=torch.tensor([-0.3, -0.9, -0.1, -1.6, -0.4]),
            loss_mask=torch.tensor([1, 1, 0, 1, 1]).bool(),
            versions=torch.tensor([0, 1, 1, 2, 2]),
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
        )
        if not shared:
            with torch.no_grad():
                data["prox_logp"] = torch.nn.functional.logsigmoid(p * features)
        loss = actor.grpo_loss_fn(
            current,
            torch.ones_like(current),
            data,
            eps_clip=0.2,
            eps_clip_higher=None,
            c_clip=None,
            shared_forward=shared,
            use_decoupled_loss=True,
            importance_sampling_level=level,
            m2_threshold=m2,
            current_version=2,
        )
        loss.backward()
        return loss.detach(), p.grad

    reference, fused = run(False), run(True)
    assert torch.count_nonzero(reference[1]) and reference[1][2] == 0
    for a, b in zip(reference, fused, strict=True):
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)


def test_rejects_non_equivalent_settings(monkeypatch):
    monkeypatch.setenv("AREAL_SHARE_PROXIMAL_FORWARD", "1")
    cfg = SimpleNamespace(
        recompute_logprob=True,
        use_decoupled_loss=True,
        prox_logp_method="recompute",
        ppo_n_minibatches=1,
        disable_dropout=True,
        use_lora=False,
        use_sapo_loss=False,
    )
    model = SimpleNamespace(model_type="qwen2", attention_dropout=0.0)
    engine = SimpleNamespace(config=cfg, model_config=model, is_vision_model=False)
    ok = FSDPPPOActor._can_share_proximal_forward
    assert ok(engine)
    for key, value in dict(
        recompute_logprob=False,
        use_decoupled_loss=False,
        prox_logp_method="approx",
        ppo_n_minibatches=2,
        disable_dropout=False,
        use_lora=True,
        use_sapo_loss=True,
    ).items():
        with monkeypatch.context() as mp:
            mp.setattr(cfg, key, value)
            assert not ok(engine)
    with monkeypatch.context() as mp:
        mp.setattr(model, "attention_dropout", 0.1)
        assert not ok(engine)
    monkeypatch.delenv("AREAL_SHARE_PROXIMAL_FORWARD")
    assert not ok(engine)
