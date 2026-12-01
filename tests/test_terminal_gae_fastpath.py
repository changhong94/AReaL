# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from areal.trainer.ppo.actor import PPOActor


def fixture_inputs(seq, critic, kl, gamma, lam, mask_no_eos):
    actor = object.__new__(PPOActor)
    actor.config = SimpleNamespace(
        overlong_reward_penalty=False, use_decoupled_loss=False, recompute_logprob=False
    )
    actor.reward_bias, actor.reward_scaling, actor.reward_clip = 0, 1, 20
    actor.kl_ctl, actor.discount, actor.gae_lambda = kl, gamma, lam
    actor.mask_no_eos_with_zero = mask_no_eos
    actor.reward_norm = actor.adv_norm = None
    actor.kl_estimator = lambda a, b: a - b
    g = torch.Generator().manual_seed(19)
    b = 8
    lengths = torch.arange(b).clamp(min=1, max=seq)
    lengths[-1] = seq
    attn = torch.arange(seq)[None, :] < lengths[:, None]
    data = dict(
        input_ids=torch.zeros(b, seq, dtype=torch.long),
        attention_mask=attn,
        loss_mask=(torch.rand(b, seq, generator=g) > 0.3) & attn,
        logprobs=torch.randn(b, seq, generator=g),
        rewards=torch.randn(b, generator=g),
    )
    if critic:
        data["values"] = torch.randn(b, seq, generator=g)
    return actor, data


@pytest.mark.parametrize(
    "seq,critic,kl,gamma,lam",
    [
        (1, False, 0, 1, 1),
        (2, False, 0, 1, 1),
        (41, False, 0, 1, 1),
        (1024, False, 0, 1, 1),
        (18, True, 0, 1, 1),
        (18, False, 0.2, 1, 1),
        (18, False, 0, 0.9, 1),
        (18, False, 0, 1, 0.85),
    ],
)
@pytest.mark.parametrize("mask_no_eos", [False, True])
def test_actual_advantage_and_returns(
    monkeypatch, seq, critic, kl, gamma, lam, mask_no_eos
):
    actor, data = fixture_inputs(seq, critic, kl, gamma, lam, mask_no_eos)
    outputs = []
    for flag in ("0", "1"):
        monkeypatch.setenv("AREAL_FAST_TERMINAL_GAE", flag)
        outputs.append(
            actor._compute_advantages({k: v.clone() for k, v in data.items()})
        )
        expect_fast = (
            flag == "1" and seq > 1 and not critic and kl == 0 and gamma == lam == 1
        )
        assert getattr(actor, "_reported_fast_terminal_gae", False) == expect_fast
    for key in outputs[0]:
        torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=0, atol=0)
