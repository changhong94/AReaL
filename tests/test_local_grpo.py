# Offline numerical check of single-worker RPC against three independent RPCs.
# CPU surrogate optimizer; actual agent advantage calculation for ragged data.
import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from areal.infra.controller.train_controller import _merge_tensors
from areal.trainer.ppo.actor import PPOActor
from areal.utils.data import batched_call


def method(backend):
    tree = ast.parse(
        (Path("/repo/areal/engine") / (backend + "_engine.py")).read_text()
    )
    fn = next(
        m
        for m in ast.walk(tree)
        if isinstance(m, ast.FunctionDef) and m.name == "local_grpo_update"
    )
    env = {}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
            "<worker method>",
            "exec",
        ),
        env,
    )
    return env["local_grpo_update"]


class Actor:
    def __init__(self):
        self.p = torch.nn.Parameter(torch.tensor(0.227))
        self.m = torch.tensor(0.0)
        self.a = object.__new__(PPOActor)
        self.a.config = SimpleNamespace(
            overlong_reward_penalty=False,
            use_decoupled_loss=False,
            recompute_logprob=True,
        )
        self.a.reward_bias, self.a.reward_scaling, self.a.reward_clip = 0, 1, 20
        self.a.kl_ctl, self.a.discount, self.a.gae_lambda = 0, 1, 1
        self.a.mask_no_eos_with_zero = False
        self.a.reward_norm = self.a.adv_norm = None
        self.a.kl_estimator = lambda a, b: a - b

    def _can_share_proximal_forward(self):
        return False

    def get_device_stats(self):
        return SimpleNamespace(log=lambda *a: None)

    def compute_logp(self, data):
        return [v["input_ids"].float().mul(self.p.detach()).cos() for v in data]

    def compute_advantages(self, data):
        return batched_call(self.a._compute_advantages, data)

    def ppo_update(self, adv, *, shared_forward=False):
        assert not shared_forward
        self.record = [
            (int(x["input_ids"][0, 0]), x["advantages"].clone(), x["prox_logp"].clone())
            for x in adv
        ]
        self.p.grad = None
        loss = sum(
            (
                ((self.p * x["input_ids"]).sin() - x["prox_logp"])
                * x["advantages"]
                * x["loss_mask"]
            ).sum()
            for x in adv
        )
        loss.backward()
        self.m.mul_(0.9).add_(self.p.grad)
        self.p.data.add_(self.m, alpha=-0.001)


@pytest.mark.parametrize("backend", ["fsdp", "megatron"])
def test_update(backend, monkeypatch):
    monkeypatch.setenv("AREAL_FAST_TERMINAL_GAE", "1")
    a, b = Actor(), Actor()

    def dispatch(actor_data):
        # Controller ranks its remote tensors by padded numel (not true length).
        ix = sorted(
            range(len(actor_data)),
            key=lambda i: -actor_data[i]["attention_mask"].numel(),
        )
        return [copy.deepcopy(actor_data[i]) for i in ix], [ix]

    for step in range(3):
        data = []
        for i, n in enumerate([20, 37, 8, 37]):
            ids = (torch.arange(n)[None, :] + i + step).long()
            attn = torch.ones_like(ids)
            attn[:, -i - 1 :] = 0
            mask = attn.clone()
            mask[:, :2] = 0
            data.append(
                dict(
                    input_ids=ids,
                    attention_mask=attn,
                    loss_mask=mask,
                    logprobs=ids.float() / 10,
                    rewards=torch.tensor([float(i - 1)]),
                )
            )
        d, ix = dispatch(data)
        lp = _merge_tensors([a.compute_logp(d)], ix)
        for x, y in zip(data, lp, strict=True):
            x["prox_logp"] = y
        d, ix = dispatch(data)
        adv = _merge_tensors([a.compute_advantages(d)], ix)
        d, ix = dispatch(adv)
        a.ppo_update(d)
        for x in data:
            x.pop("prox_logp")
        d, ix = dispatch(data)
        out = method(backend)(b, d)
        assert out["rows"] == len(data)
        assert len(a.record) == len(b.record)
        for (i, va, lp), (j, vb, lq) in zip(a.record, b.record, strict=True):
            assert i == j
            torch.testing.assert_close(va, vb, rtol=0, atol=0)
            torch.testing.assert_close(lp, lq, rtol=0, atol=0)
        torch.testing.assert_close(a.p, b.p, rtol=0, atol=0)
        torch.testing.assert_close(a.p.grad, b.p.grad, rtol=0, atol=0)
