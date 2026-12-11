# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from areal.engine import fsdp_engine as fs


@pytest.mark.parametrize("shared,layer", [(True, False), (False, False), (True, True)])
def test_step_cleanup(monkeypatch, shared, layer):
    monkeypatch.setattr(fs, "compute_total_loss_weight", lambda *args: 1)
    monkeypatch.delenv("AREAL_IDLE_FULL_VERIFY", raising=False)
    engine = Mock()
    engine.device = "cpu"
    engine._adaptive_memory = object() if shared else None
    engine.config.fsdp.per_layer_optim_step = layer
    engine._normalize_batch_input.return_value = ({}, None)
    engine._prepare_mb_list.return_value.to.return_value.mbs = [1]
    param = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([param], lr=0.1)
    engine.optimizer_zero_grad.side_effect = optimizer.zero_grad

    def backward(*args, **kwargs):
        (param * 2).backward()

    def step():
        optimizer.step()
        return {"update_successful": 1.0}

    engine.forward_backward_batch.side_effect = backward
    engine.optimizer_step.side_effect = step
    for _ in range(3):
        fs.FSDPEngine.train_batch(engine, {}, None, None)
        assert (param.grad is None) == (shared and not layer)
    assert param.item() == pytest.approx(0.4)
    if shared and not layer:
        for last in (False, True):
            fs.FSDPEngine.train_batch(
                engine, {}, None, None, dict(first=not last, last=last, denominator=1)
            )
            assert (param.grad is None) == last
        assert param.item() == pytest.approx(0, abs=1e-6)
