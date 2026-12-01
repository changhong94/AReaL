from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from areal.infra.staleness_manager import StalenessManager
from areal.trainer.megatron_idle_training import MegatronIdleTrainingPool


def fill(manager, n):
    for q in range(n):
        manager.on_rollout_enqueued()
        manager.on_rollout_submitted(q)
        manager.on_rollout_accepted(q)


def test_gate_only_changes_admission_of_new_version(monkeypatch):
    monkeypatch.setenv("AREAL_FULL_BUFFER_ENTRY", "1")
    provider = Mock()
    provider.get_version.return_value = 4
    m = StalenessManager(provider, 16, 32, 2)
    m.on_version_recovered(4)
    fill(m, 96)
    assert m.get_capacity() == 0
    assert m.hold_full_buffer_for_layout(6, 0) is None
    assert m.hold_full_buffer_for_layout(5, 1000) is None
    h = m.hold_full_buffer_for_layout(5, 0)
    assert h["accepted"] == 224 and m.get_capacity() == 0
    provider.get_version.return_value = 5
    assert m.get_capacity() == 0
    assert not m.release_layout_hold(4)
    assert m.release_layout_hold(5)
    assert m.get_capacity() == 16 and m.get_stats().accepted == 224


def test_inflight_scoring_cannot_arm(monkeypatch):
    monkeypatch.setenv("AREAL_FULL_BUFFER_ENTRY", "1")
    provider = Mock()
    provider.get_version.return_value = 4
    m = StalenessManager(provider, 16, 32, 2)
    m.on_version_recovered(4)
    fill(m, 95)
    m.on_rollout_enqueued()
    m.on_rollout_submitted(95)
    m.on_generation_complete(95)
    assert m.hold_full_buffer_for_layout(5, 0) is None
    m.on_rollout_accepted(95)
    assert m.hold_full_buffer_for_layout(5, 0) is not None


@pytest.mark.parametrize(
    "total, compute, transfer, enabled, expected",
    [
        (60.0, 30.0, 10.0, True, True),
        (48.0, 30.0, 10.0, True, False),
        (60.0, None, 10.0, True, False),
        (60.0, 30.0, 10.0, False, False),
    ],
)
def test_costs_include_switch_back(
    monkeypatch, total, compute, transfer, enabled, expected
):
    monkeypatch.setenv("AREAL_FULL_BUFFER_ENTRY", "1")
    monkeypatch.setenv("AREAL_IDLE_PREEMPT_ALL", str(int(enabled)))
    primary = object()
    mgr = Mock()
    mgr.hold_full_buffer_for_layout.return_value = None
    pool = SimpleNamespace(
        critical=True,
        current=primary,
        primary=primary,
        _base=1,
        _expanded=2,
        _transfer_costs=[transfer],
        deployment_transfer=30.0,
        trainer=SimpleNamespace(rollout=SimpleNamespace(staleness_manager=mgr)),
        _last_entry_economics=(
            11,
            1,
            {
                1: {"total": total},
                2: {"entry": 8.0, "compute": compute, "publication": 3.0},
            },
        ),
    )
    MegatronIdleTrainingPool.hold_for_next_layout(pool, 11)
    assert mgr.hold_full_buffer_for_layout.called == expected
