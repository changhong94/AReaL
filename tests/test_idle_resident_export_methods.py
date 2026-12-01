import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

root = Path(os.environ.get("RESIDENT_SOURCE", Path(__file__).resolve().parents[1]))
tree = ast.parse((root / "areal/trainer/idle_training.py").read_text())
methods = {
    "_can_retain_update",
    "_check_retained",
    "materialize_resident",
    "_restore_single_from_dram",
    "finish",
}
body = [
    node
    for cls in tree.body
    if isinstance(cls, ast.ClassDef)
    for node in cls.body
    if getattr(node, "name", None) in methods
]
assert len(body) == len(methods)
tracer = Mock()
scope = {"request_trace": tracer, "os": os}
exec(compile(ast.Module(body=body, type_ignores=[]), str(root), "exec"), scope)
Controller = type("Controller", (), {n: scope[n] for n in methods})


class ResidentTest(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            os.environ,
            AREAL_RESIDENT_EXPORT="1",
            AREAL_IDLE_FULL_VERIFY="0",
            AREAL_IDLE_MID_BATCH="0",
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.ctrl = c = Controller()
        self.state = dict(
            version=6, scheduler_epoch=7, snapshot_generation=4, eviction_epoch=2
        )
        self.exports = []

        def rpc(action):
            if action == "resident_progress":
                return dict(self.state)
            self.assertEqual(action, "dram_start")
            self.exports.append(self.state["version"])
            self.state["snapshot_generation"] += 1
            return dict(
                version=self.state["version"],
                generation=self.state["snapshot_generation"],
            )

        c.active = False
        c.helper = None
        c.primary = NS(idle_training_state=rpc)
        c._join_standby = Mock()
        c._resident_update = None
        c.trainer = NS(
            _fixed_weight_update_meta=object(),
            _return_shared_inference=False,
            rollout=NS(_shared_held_for_training=True),
            _memory_policy=Mock(),
        )
        c.finish(7)
        self.assertEqual(self.exports, [])
        self.assertIsNone(c.snapshot_generation)

    def test_retained_reuse_keeps_budget_check(self):
        self.state["version"] = 7
        self.ctrl._restore_single_from_dram()
        self.assertIsNone(self.ctrl._resident_update)
        self.ctrl.trainer._memory_policy.train.assert_called_once_with(resident=True)
        self.assertEqual(self.exports, [])

    def test_publication_takes_new_snapshot_before_return(self):
        self.ctrl.materialize_resident(published=False)
        self.assertEqual(self.exports, [6])
        self.assertEqual(self.ctrl.snapshot_generation, 5)
        self.ctrl.materialize_resident(published=False)
        self.assertEqual(self.exports, [6])

    def test_handoff_uses_published_version(self):
        self.state["version"] = 7
        self.ctrl.materialize_resident(published=True)
        self.assertEqual(self.exports, [7])

    def test_detects_eviction_and_stale_scheduler_or_version(self):
        self.state["version"] = 7
        for field in self.state:
            with self.subTest(field=field):
                self.state[field] += 1
                with self.assertRaises(RuntimeError):
                    self.ctrl.materialize_resident(published=True)
                self.state[field] -= 1
        self.assertEqual(self.exports, [])

    def test_guard_after_memory_budget_check(self):
        self.state["version"] = 7
        self.ctrl.trainer._memory_policy.train.side_effect = (
            lambda **kw: self.state.update(eviction_epoch=3)
        )
        with self.assertRaises(RuntimeError):
            self.ctrl._restore_single_from_dram()
        self.assertIsNotNone(self.ctrl._resident_update)

    def test_no_reuse_on_open_admission(self):
        self.ctrl.trainer.rollout._shared_held_for_training = False
        with self.assertRaises(RuntimeError):
            self.ctrl._restore_single_from_dram()

    def test_double_update_refused(self):
        with self.assertRaises(RuntimeError):
            self.ctrl.finish(8)

    def test_full_verification_and_midbatch_keep_original_path(self):
        for env in ["AREAL_IDLE_FULL_VERIFY", "AREAL_IDLE_MID_BATCH"]:
            with patch.dict(os.environ, {env: "1"}):
                self.assertFalse(self.ctrl._can_retain_update())
        self.ctrl.active = True
        self.assertFalse(self.ctrl._can_retain_update())


if __name__ == "__main__":
    unittest.main()
