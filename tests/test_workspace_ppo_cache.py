"""CPU checks for the private-workspace PPO cache handoff."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


class TestWorkspacePPOCache(unittest.TestCase):
    def test_gating_order_and_failure(self):
        path = Path(__file__).parents[1] / "areal/engine/fsdp_engine.py"
        tree = ast.parse(path.read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "FSDPPPOActor"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "ppo_update"
        )
        namespace = {}
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
            namespace,
        )
        update = namespace["ppo_update"]
        for enabled in (None, False, True):
            events = []
            actor = SimpleNamespace(
                ppo_update=lambda *a, **k: events.append(("update", a, k))
            )
            obj = SimpleNamespace(actor=actor)
            if enabled is not None:
                obj._adaptive_backend = SimpleNamespace(
                    training_forward_in_workspace=enabled,
                    clear_cache=lambda: events.append("clear"),
                )
            update(obj, 7, sample=9)
            self.assertEqual(
                events,
                (["clear"] if enabled else []) + [("update", (7,), {"sample": 9})],
            )
        events = []

        def fail():
            raise RuntimeError("unsafe workspace")

        obj = SimpleNamespace(
            actor=SimpleNamespace(ppo_update=lambda: events.append("update")),
            _adaptive_backend=SimpleNamespace(
                training_forward_in_workspace=True, clear_cache=fail
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "unsafe workspace"):
            update(obj)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
