"""CPU checks for diagnostic-only progress fields."""

import copy
import importlib.util
import unittest
from pathlib import Path


def load(path):
    spec = importlib.util.spec_from_file_location("progress", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.estimate_progress


progress = load(Path(__file__).parents[1] / "areal/trainer/layout_progress.py")


class TestProgressDiagnostics(unittest.TestCase):
    def test_reason_matches_first_unavailable_input(self):
        route = dict(
            completed={},
            active=[
                dict(
                    request_id="x",
                    rank=0,
                    metrics=dict(
                        question_id="q", generated_tokens=0, max_new_tokens=10
                    ),
                )
            ],
            window_observations=[dict(done=True, question_id="q", length=4)],
        )
        engine = [
            dict(
                active=[dict(request_id="x", tokens=1)],
                window=dict(decode=[dict(concurrency=1, seconds=1, count=1)]),
            )
        ]
        cases = []
        cases.append((route, None, "engine_snapshot_unavailable"))
        r = copy.deepcopy(route)
        r["window_observations"] = []
        cases.append((r, engine, "no_completed_lengths"))
        for kind in (
            "active_request_missing",
            "no_generated_tokens",
            "decode_window_unavailable",
            "generated_exceeds_cap",
            "decode_sample_count_zero",
            "estimated",
        ):
            e = copy.deepcopy(engine)
            if kind == "active_request_missing":
                e[0]["active"] = []
            if kind == "no_generated_tokens":
                e[0]["active"][0]["tokens"] = 0
            if kind == "decode_window_unavailable":
                e[0]["window"] = {}
            if kind == "generated_exceeds_cap":
                e[0]["active"][0]["tokens"] = 11
            if kind == "decode_sample_count_zero":
                e[0]["window"]["decode"][0]["count"] = 0
            cases.append((route, e, kind))
        r = copy.deepcopy(route)
        r["active"] = []
        cases.append((r, None, "no_active_leases"))
        for r, e, reason in cases:
            with self.subTest(reason=reason):
                result = progress(r, e, 1, 1)
                self.assertEqual(result["drain_reason"], reason)
                self.assertEqual(
                    result["drain_seconds"] is not None,
                    reason in ("estimated", "no_active_leases"),
                )


if __name__ == "__main__":
    unittest.main()
