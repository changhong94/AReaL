import unittest

from areal.infra.ready_groups import wait_budget


def setup():
    rows, active = [], []
    for i in range(3):
        rows.append(dict(request_id=i, tokens=60 + i, first=1.0, last=2.0))
        active.append(
            dict(
                rank=0,
                request_id=i,
                group_size=2,
                metrics=dict(generated_tokens=0, max_new_tokens=100, question_id=i),
            )
        )
    return (
        [dict(generation_running=True, active=rows)],
        dict(
            active=active,
            reserved={},
            lengths=[80] * 32,
            completed={i: [9] for i in range(3)},
        ),
    )


class TestGrace(unittest.TestCase):
    def test_nearest_groups(self):
        result = wait_budget(setup(), [0], 2, [1.0] * 8)
        self.assertEqual(result["requests"], {1, 2})
        self.assertLess(result["predicted"], result["budget"])

    def test_closed_or_no_history(self):
        o = setup()
        self.assertIsNone(wait_budget(o, [0], 0, [1.0] * 8))
        self.assertIsNone(wait_budget(o, [0], 1, [1.0] * 7))
        self.assertIsNone(wait_budget(o, [0], 1, [0.1] * 8))
        self.assertIsNone(wait_budget(o, [0, 1], 1, [1.0] * 8))
        o[0][0]["generation_running"] = False
        self.assertIsNone(wait_budget(o, [0], 1, [1.0] * 8))

    def test_partial_or_migrating(self):
        o = setup()
        o[1]["completed"].pop(0)
        o[1]["active"][1]["running_handoff"] = True
        self.assertIsNone(wait_budget(o, [0], 2, [1.0] * 8))
        self.assertEqual(wait_budget(o, [0], 1, [1.0] * 8)["requests"], {2})
        o[1]["reserved"] = {0: [7]}
        self.assertIsNone(wait_budget(o, [0], 1, [1.0] * 8))

    def test_partial_prefix_and_cap(self):
        o = setup()
        o[1]["active"][0]["metrics"]["generated_tokens"] = 39
        result = wait_budget(o, [0], 1, [1.0] * 8)
        self.assertEqual(result["requests"], {0})
        self.assertAlmostEqual(result["predicted"], 1 / 59)


if __name__ == "__main__":
    unittest.main()
