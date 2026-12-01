import unittest

from areal.trainer.drain_cohorts import DrainCohorts


def route(batch, cap=1024):
    return dict(
        capacity=2,
        ready=[False, True],
        reserved=0,
        active=[
            dict(
                rank=1,
                request_id=str(i),
                lease_id=2 * batch + i,
                metrics=dict(max_new_tokens=cap),
            )
            for i in range(2)
        ],
    )


def completions(batch):
    return [
        dict(
            request_id=str(i),
            lease_id=2 * batch + i,
            released_monotonic=batch * 30.0 + i + 10.0,
            done=True,
        )
        for i in range(2)
    ]


class TestDrainCohorts(unittest.TestCase):
    def setUp(self):
        self.history = DrainCohorts()
        for b in range(1, 9):
            self.history.capture(route(b), b, b * 30.0)
            if b < 8:
                self.history.observe(completions(b), b + 1, (b + 1) * 30.0)

    def test_last_release_observed(self):
        self.assertIsNone(self.history.forecast(route(9), 9))
        self.history.observe(completions(8)[:1], 9, 270.0)
        self.assertIsNone(self.history.forecast(route(9), 9))
        self.history.observe(completions(8)[1:], 9, 270.0)
        self.assertEqual(self.history.forecast(route(9), 9), 11.0)

    def test_interrupted_or_different_lease(self):
        for row in completions(8):
            row["lease_id"] += 100
            self.history.observe([row], 9, 270.0)
        self.assertIsNone(self.history.forecast(route(9), 9))
        rows = completions(8)
        rows[0]["done"] = False
        self.history.observe(rows, 9, 270.0)
        self.assertIsNone(self.history.forecast(route(9), 9))

    def test_no_future_clock(self):
        self.history.observe(completions(8), 9, 230.0)
        self.assertIsNone(self.history.forecast(route(9), 9))

    def test_eligibility_changes(self):
        self.history.observe(completions(8), 9, 270.0)
        self.assertIsNone(self.history.forecast(route(9, 2048), 9))
        self.assertIsNone(self.history.forecast(route(32), 32))
        for key, value in (("reserved", 1), ("capacity", 1), ("ready", [True, True])):
            edited = route(9)
            edited[key] = value
            self.assertIsNone(self.history.forecast(edited, 9))
        multi = route(9)
        multi["active"][0]["rank"] = 0
        self.assertIsNone(self.history.forecast(multi, 9))

    def test_cohort_spans_boundaries_and_idempotence(self):
        h = DrainCohorts()
        h.capture(route(1), 1, 30.0)
        h.capture(route(1), 1, 31.0)
        h.capture(route(1), 2, 35.0)
        h.observe(completions(1) * 2, 3, 90.0)
        self.assertEqual(len(h.records), 2)
        self.assertTrue(all(not r.pending for r in h.records))
        self.assertEqual([r.last_release - r.start for r in h.records], [11.0, 6.0])
