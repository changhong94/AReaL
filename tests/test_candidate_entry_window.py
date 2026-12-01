import pytest

from areal.trainer.layout_progress import estimate_entry_progress


def example():
    lease = dict(
        request_id="r",
        rank=0,
        metrics=dict(max_new_tokens=12, generated_tokens=0, question_id=2),
    )
    route = dict(
        completed={},
        active=[lease],
        window_observations=[],
        capacity=16,
        versions=[4, 4],
    )
    eng = dict(active=[dict(request_id="r", tokens=2)], window=dict(decode=[]))
    old = dict(
        route,
        versions=[3, 3],
        window_observations=[
            dict(request_id="prev", length=4, question_id=1, done=True)
        ],
    )
    prior = dict(
        active=[dict(request_id="stale", tokens=2)],
        window=dict(decode=[dict(concurrency=1, context=1, count=20, seconds=1.0)]),
    )
    return route, [eng], ([prior], old)


def test_drains_at_cap_not_expectation():
    r, e, p = example()
    o = estimate_entry_progress(r, e, 8, p)
    assert o["drain_method"] == "prior_window_cap_at_observed_cadence"
    assert o["drain_seconds"] == pytest.approx(0.5)
    assert r["window_observations"] == [] and e[0]["window"]["decode"] == []


@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "capacity",
        "no_old",
        "no_live",
        "no_matching_id",
        "no_decode",
        "newer_old",
        "zero_progress",
        "no_samples",
    ],
)
def test_fail_closed(change):
    r, e, p = example()
    if change == "stale":
        p[1]["versions"] = [2, 2]
    if change == "capacity":
        p[1]["capacity"] = 32
    if change == "no_old":
        p = None
    if change == "no_live":
        e = None
    if change == "no_matching_id":
        e[0]["active"][0]["request_id"] = "not-the-lease"
    if change == "no_decode":
        p[0][0]["window"]["decode"] = []
    if change == "newer_old":
        p[1]["versions"] = [5, 5]
    if change == "zero_progress":
        e[0]["active"][0]["tokens"] = 0
    if change == "no_samples":
        p[1]["window_observations"] = []
    assert estimate_entry_progress(r, e, 8, p)["drain_seconds"] is None
