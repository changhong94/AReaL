# SPDX-License-Identifier: Apache-2.0

"""Causal plug-in estimate for the already admitted generation cohort."""

import math
from bisect import bisect_right
from collections import Counter, defaultdict


def conditional_tail(done, censored, generated, cap):
    """KM restricted to (generated, cap]; unsupported tail mass remains at cap."""
    deaths = Counter(min(cap, n) for n in done if n > generated)
    open_ = Counter(min(cap, n) for n in censored if n >= generated)
    risk = sum(deaths.values()) + sum(open_.values())
    if not risk:
        return [(cap - generated, 1.0)]
    surv = 1.0
    out = []
    for n in sorted(deaths.keys() | open_.keys()):
        if deaths[n]:
            surv *= 1.0 - deaths[n] / risk
            out.append((n - generated, 1.0 - surv))
        risk -= deaths[n] + open_[n]
    if not out or out[-1][1] < 1.0:
        out.append((cap - generated, 1.0))
    return out


def estimate_progress(route, engines, needed, group_size):
    if group_size <= 0 or needed < 0:
        raise ValueError("Invalid question horizon")
    credit = sum(
        sorted(
            (min(group_size, len(set(v))) for v in route["completed"].values()),
            reverse=True,
        )[:needed]
    )
    total = needed * group_size
    result = dict(
        unfinished_fraction=(total - credit) / total if total else 0.0,
        completed_answer_credit=credit,
        score_tail=route.get("score_tail", 0.0),
        drain_seconds=None,
        drain_method="unknown",
        drain_reason="unknown",
    )
    if not route["active"]:
        result.update(
            drain_seconds=0.0, drain_method="empty", drain_reason="no_active_leases"
        )
        return result
    if not engines:
        return dict(result, drain_reason="engine_snapshot_unavailable")
    by_q = defaultdict(list)
    lengths = []
    for x in route["window_observations"]:
        if x.get("done") and x["length"] > 0:
            by_q[x["question_id"]].append(x["length"])
            lengths.append(x["length"])
    if not lengths:
        return dict(result, drain_reason="no_completed_lengths")
    # Simultaneously active requests drain together. Integrate the CDF of
    # their maximum residual, not the maximum of their individual means.
    supports = []
    upper = 0.0
    live = [{x["request_id"]: x for x in e["active"]} for e in engines]
    open_q = defaultdict(list)
    open_all = []
    for lease in route["active"]:
        q = lease["metrics"].get("question_id")
        x = live[lease["rank"]].get(lease["request_id"])
        if x is not None:
            n = x["tokens"] + lease["metrics"]["generated_tokens"]
            open_q[q].append(n)
            open_all.append(n)
    for lease in route["active"]:
        rank = lease["rank"]
        m = lease["metrics"]
        x = live[rank].get(lease["request_id"])
        reason = None
        if x is None:
            reason = "active_request_missing"
        elif x["tokens"] <= 0:
            reason = "no_generated_tokens"
        elif not engines[rank].get("window", {}).get("decode"):
            reason = "decode_window_unavailable"
        if reason is not None:
            return dict(
                result,
                drain_reason=reason,
                diagnostic_request_id=lease["request_id"],
                diagnostic_rank=rank,
            )
        gen = x["tokens"] + m["generated_tokens"]
        cap = m["max_new_tokens"]
        if gen > cap:
            return dict(
                result, drain_reason="generated_exceeds_cap", diagnostic_rank=rank
            )
        bins = engines[rank]["window"]["decode"]
        width = len(live[rank])
        nearest = min(abs(math.log2(b["concurrency"] / max(1, width))) for b in bins)
        sel = [
            b
            for b in bins
            if abs(math.log2(b["concurrency"] / max(1, width))) == nearest
        ]
        count = sum(b["count"] for b in sel)
        if not count:
            return dict(
                result, drain_reason="decode_sample_count_zero", diagnostic_rank=rank
            )
        tick = sum(b["seconds"] for b in sel) / count
        q = m.get("question_id")
        siblings = by_q.get(q, ())
        # Condition on the query only if a completed sibling reached this length.
        local = any(n > gen for n in siblings)
        dist = conditional_tail(
            siblings if local else lengths, open_q[q] if local else open_all, gen, cap
        )
        points = [v * tick for v, c in dist]
        cdf = [c for v, c in dist]
        upper = max(upper, (cap - gen) * tick)
        supports.append((points, cdf))
    prev = 0.0
    area = 0.0
    cdf = 0.0
    for point in sorted(set(v for ds, _ in supports for v in ds)):
        area += (point - prev) * (1.0 - cdf)
        cdf = math.prod(
            cs[i - 1] if (i := bisect_right(ds, point)) else 0.0 for ds, cs in supports
        )
        prev = point
    return dict(
        result,
        drain_seconds=area,
        cap_at_observed_cadence=upper,
        drain_method="right_censored_cohort",
        drain_reason="estimated",
        active_samples=len(supports),
        completed_samples=len(lengths),
    )


def estimate_entry_progress(route, engines, width, previous):
    """Fill a just-rotated measurement window, never use old active leases.

    This affects estimates only. Drain/pause, layout memory budgets and
    optimizer transfer all still inspect live state at the actual transition.
    """
    live = estimate_progress(route, engines, 0, width)
    if live["drain_seconds"] is not None or not previous or not engines:
        return live
    old_engines, old_route = previous
    if len(old_engines) != len(engines) or old_route["capacity"] != route["capacity"]:
        return live
    if len(old_route["versions"]) != len(route["versions"]) or any(
        not isinstance(v, int) or not isinstance(w, int) or not 0 <= v - w <= 1
        for v, w in zip(route["versions"], old_route["versions"], strict=True)
    ):
        return live
    if live["drain_reason"] not in (
        "no_completed_lengths",
        "decode_window_unavailable",
    ):
        return live
    seen = {x["request_id"]: x for x in old_route["window_observations"]}
    seen.update({x["request_id"]: x for x in route["window_observations"]})
    if len(seen) < len(route["active"]):
        return live
    views = []
    for engine, old in zip(engines, old_engines, strict=True):
        window = engine.get("window", {})
        if window.get("decode"):
            views.append(engine)
        else:
            views.append(
                dict(
                    engine,
                    window=dict(window, decode=old.get("window", {}).get("decode", [])),
                )
            )
    obs = estimate_progress(
        dict(route, window_observations=list(seen.values())), views, 0, width
    )
    if obs["drain_seconds"] is None:
        return live
    # When borrowing historical rates, charge the entire configured token cap
    # at the observed cadence, not the much smaller expected residual.
    return dict(
        obs,
        drain_seconds=max(obs["drain_seconds"], obs["cap_at_observed_cadence"]),
        drain_method="prior_window_cap_at_observed_cadence",
    )
