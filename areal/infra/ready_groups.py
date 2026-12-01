# SPDX-License-Identifier: Apache-2.0

"""Price completing the pending learner batch before interrupting dedicated inference."""

import math
import statistics
from collections import defaultdict


def wait_budget(observation, fixed, missing, restart_delays):
    if not observation or missing <= 0 or len(restart_delays) < 8:
        return None
    engines, route = observation
    if len(fixed) != 1 or route["reserved"]:
        return None
    (rank,) = fixed
    engine = engines[rank]
    if not engine.get("generation_running", False):
        return None
    by_id = {r["request_id"]: r for r in engine["active"]}
    lengths = route["lengths"]
    if len(lengths) < 16:
        return None
    pending = defaultdict(list)
    requests = defaultdict(set)
    widths = {}
    for lease in route["active"]:
        if lease["rank"] != rank or lease.get("running_handoff"):
            continue
        m = lease["metrics"]
        question = m.get("question_id")
        row = by_id.get(lease["request_id"])
        if question is None or row is None or row["tokens"] < 2:
            continue
        if row["first"] is None or row["last"] is None:
            continue
        seconds_per_token = (row["last"] - row["first"]) / (row["tokens"] - 1)
        if seconds_per_token <= 0 or not math.isfinite(seconds_per_token):
            continue
        produced = row["tokens"] + m.get("generated_tokens", 0)
        cap = m.get("max_new_tokens")
        if not isinstance(cap, int) or not 0 <= produced <= cap:
            continue
        tail = [x for x in lengths if produced < x <= cap]
        # The configured hard cap is also an upper bound on remaining work.
        final = statistics.median(tail) if len(tail) >= 8 else cap
        pending[question].append((final - produced) * seconds_per_token)
        requests[question].add(lease["request_id"])
        widths[question] = lease["group_size"]
    estimates = []
    for q, times in pending.items():
        if len(route["completed"].get(q, ())) + len(times) == widths[q]:
            estimates.append((max(times), q))
    if len(estimates) < missing:
        return None
    chosen = sorted(estimates, key=lambda item: item[0])[:missing]
    needed = chosen[-1][0]
    # Pay at most the interruption delay already observed on this rank.
    budget = statistics.median(restart_delays)
    if not math.isfinite(budget) or not 0 < needed < budget:
        return None
    return dict(
        budget=budget,
        predicted=needed,
        eligible_groups=len(estimates),
        requests=set().union(*(requests[q] for _, q in chosen)),
    )
