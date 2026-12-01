# SPDX-License-Identifier: Apache-2.0

"""Estimate time until the current leases finish from like-for-like cohorts."""

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass


@dataclass
class Observation:
    batch: int
    layout: tuple
    start: float
    pending: set
    last_release: float
    censored: bool = False


class DrainCohorts:
    def __init__(self):
        self.records = deque(maxlen=16)

    @staticmethod
    def layout(route):
        active = route["active"]
        if not active or route["reserved"] or len(active) > route["capacity"]:
            return None
        widths = Counter()
        for lease in active:
            cap = lease["metrics"].get("max_new_tokens")
            if lease.get("running_handoff") or not isinstance(cap, int) or cap <= 0:
                return None
            widths[lease["rank"], cap] += 1
        if len({rank for rank, _ in widths}) != 1:
            return None
        return route["capacity"], tuple(route["ready"]), tuple(sorted(widths.items()))

    def observe(self, rows, batch, now):
        pending = defaultdict(list)
        for record in self.records:
            if not record.censored and batch - record.batch <= 16:
                for key in record.pending:
                    pending[key].append(record)
        if not pending:
            return
        for row in rows:
            key = row.get("request_id"), row.get("lease_id")
            if key not in pending:
                continue
            ended = row.get("released_monotonic")
            for record in pending.pop(key):
                if (
                    not row.get("done")
                    or ended is None
                    or not record.start <= ended <= now
                ):
                    record.censored = True
                    continue
                record.pending.discard(key)
                record.last_release = max(record.last_release, ended)

    def capture(self, route, batch, now):
        layout = self.layout(route)
        if layout is None or any(r.batch == batch for r in self.records):
            return
        keys = {(a["request_id"], a["lease_id"]) for a in route["active"]}
        if len(keys) != len(route["active"]):
            return
        self.records.append(Observation(batch, layout, now, keys, now))

    def forecast(self, route, batch):
        layout = self.layout(route)
        if layout is None:
            return None
        recent = [
            r for r in self.records if r.layout == layout and 0 < batch - r.batch <= 16
        ][-8:]
        if len(recent) != 8 or any(r.pending or r.censored for r in recent):
            return None
        longest = max(r.last_release - r.start for r in recent)
        return longest if math.isfinite(longest) and longest > 0 else None
