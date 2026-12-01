# SPDX-License-Identifier: Apache-2.0

"""Spend only locally observed downstream wait while native admission is still open."""

import math
import statistics
from collections import deque


class PublicationSlack:
    def __init__(self):
        self.samples = deque(maxlen=12)
        self.last = None

    def begin(self, version, missing, now):
        self.last = dict(version=version, missing=missing, start=now, hold=0.0)
        if missing <= 0 or len(self.samples) < 4:
            return 0.0
        # Select by current backlog, not answer length, case name or training step.
        similar = sorted(self.samples, key=lambda s: abs(s[0] - missing))[:8]
        ratios = sorted(exposed / n for n, exposed, publish in similar)
        lower = ratios[(len(ratios) - 1) // 4] * missing
        cost = statistics.median(p for n, e, p in similar)
        return max(0.0, min(cost, lower - cost))

    def published(self, version, when):
        if self.last and self.last["version"] == version:
            self.last["published"] = when

    def ready(self, batch, now):
        last, self.last = self.last, None
        if (
            not last
            or batch != last["version"] + 1
            or last["missing"] <= 0
            or last["hold"]
            or "published" not in last
        ):
            return
        cost = last["published"] - last["start"]
        if math.isfinite(cost) and cost > 0 and now >= last["published"]:
            self.samples.append((last["missing"], now - last["published"], cost))
