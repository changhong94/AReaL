"""Estimate next FIFO batch readiness using whole-group Speedrun leases."""
from math import ceil
from statistics import median

class NativeBridge:
    def __init__(self):
        self.sent = {}
        self.times = {False: [], True: []}
        self.costs = []
        self.seen = self.used = 0

    def finish(self, pid, rank, now):
        self.times[rank >= 4].append(now - self.sent.pop(pid))

    def decide(self, head, batch, ready, tickets, pending, capacity, now):
        required = ceil(batch * self.seen / max(1, self.used))
        horizon = range(head, head + required)
        missing = [pid for pid in horizon if pid not in ready]
        movable = [pid for pid in missing if pid in pending]
        fixed = [pid for pid, (_, _, rank) in tickets.items() if rank < 4]
        publish = median(c[0] for c in self.costs)
        reclaim = median(c[1] for c in self.costs)
        evidence = dict(head=head, required=required, ready=required-len(missing),
                        missing=len(missing), movable=movable, fixed_busy=len(fixed),
                        fixed_capacity=capacity, pressure=len(fixed)/capacity,
                        publish_s=publish, reclaim_s=reclaim, cost_samples=len(self.costs))
        def keep(reason):
            return dict(evidence, action="keep", reason=reason)
        if not missing:
            return keep("fifo_supply_ready")
        if not movable:
            return keep("fifo_gap_already_dispatched")
        if not all(self.times.values()):
            return keep("insufficient_service_samples")
        service = median(self.times[False])
        borrowed_service = median(self.times[True])
        def residual(pid):
            _,_,rank = tickets[pid]
            samples = self.times[rank >= 4]
            age = now - self.sent[pid]
            tail = [v-age for v in samples if v>age]
            return median(tail) if tail else min(samples)
        incumbents = {pid:residual(pid) for pid in tickets}
        def forecast(enable):
            slots = [incumbents[p] for p in fixed]+[0.]*(capacity-len(fixed))
            extra = [publish]*capacity if enable else []
            done = dict(incumbents)
            for pid in pending:
                if pid >= horizon.stop:
                    continue
                native = min(slots)+service
                if extra and min(extra)+borrowed_service<native:
                    i=extra.index(min(extra))
                    extra[i]+=borrowed_service
                    done[pid]=extra[i]
                else:
                    i=slots.index(min(slots))
                    slots[i]=native
                    done[pid]=native
            if any(pid not in done for pid in missing):
                return float("inf")
            finish=max(done[pid] for pid in missing)
            return max(publish,finish)+reclaim if enable else finish
        a,c=forecast(False),forecast(True)
        if not (a<float("inf") and c<float("inf")):
            return keep("incomplete_fifo_window")
        return dict(evidence, action="return" if a>c else "keep",
                    reason="positive_gain" if a>c else "cost_exceeds_gain",
                    keep_s=a, return_s=c, gain_s=a-c)
