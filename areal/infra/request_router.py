# SPDX-License-Identifier: Apache-2.0
"""FIFO admission for generation segments, independent of workflow ownership."""

import asyncio
import functools
import os
import random
import time
from collections import OrderedDict
from threading import Lock
from weakref import WeakKeyDictionary, WeakValueDictionary

import aiohttp

from areal.utils import request_trace


def _route_change(fn):
    @functools.wraps(fn)
    def wrapped(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        finally:
            for notify in tuple(self.change_listeners):
                notify()

    return wrapped


class RequestLeasePool:
    def __init__(self, addresses: list[str], capacity: int, task_affinity: bool = True):
        if not addresses or capacity < 1:
            raise ValueError("Request routing needs replicas and positive capacity")
        self.addresses = addresses
        self.capacity = capacity
        self.ready = [True] * len(addresses)
        self.versions = [0] * len(addresses)
        self.waiting = OrderedDict()
        self.active = {}
        self.serial = 0
        self.error = None
        self.change_listeners = []
        self.push_cancelled = None
        self.lock = Lock()
        self.fast_scan = os.getenv("AREAL_ROUTE_FAST_SCAN", "1") == "1"
        self.task_affinity = task_affinity
        self.groups = {}
        self.horizon_mode = None
        self.question_tiers = {}
        self.borrowed_ranks = frozenset()
        self.remaining_questions = None
        self.completed = {}
        self._last_answer_time = {}
        self._score_tail = None
        self.lengths = []
        self.window_lengths = []
        self.window_observations = []
        self.batch_metrics = os.getenv("AREAL_BATCH_DRAIN_METRICS", "0") == "1"
        self.window_migrations = []
        self.same_rank_restarts = (
            {} if os.getenv("AREAL_READY_GROUP_GRACE") == "1" else None
        )
        self.interrupted = {}
        self.rebalance_reservations = {}
        self.running_moved = set()
        self.running_versions = {}
        self.running_attempts = {}
        self.closing = set()
        self.evacuation_targets = {}
        self.retained_kv_pins = {}

    def configure_borrow_horizon(self, mode, borrowed_ranks, remaining_questions):
        if mode not in {"prefer", "reserve"}:
            raise ValueError("Unknown borrow horizon policy")
        self.horizon_mode = mode
        self.borrowed_ranks = frozenset(borrowed_ranks)
        self.remaining_questions = remaining_questions

    def _horizon_candidates(self, question, candidates, remaining):
        if not question or not candidates:
            return candidates
        # Count distinct live questions, not individual answers. Do not claim
        # that all live questions will necessarily finish in the current batch.
        overflow = self.question_tiers.get(question)
        if overflow is None:
            overflow = len(self.question_tiers) >= remaining
        if not overflow:
            return candidates
        dedicated = [r for r in candidates if r not in self.borrowed_ranks]
        if dedicated:
            return dedicated
        # Reserve borrowed capacity only while a dedicated destination is open;
        # withdrawal/epoch-transition safety and pinned handoffs take precedence.
        if self.horizon_mode == "reserve" and any(
            ready and r not in self.borrowed_ranks and r not in self.closing
            for r, ready in enumerate(self.ready)
        ):
            return []
        return candidates

    def acquire(
        self,
        ticket: str,
        request_id: str,
        group_id: str | None = None,
        group_size: int = 1,
        metrics: dict | None = None,
    ):
        if group_size < 1:
            raise ValueError("Group size must be positive")
        group_id = group_id if self.task_affinity else None
        item = dict(
            request_id=request_id,
            group_id=group_id,
            group_size=group_size,
            metrics=metrics or {},
        )
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.push_cancelled is not None and ticket in self.push_cancelled:
                raise RuntimeError("Request ticket was cancelled")
            if ticket in self.active:
                if any(self.active[ticket][k] != v for k, v in item.items()):
                    raise ValueError("Ticket metadata changed")
                return self.active[ticket].copy()
            if self.waiting.setdefault(ticket, item) != item:
                raise ValueError("Ticket metadata changed")
            active_ids = None
            if self.fast_scan:
                counts = [0] * len(self.addresses)
                active_ids = set()
                for lease in self.active.values():
                    counts[lease["rank"]] += 1
                    active_ids.add(lease["request_id"])
                for reserved in self.rebalance_reservations.values():
                    counts[reserved["rank"]] += 1
            else:
                counts = [
                    sum(x["rank"] == r for x in self.active.values())
                    + sum(x["rank"] == r for x in self.rebalance_reservations.values())
                    for r in range(len(self.addresses))
                ]
            available = [
                r
                for r in range(len(counts))
                if self.ready[r] and r not in self.closing and counts[r] < self.capacity
            ]
            if (
                self.fast_scan
                and not available
                and not self.rebalance_reservations
                and not self.retained_kv_pins
                and not self.running_versions
            ):
                # An existing group cannot admit onto a full replica. Preserve
                # metadata checks even on the saturated fast path.
                if self.groups:
                    for pending in self.waiting.values():
                        group = self.groups.get(pending["group_id"])
                        if (
                            pending["request_id"] not in active_ids
                            and group
                            and group["size"] != pending["group_size"]
                        ):
                            raise ValueError("Group size changed")
                # No normal or reserved destination can issue a lease in this pass.
                return None
            group_load = [
                sum(g["size"] for g in self.groups.values() if g["rank"] == r)
                for r in range(len(counts))
            ]
            rank = None
            # Oldest eligible ticket wins. A full preferred replica must not
            # block unrelated groups that can use the other replica.
            remaining = self.remaining_questions() if self.horizon_mode else 0
            for waiting_ticket, pending in self.waiting.items():
                already_active = (
                    pending["request_id"] in active_ids
                    if active_ids is not None
                    else any(
                        x["request_id"] == pending["request_id"]
                        for x in self.active.values()
                    )
                )
                if already_active:
                    continue
                group = self.groups.get(pending["group_id"])
                if group and group["size"] != pending["group_size"]:
                    raise ValueError("Group size changed")
                reservation = self.rebalance_reservations.get(pending["request_id"])
                if reservation is not None:
                    r = reservation["rank"]
                    if (
                        reservation.get("running")
                        and self.versions[r] != reservation["version"]
                    ):
                        self.error = "Running handoff destination changed version"
                        raise RuntimeError(self.error)
                    candidates = (
                        [r] if self.ready[r] and counts[r] <= self.capacity else []
                    )
                elif group and self.ready[group["rank"]]:
                    candidates = [group["rank"]] if group["rank"] in available else []
                else:
                    candidates = available
                evacuation = self.evacuation_targets.get(pending["request_id"])
                if evacuation is not None:
                    candidates = [r for r in available if r in evacuation]
                    pin = self.retained_kv_pins.get(pending["request_id"])
                    if pin is not None:
                        r = pin["rank"]
                        # close() waits for this import ACK: admit its already
                        # pinned continuation while rejecting unrelated new work.
                        candidates = (
                            [r] if self.ready[r] and counts[r] < self.capacity else []
                        )
                required_version = self.running_versions.get(pending["request_id"])
                if required_version is not None:
                    candidates = [
                        r for r in candidates if self.versions[r] == required_version
                    ]
                    if not any(v == required_version for v in self.versions):
                        self.error = "No compatible epoch remains for running handoff"
                        raise RuntimeError(self.error)
                if (
                    self.horizon_mode
                    and waiting_ticket.endswith(":1")
                    and group is None
                    and reservation is None
                    and evacuation is None
                    and required_version is None
                ):
                    candidates = self._horizon_candidates(
                        pending["metrics"].get("question_id"), candidates, remaining
                    )
                if not candidates:
                    continue
                if waiting_ticket != ticket:
                    return None
                rank = min(
                    candidates,
                    key=lambda r: (
                        group_load[r] if pending["group_id"] is not None else counts[r],
                        counts[r],
                        (r - self.serial) % len(counts),
                    ),
                )
                break
            if rank is None:
                return None
            question = item["metrics"].get("question_id")
            if (
                self.horizon_mode
                and ticket.endswith(":1")
                and question
                and question not in self.question_tiers
            ):
                overflow = len(self.question_tiers) >= remaining
                self.question_tiers[question] = overflow
                request_trace.emit(
                    "borrow_horizon_assignment",
                    question_id=question,
                    overflow=overflow,
                    remaining=remaining,
                    rank=rank,
                )
            if group_id is not None:
                previous = self.groups.get(group_id)
                if previous is None or previous["rank"] != rank:
                    request_trace.emit(
                        "route_group_assign",
                        group_id=group_id,
                        group_size=group_size,
                        rank=rank,
                        previous_rank=previous["rank"] if previous else None,
                    )
                self.groups[group_id] = dict(rank=rank, size=group_size)
            if request_id in self.running_versions:
                attempts = self.running_attempts.get(request_id, 0) + 1
                if attempts > 3:
                    self.error = "Running handoff exceeded admission retry limit"
                    raise RuntimeError(self.error)
                self.running_attempts[request_id] = attempts
            self.serial += 1
            lease = dict(
                ticket=ticket,
                lease_id=self.serial,
                request_id=request_id,
                group_id=group_id,
                group_size=group_size,
                rank=rank,
                server=self.addresses[rank],
                version=self.versions[rank],
                running_handoff=request_id in self.running_versions,
                metrics=metrics or {},
            )
            self.waiting.pop(ticket)
            self.rebalance_reservations.pop(request_id, None)
            lease["acquired_monotonic"] = time.monotonic()
            self.active[ticket] = lease
            previous = self.interrupted.pop(request_id, None)
            if (
                previous is not None
                and previous[0] == rank
                and self.same_rank_restarts is not None
            ):
                samples = self.same_rank_restarts.setdefault(rank, [])
                samples.append(time.monotonic() - previous[1])
                del samples[:-128]
            if previous is not None and previous[0] != rank:
                self.window_migrations.append(time.monotonic() - previous[1])
            request_trace.emit("route_acquire", **lease)
            return lease.copy()

    @_route_change
    def finish_group(self, group_id: str):
        with self.lock:
            if any(x.get("group_id") == group_id for x in self.active.values()) or any(
                x.get("group_id") == group_id for x in self.waiting.values()
            ):
                raise RuntimeError("Group still has outstanding generation requests")
            self.groups.pop(group_id, None)
            self.question_tiers.pop(group_id, None)
            last = self._last_answer_time.pop(group_id, None)
            if last is not None:
                self._score_tail = time.monotonic() - last
            self.completed.pop(group_id, None)
            request_trace.emit("route_group_finished", group_id=group_id)

    @_route_change
    def release(
        self,
        ticket: str,
        lease_id: int,
        uncertain: bool = False,
        observation: dict | None = None,
    ):
        with self.lock:
            lease = self.active.get(ticket)
            if lease is None or lease["lease_id"] != lease_id:
                return  # Idempotent release, never free a newer generation.
            if uncertain:
                self.error = "Generation transport failed with unknown execution state"
                request_trace.emit("route_uncertain", **lease)
                return  # Fail closed: no second execution and no unsafe weight update.
            if observation and (
                observation.get("finished")
                or (
                    lease.get("running_handoff")
                    and observation.get("segment_tokens", 0) > 0
                )
            ):
                self.running_versions.pop(lease["request_id"], None)
                self.running_attempts.pop(lease["request_id"], None)
            if observation and observation.get("finished"):
                self.rebalance_reservations.pop(lease["request_id"], None)
                self.running_moved.discard(lease["request_id"])
                self.evacuation_targets.pop(lease["request_id"], None)
                question = lease.get("metrics", {}).get("question_id")
                if question is not None:
                    self.completed.setdefault(question, set()).add(lease["request_id"])
                    if self.batch_metrics:
                        self._last_answer_time[question] = time.monotonic()
                terminal = int(observation["total_tokens"]) < lease.get(
                    "metrics", {}
                ).get("max_new_tokens", float("inf"))
                self.lengths.append(int(observation["total_tokens"]))
                if self.batch_metrics:
                    self.window_lengths.append(int(observation["total_tokens"]))
                    self.window_observations.append(
                        dict(
                            request_id=lease["request_id"],
                            question_id=question,
                            length=int(observation["total_tokens"]),
                            lease_id=lease["lease_id"],
                            released_monotonic=time.monotonic(),
                            lease_seconds=time.monotonic()
                            - lease["acquired_monotonic"],
                            done=True,
                            event=terminal,
                        )
                    )
                self.lengths = self.lengths[-256:]
            elif observation and self.batch_metrics:
                self.interrupted[lease["request_id"]] = (
                    lease["rank"],
                    time.monotonic(),
                )
            del self.active[ticket]
            request_trace.emit("route_release", **lease)

    @_route_change
    def cancel_wait(self, ticket: str):
        with self.lock:
            if self.push_cancelled is not None:
                self.push_cancelled.add(ticket)
            pending = self.waiting.pop(ticket, None)
            if pending:
                self.rebalance_reservations.pop(pending["request_id"], None)
                self.evacuation_targets.pop(pending["request_id"], None)
            if ticket in self.active:
                self.error = "Request cancelled with an outstanding lease"

    @_route_change
    def close(self, rank: int):
        # A running handoff pins both epochs until the response prefix has
        # arrived and the destination owns a lease. Never hold the pool lock
        # while waiting: release/acquire callbacks must be able to progress.
        deadline = time.monotonic() + 10.0
        with self.lock:
            self.closing.add(rank)
        while True:
            with self.lock:
                pinned = any(
                    r.get("running") and rank in (r["source_rank"], r["rank"])
                    for r in (
                        *self.rebalance_reservations.values(),
                        *self.retained_kv_pins.values(),
                    )
                )
                if self.error:
                    raise RuntimeError(self.error)
                if not pinned:
                    self.ready[rank] = False
                    self.closing.discard(rank)
                    self.rebalance_reservations = {
                        rid: r
                        for rid, r in self.rebalance_reservations.items()
                        if r["rank"] != rank
                    }
                    return
                if time.monotonic() >= deadline:
                    self.error = (
                        "Running handoff did not acknowledge before publication"
                    )
                    raise TimeoutError(self.error)
            time.sleep(0.01)

    def _check_handoff_epoch(self, rank):
        if any(
            r.get("running") and rank in (r["source_rank"], r["rank"])
            for r in (
                *self.rebalance_reservations.values(),
                *self.retained_kv_pins.values(),
            )
        ):
            raise RuntimeError("Running handoff pins replica epoch")

    @_route_change
    def open(self, rank: int, version: int):
        with self.lock:
            self._check_handoff_epoch(rank)
            if self.error:
                raise RuntimeError(self.error)
            if any(x["rank"] == rank for x in self.active.values()):
                raise RuntimeError(
                    "Cannot change replica epoch with outstanding leases"
                )
            self.versions[rank] = version
            self.ready[rank] = True

    @_route_change
    def reopen(self, rank: int, version: int):
        """Resume same-version retained leases without changing their model epoch."""
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if self.versions[rank] != version:
                raise RuntimeError(
                    "Retained leases cannot resume under another version"
                )
            self.ready[rank] = True

    @_route_change
    def set_version(self, rank: int, version: int):
        with self.lock:
            self._check_handoff_epoch(rank)
            if any(x["rank"] == rank for x in self.active.values()):
                raise RuntimeError("Version change requires drained requests")
            self.versions[rank] = version

    def admission_snapshot(self, version: int) -> dict:
        """Read bounded routing state without copying request histories or device RPCs."""
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            return dict(
                ready=[
                    ready
                    and rank not in self.closing
                    and self.versions[rank] == version
                    for rank, ready in enumerate(self.ready)
                ],
                capacity=self.capacity,
                waiting=len(self.waiting),
            )

    def drain_snapshot(self, rotate=False) -> dict:
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            lengths = list(self.window_lengths)
            migrations = list(self.window_migrations)
            observations = list(self.window_observations)
            if rotate:
                self.window_lengths.clear()
                self.window_migrations.clear()
                self.window_observations.clear()
            return dict(
                capacity=self.capacity,
                ready=list(self.ready),
                versions=list(self.versions),
                task_affinity=self.task_affinity,
                running_moved=list(self.running_moved),
                reserved=len(self.rebalance_reservations),
                score_tail=self._score_tail or 0.0,
                window_lengths=lengths,
                window_migrations=migrations,
                window_observations=observations,
                active=[dict(x) for x in self.active.values()],
                waiting=[dict(x) for x in self.waiting.values()],
                completed={k: list(v) for k, v in self.completed.items()},
                lengths=list(self.lengths),
            )

    @_route_change
    def force_prefix_evacuation(self, source_rank: int, target_ranks: list[int]):
        """R027 mandatory continuation: no gain filter or destination slot reservation.

        Prefix replay uses the destination's actual version. Source leases remain
        owned until their acknowledged abort responses arrive via release().
        Busy destinations queue through normal FIFO admission.
        """
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            if (
                self.ready[source_rank]
                or not target_ranks
                or source_rank in target_ranks
            ):
                raise ValueError(
                    "Evacuation requires a closed source and other targets"
                )
            if any(r < 0 or r >= len(self.addresses) for r in target_ranks):
                raise ValueError("Invalid evacuation destination")
            leases = [dict(r) for r in self.active.values() if r["rank"] == source_rank]
            for lease in leases:
                rid = lease["request_id"]
                self.rebalance_reservations.pop(rid, None)
                self.running_versions.pop(rid, None)
                self.running_attempts.pop(rid, None)
                self.evacuation_targets[rid] = tuple(target_ranks)
            return leases

    @_route_change
    def pin_retained_kv(self, lease, target):
        """Pin a mandatory continuation to its staged same-version destination.

        Unlike optional rebalance, a full destination queues rather than vetoing
        evacuation. Source ownership is unchanged until the native abort reply.
        """
        with self.lock:
            current = self.active.get(lease["ticket"])
            if (
                current != lease
                or self.ready[lease["rank"]]
                or target not in self.evacuation_targets.get(lease["request_id"], ())
                or not self.ready[target]
                or target in self.closing
                or self.versions[target] != lease["version"]
            ):
                raise RuntimeError("Retained KV destination or ownership changed")
            rid = lease["request_id"]
            self.evacuation_targets[rid] = (target,)
            self.running_versions[rid] = lease["version"]
            self.running_attempts.pop(rid, None)
            self.retained_kv_pins[rid] = dict(
                running=True,
                source_rank=lease["rank"],
                rank=target,
                lease_id=lease["lease_id"],
            )

    @_route_change
    def complete_retained_kv(self, lease):
        """Release the publication fence only after native import/replay ACK."""
        with self.lock:
            pin = self.retained_kv_pins.get(lease["request_id"])
            if pin and pin["lease_id"] == lease["lease_id"]:
                del self.retained_kv_pins[lease["request_id"]]

    @_route_change
    def cancel_retained_kv(self, lease, targets):
        with self.lock:
            rid = lease["request_id"]
            pin = self.retained_kv_pins.get(rid)
            if pin and pin["lease_id"] == lease["lease_id"]:
                del self.retained_kv_pins[rid]
                self.running_versions.pop(rid, None)
                self.evacuation_targets[rid] = tuple(targets)

    @_route_change
    def reserve_rebalance(
        self, request_ids, version, source_rank=1, target_rank=0, *, running=False
    ):
        """Reserve target slots without releasing any source execution lease."""
        with self.lock:
            if (
                self.error
                or not all(self.ready)
                or source_rank in self.closing
                or target_rank in self.closing
                or any(v != version for v in self.versions)
            ):
                return {}
            if self.task_affinity or self.waiting:
                return {}  # Do not break affinity or displace existing FIFO waiters.
            room = (
                self.capacity
                - sum(r["rank"] == target_rank for r in self.active.values())
                - sum(
                    r["rank"] == target_rank
                    for r in self.rebalance_reservations.values()
                )
            )
            chosen = {}
            for rid, expected_lease in request_ids.items():
                leases = [
                    r
                    for r in self.active.values()
                    if r["request_id"] == rid and r["rank"] == source_rank
                ]
                if room <= 0:
                    break
                if (
                    len(leases) != 1
                    or leases[0]["lease_id"] != expected_lease
                    or leases[0]["version"] != version
                    or rid in self.rebalance_reservations
                    or (running and rid in self.running_moved)
                ):
                    continue
                lease = leases[0]
                self.rebalance_reservations[rid] = dict(
                    rank=target_rank,
                    version=version,
                    lease_id=lease["lease_id"],
                    running=running,
                    source_rank=source_rank,
                )
                if running:
                    self.running_moved.add(rid)
                    self.running_versions[rid] = version
                chosen[rid] = lease["lease_id"]
                room -= 1
            return chosen

    @_route_change
    def cancel_rebalance(self, reservations):
        with self.lock:
            for rid, lease_id in reservations.items():
                current = self.rebalance_reservations.get(rid)
                if current and current["lease_id"] == lease_id:
                    if current.get("running"):
                        self.running_versions.pop(rid, None)
                    del self.rebalance_reservations[rid]

    def restart_samples(self, rank):
        with self.lock:
            return tuple((self.same_rank_restarts or {}).get(rank, ()))

    def active_requests(self, rank: int) -> list[str]:
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            return [x["request_id"] for x in self.active.values() if x["rank"] == rank]

    def drain_until(self, rank: int, deadline: float, should_stop) -> str:
        """Wait only for existing leases; caller must close admission first."""
        with self.lock:
            if self.ready[rank]:
                raise RuntimeError("Drain requires closed admission")
        while True:
            if not self.active_requests(rank):
                return "empty"
            if should_stop():
                return "next_batch_ready"
            if time.monotonic() >= deadline:
                return "timeout"
            time.sleep(0.01)

    def wait_empty(self, rank: int, timeout: float = 60.0):
        deadline = time.monotonic() + timeout
        while True:
            with self.lock:
                if self.error:
                    raise RuntimeError(self.error)
                if not any(x["rank"] == rank for x in self.active.values()):
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Generation leases did not drain before model transition"
                )
            time.sleep(0.01)


# Bound callback connections independently of the generation connector. Each worker
# loop has its own limits; release/cancel traffic must not queue behind acquire polls.
_route_lanes = WeakKeyDictionary()
_ROUTE_ATTEMPTS = 5
_ROUTE_TIMEOUT = 60.0
_route_jitter = random.SystemRandom()


def _route_lane(address: str, action: str):
    loop = asyncio.get_running_loop()
    lanes = _route_lanes.setdefault(loop, WeakValueDictionary())
    key = (address, action == "acquire")
    lane = lanes.get(key)
    if lane is None:
        lane = asyncio.Semaphore(16 if action == "acquire" else 4)
        lanes[key] = lane
    return lane


async def route_call(session, address: str, action: str, **payload):
    """Retry idempotent lease operations, never generation or model updates.

    An acquire response can be lost after the server grants a lease. Reuse the
    exact ticket/payload so the retry acknowledges that lease, rather than creating
    a second execution. Server/application errors remain fatal.
    """
    retryable = action in {
        "acquire",
        "release",
        "release_many",
        "cancel",
        "finish_group",
    }
    deadline = time.monotonic() + _ROUTE_TIMEOUT
    lane = _route_lane(address, action)
    for attempt in range(_ROUTE_ATTEMPTS):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Request route callback deadline exceeded")
        try:
            # Include local admission in the deadline. The semaphore is released
            # before retry delays or the acquire polling interval.
            async with asyncio.timeout(remaining):
                async with lane:
                    async with session.post(
                        f"http://{address}/callback/request_route",
                        json=dict(action=action, **payload),
                        timeout=aiohttp.ClientTimeout(
                            total=max(0.001, deadline - time.monotonic())
                        ),
                    ) as response:
                        response.raise_for_status()
                        return await response.json()
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError) as exc:
            if not retryable or attempt + 1 == _ROUTE_ATTEMPTS:
                raise
            request_trace.emit(
                "route_transport_retry",
                action=action,
                ticket=payload.get("ticket"),
                attempt=attempt + 1,
                error=type(exc).__name__,
            )
            delay = min(0.05 * 2**attempt, 0.5) * _route_jitter.uniform(0.75, 1.25)
            await asyncio.sleep(min(delay, max(0.0, deadline - time.monotonic())))


async def acquire_route(
    session,
    address: str,
    ticket: str,
    request_id: str,
    group_id: str | None = None,
    group_size: int = 1,
    metrics: dict | None = None,
):
    started = time.monotonic()
    calls = 0
    try:
        mode = os.getenv("AREAL_ROUTE_TRANSPORT", "push")
        if mode not in {"poll", "push", "push_or_poll"}:
            raise ValueError("Unknown request route transport")
        if mode != "poll":
            from areal.infra.request_push import push_acquire

            lease = await push_acquire(
                session,
                address,
                mode=mode,
                ticket=ticket,
                request_id=request_id,
                group_id=group_id,
                group_size=group_size,
                metrics=metrics,
            )
            if lease is not None:
                request_trace.emit(
                    "route_admission",
                    ticket=ticket,
                    transport="push",
                    poll_calls=0,
                    wait_seconds=time.monotonic() - started,
                )
                return lease
        while True:
            calls += 1
            lease = await route_call(
                session,
                address,
                "acquire",
                ticket=ticket,
                request_id=request_id,
                group_id=group_id,
                group_size=group_size,
                metrics=metrics,
            )
            if lease is not None:
                request_trace.emit(
                    "route_admission",
                    ticket=ticket,
                    transport="poll",
                    poll_calls=calls,
                    wait_seconds=time.monotonic() - started,
                )
                return lease
            await asyncio.sleep(0.02)
    except BaseException:
        await asyncio.shield(route_call(session, address, "cancel", ticket=ticket))
        raise


def workflow_group_id(task_id: int | None, is_eval: bool) -> str | None:
    return None if task_id is None else f"{'eval' if is_eval else 'rollout'}:{task_id}"
