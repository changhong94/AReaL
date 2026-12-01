import asyncio

import pytest

from areal.infra.lease_receipts import ReleaseReceipts, apply_receipts
from areal.infra.request_router import RequestLeasePool


def receipt(i):
    return dict(ticket=str(i), lease_id=i, uncertain=False, observation=None)


def test_ack_barrier_and_bounded_frames():
    async def scenario():
        started, acknowledged = [], asyncio.Event()

        async def send(session, address, action, **payload):
            started.append((address, action, payload))
            await acknowledged.wait()
            return "ok"

        group = ReleaseReceipts()
        tasks = [
            asyncio.create_task(group.send(send, 1, "a", receipt(i))) for i in range(35)
        ]
        tasks.append(asyncio.create_task(group.send(send, 1, "b", receipt(36))))
        for _ in range(4):
            await asyncio.sleep(0)
        assert not any(t.done() for t in tasks)
        assert [len(p["receipts"]) for address, _, p in started if address == "a"] == [
            16,
            16,
            3,
        ]
        assert started[-1][0:2] == ("b", "release")
        acknowledged.set()
        assert await asyncio.gather(*tasks) == ["ok"] * len(tasks)

    asyncio.run(scenario())


def test_per_request_failure_and_uncertain_direct():
    async def scenario():
        seen = []

        async def send(session, address, action, **payload):
            seen.append((action, payload))
            raise RuntimeError("transport failure")

        r = ReleaseReceipts()
        results = await asyncio.gather(
            r.send(send, None, "", receipt(1)),
            r.send(send, None, "", receipt(2)),
            r.send(send, None, "", dict(receipt(3), uncertain=True)),
            return_exceptions=True,
        )
        assert all(isinstance(exc, RuntimeError) for exc in results)
        assert seen[0][0] == "release" and seen[0][1]["uncertain"]
        assert seen[1][0] == "release_many"

    asyncio.run(scenario())


def test_pool_retries_preserve_lease_owner_and_close_fence():
    pool = RequestLeasePool(["local"], 2)
    a = pool.acquire("one", "old")
    b = pool.acquire("two", "other")
    pool.close(0)
    rows = [dict(ticket=x["ticket"], lease_id=x["lease_id"]) for x in (a, b)]
    apply_receipts(pool, rows)
    pool.wait_empty(0, timeout=0)
    pool.open(0, 1)
    c = pool.acquire("one", "new")
    apply_receipts(pool, rows)
    assert pool.active["one"] == c
    assert c["version"] == 1


def test_invalid_frame_never_releases_first_item():
    pool = RequestLeasePool(["local"], 1)
    actual = pool.acquire("one", "request")
    row = dict(ticket=actual["ticket"], lease_id=actual["lease_id"])
    with pytest.raises(ValueError):
        apply_receipts(pool, [row, dict(row, uncertain=True)])
    assert "one" in pool.active
