# SPDX-License-Identifier: Apache-2.0

"""Coalesce completed HTTP lease receipts from one event-loop turn."""

import asyncio
from weakref import WeakKeyDictionary


class ReleaseReceipts:
    def __init__(self):
        self.pending = WeakKeyDictionary()

    async def send(self, send, session, address, payload):
        if payload.get("uncertain"):
            # Poison the pool immediately if execution could have continued.
            return await send(session, address, "release", **payload)
        loop = asyncio.get_running_loop()
        by_endpoint = self.pending.setdefault(loop, {})
        key = (session, address)
        batch = by_endpoint.get(key)
        if batch is None or len(batch) == 16:
            batch = []
            by_endpoint[key] = batch
            loop.create_task(self._flush(send, by_endpoint, key, batch))
        done = loop.create_future()
        batch.append((payload, done))
        return await done

    async def _flush(self, send, by_endpoint, key, batch):
        if by_endpoint.get(key) is batch:
            del by_endpoint[key]
        session, address = key
        try:
            if len(batch) == 1:
                result = await send(session, address, "release", **batch[0][0])
            else:
                result = await send(
                    session,
                    address,
                    "release_many",
                    receipts=[payload for payload, _ in batch],
                )
        except BaseException as exc:
            for _, done in batch:
                if not done.done():
                    done.set_exception(exc)
            return
        for _, done in batch:
            if not done.done():
                done.set_result(result)


def apply_receipts(pool, receipts):
    if not isinstance(receipts, list) or not 1 <= len(receipts) <= 16:
        raise ValueError("Expected one to sixteen lease releases")
    # Validate the envelope before mutating the pool. The existing release
    # still checks the unique lease ID, records observations, and wakes waiters.
    for item in receipts:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("ticket"), str)
            or type(item.get("lease_id")) is not int
            or item.get("uncertain", False) is not False
            or set(item) - {"ticket", "lease_id", "uncertain", "observation"}
        ):
            raise ValueError("Invalid completed lease receipt")
    for item in receipts:
        pool.release(**item)


releases = ReleaseReceipts()
