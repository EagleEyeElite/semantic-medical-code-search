import asyncio
import json

import pytest
import websockets

from rerank.push import Pusher, push_url


def test_the_token_rides_as_a_query_parameter():
    assert push_url("wss://s/ws/gpu/push", "t0k") == "wss://s/ws/gpu/push?token=t0k"
    assert push_url("wss://s/ws/gpu/push?x=1", "t0k") == "wss://s/ws/gpu/push?x=1&token=t0k"
    assert push_url("wss://s/ws/gpu/push", None) == "wss://s/ws/gpu/push"


def test_frames_are_pushed_on_change_and_on_the_loading_cadence():
    asyncio.run(_frames_are_pushed())


async def _frames_are_pushed():
    """The service connects OUT and sends: a frame on connect, one whenever
    it is poked (a step changed), and one every half second while loading
    without being asked -- nobody polls it."""
    received: list[dict] = []
    got_three = asyncio.Event()

    async def handler(ws):
        async for message in ws:
            received.append(json.loads(message))
            if len(received) >= 3:
                got_three.set()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        counter = {"n": 0}

        def frame():
            counter["n"] += 1
            return {"n": counter["n"], "readiness": {"status": "loading", "progress": {"done_bytes": counter["n"]}}}

        pusher = Pusher(f"ws://127.0.0.1:{port}/ws/gpu/push", "secret", frame, ready=lambda: False)
        task = asyncio.create_task(pusher.run())
        await asyncio.wait_for(got_three.wait(), timeout=5)
        # Three frames in well under two seconds: the loading cadence, not a poll.
        assert [f["n"] for f in received[:3]] == [1, 2, 3]
        # A poke sends at once.
        before = len(received)
        pusher.poke()
        await asyncio.sleep(0.15)
        assert len(received) > before
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_an_absent_search_service_is_retried_not_fatal():
    asyncio.run(_absent_is_retried())


async def _absent_is_retried():
    pusher = Pusher("ws://127.0.0.1:1/ws/gpu/push", None, lambda: {}, ready=lambda: True)
    task = asyncio.create_task(pusher.run())
    await asyncio.sleep(0.5)
    assert not task.done()  # still trying, nothing raised
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
