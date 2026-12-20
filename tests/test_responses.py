# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest

pytest.importorskip("muse_inference._vendor")
from muse_inference import responses  # noqa: E402


async def chunks(*payloads):
    for payload in payloads:
        yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


async def collect(*payloads):
    return [
        json.loads(event.split("data: ", 1)[1])
        async for event in responses._stream(chunks(*payloads), "model")
    ]


def test_streamed_function_call_round_trip():
    call = {"index": 0, "id": "call_1", "function": {"name": "weather", "arguments": '{"city":'}}
    tail = {"index": 0, "function": {"arguments": '"Paris"}'}}
    events = asyncio.run(
        collect(
            {"choices": [{"delta": {"tool_calls": [call]}}]},
            {"choices": [{"delta": {"tool_calls": [tail]}, "finish_reason": "tool_calls"}]},
        )
    )
    assert [e["type"] for e in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    item = events[-1]["response"]["output"][0]
    assert item["arguments"] == events[-3]["arguments"] == '{"city":"Paris"}'
    assert item["id"] == events[3]["item_id"] == events[4]["item_id"]
    assert item["call_id"] == "call_1"
    request = responses.convert(
        {
            "model": "model",
            "input": [
                item,
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"},
            ],
        }
    )
    assert request.messages[0].tool_calls[0].id == request.messages[1].tool_call_id


def test_length_and_error_are_not_success():
    events = asyncio.run(
        collect({"choices": [{"delta": {"content": "A"}, "finish_reason": "length"}]})
    )
    assert events[-1]["type"] == "response.incomplete"
    assert events[-1]["response"]["incomplete_details"]["reason"] == "max_output_tokens"
    for payload in ({"error": {"message": "generation failed"}}, {"choices": []}):
        events = asyncio.run(collect(payload))
        assert events[-1]["type"] == "response.failed"


def test_closing_stream_releases_source():
    async def check():
        closed = asyncio.Event()

        async def source():
            try:
                yield ": keep-alive\n\n"
            finally:
                closed.set()

        stream = responses._stream(source(), "model")
        async for event in stream:
            if event.startswith(":"):
                break
        await stream.aclose()
        assert closed.is_set()

    asyncio.run(check())


def test_responses_and_chat_share_one_admission_limit():
    async def check():
        started, release = asyncio.Event(), asyncio.Event()

        async def app(scope, receive, send):
            assert scope["path"] == "/v1/responses"
            started.set()
            await release.wait()

        admit = responses._shared_admission(
            app, active=1, queued=0, max_bytes=100, upload_timeout=1
        )

        async def receive():
            return {"type": "http.request", "body": b"{}"}

        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "headers": []}
        first = asyncio.create_task(admit(dict(scope, path="/v1/responses"), receive, send))
        try:
            await started.wait()
            await admit(dict(scope, path="/v1/chat/completions"), receive, send)
            assert sent[0]["status"] == 429
            assert (b"retry-after", b"1") in sent[0]["headers"]
        finally:
            release.set()
            await first

    asyncio.run(asyncio.wait_for(check(), 5))
