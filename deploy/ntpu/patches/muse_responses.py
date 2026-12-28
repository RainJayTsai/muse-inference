"""Stateless text and function-call subset of Responses for Codex HTTP clients."""
import json
import time
import uuid

import anyio
import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse


def uid(prefix):
    return prefix + '_' + uuid.uuid4().hex


def text_parts(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or any(
        p.get("type") not in ("input_text", "output_text", "text") for p in value
    ):
        raise ValueError("Only text content is supported")
    return "\n".join(p["text"] for p in value)


def reasoning_text(item):
    summary = item.get("summary")
    if isinstance(summary, str):
        return summary or None
    if not isinstance(summary, list):
        return None
    texts = [p["text"] for p in summary
             if isinstance(p, dict) and p.get("type") in ("summary_text", "text") and p.get("text")]
    return "\n".join(texts) or None


def convert(body):
    if body.get("previous_response_id") or body.get("store") or body.get("conversation"):
        raise ValueError("Stateless endpoint: send full input history with store=false")
    if ((body.get("text") or {}).get("format") or {}).get("type", "text") != "text":
        raise ValueError("Structured output is not supported")
    messages = []
    if body.get("instructions"):
        messages.append(dict(role="system", content=text_parts(body["instructions"])))
    items = body["input"]
    if isinstance(items, str):
        items = [dict(role="user", content=items)]
    pending_reasoning = None
    for item in items:
        kind = item.get("type", "message")
        if kind == "reasoning":
            pending_reasoning = reasoning_text(item) or pending_reasoning
        elif kind == "message":
            message = dict(role=item["role"], content=text_parts(item["content"]))
            if item["role"] == "assistant" and pending_reasoning:
                message["reasoning_content"] = pending_reasoning
            pending_reasoning = None
            messages.append(message)
        elif kind == "function_call":
            call = dict(id=item["call_id"], type="function",
                        function=dict(name=item["name"], arguments=item["arguments"]))
            # Codex sends a preamble and its calls as separate items. Glimmer's template
            # ends a text-only assistant message with <|eot|>, so a split preamble
            # teaches the model to end its turn right after saying what it will do.
            if messages and messages[-1]["role"] == "assistant":
                turn = messages[-1]
                turn.setdefault("tool_calls", []).append(call)
            else:
                turn = dict(role="assistant", content=None, tool_calls=[call])
                messages.append(turn)
            if pending_reasoning:
                prior = turn.get("reasoning_content")
                turn["reasoning_content"] = (
                    f"{prior}\n{pending_reasoning}" if prior else pending_reasoning)
                pending_reasoning = None
        elif kind == "function_call_output":
            pending_reasoning = None
            messages.append(dict(role="tool", tool_call_id=item["call_id"],
                                 content=text_parts(item["output"])))
        else:
            raise ValueError(f"Unsupported input type: {kind}")
    summary_mode = (body.get("reasoning") or {}).get("summary")
    req = dict(model=body["model"], messages=messages, stream=True,
               stream_options={"include_usage": True}, include_reasoning=summary_mode != "none")
    tools = []
    for tool in body.get("tools") or []:
        if tool["type"] == "function":
            tools.append(dict(type="function", function={
                k: tool[k] for k in ("name","description","parameters") if k in tool}))
    if tools:
        req["tools"] = tools
    for k in ("temperature", "top_p", "tool_choice", "parallel_tool_calls"):
        if body.get(k) is not None:
            req[k] = body[k]
    if body.get("max_output_tokens") is not None:
        req["max_tokens"] = body["max_output_tokens"]
    effort = (body.get("reasoning") or {}).get("effort")
    if effort:
        req["reasoning_effort"] = effort
    return req


async def events(upstream, model):
    response = dict(id=uid("resp"), object="response", created_at=int(time.time()),
                    model=model, status="in_progress", output=[], error=None,
                    incomplete_details=None, usage=None, store=False)
    seq = 0
    def event(kind, **fields):
        nonlocal seq
        data = dict(type="response."+kind, sequence_number=seq, **fields)
        seq += 1
        return data

    yield event("created", response=response)
    yield event("in_progress", response=response)
    output = response["output"]
    msg = None
    reasoning_item = None
    reasoning_part = None
    reasoning_ref = None
    calls = {}
    finish = None
    try:
        async for line in upstream.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ValueError(chunk["error"].get("message", "Generation failed"))
            u = chunk.get("usage")
            if u:
                response["usage"] = dict(input_tokens=u["prompt_tokens"],
                    output_tokens=u["completion_tokens"], total_tokens=u["total_tokens"],
                    input_tokens_details=u.get("prompt_tokens_details") or {"cached_tokens":0},
                    output_tokens_details=u.get("completion_tokens_details") or {"reasoning_tokens":0})
            for choice in chunk.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                reasoning_text = delta.get("reasoning_content")
                if reasoning_text:
                    if reasoning_item is None:
                        reasoning_item = dict(type="reasoning", id=uid("rs"), summary=[], status="in_progress")
                        pos = len(output)
                        output.append(reasoning_item)
                        yield event("output_item.added", output_index=pos, item=reasoning_item)
                        reasoning_part = dict(type="summary_text", text="")
                        reasoning_item["summary"].append(reasoning_part)
                        reasoning_ref = dict(output_index=pos, item_id=reasoning_item["id"], summary_index=0)
                        yield event("reasoning_summary_part.added", part=reasoning_part, **reasoning_ref)
                    reasoning_part["text"] += reasoning_text
                    yield event("reasoning_summary_text.delta", delta=reasoning_text, **reasoning_ref)
                text = delta.get("content")
                if text:
                    if msg is None:
                        msg = dict(type="message", id=uid("msg"), role="assistant",
                                   content=[], status="in_progress")
                        pos = len(output)
                        output.append(msg)
                        yield event("output_item.added", output_index=pos, item=msg)
                        part = dict(type="output_text", text="", annotations=[], logprobs=[])
                        msg["content"].append(part)
                        ref = dict(output_index=pos, item_id=msg["id"], content_index=0)
                        yield event("content_part.added", part=part, **ref)
                    part["text"] += text
                    yield event("output_text.delta", delta=text, logprobs=[], **ref)
                for tc in delta.get("tool_calls", []):
                    idx = tc.get("index", 0)
                    fn = tc.get("function", {})
                    if idx not in calls:
                        call = dict(type="function_call", id=uid("fc"), status="in_progress",
                                    call_id=tc.get("id") or uid("call"), name=fn["name"], arguments="")
                        calls[idx] = (len(output),call)
                        output.append(call)
                        yield event("output_item.added", output_index=len(output)-1, item=call)
                    n,call = calls[idx]
                    args = fn.get("arguments")
                    if args:
                        call["arguments"] += args
                        yield event("function_call_arguments.delta", output_index=n,
                                    item_id=call["id"], delta=args)
        if finish not in ("stop", "length", "tool_calls"):
            raise ValueError("Missing or unsupported Muse finish reason")
        status = "incomplete" if finish == "length" else "completed"
        if status == "incomplete":
            response["incomplete_details"] = {"reason":"max_output_tokens"}
        for i,item in enumerate(output):
            item["status"] = status
            if item is reasoning_item:
                yield event("reasoning_summary_text.done", text=reasoning_part["text"], **reasoning_ref)
                yield event("reasoning_summary_part.done", part=reasoning_part, **reasoning_ref)
            elif item is msg:
                yield event("output_text.done", text=part["text"], logprobs=[], **ref)
                yield event("content_part.done", part=part, **ref)
            else:
                yield event("function_call_arguments.done", item_id=item["id"], name=item["name"],
                            output_index=i, arguments=item["arguments"])
            yield event("output_item.done", output_index=i, item=item)
        response["status"] = status
        yield event(status, response=response)
    except (ValueError, KeyError, httpx.HTTPError) as exc:
        response.update(status="failed",error=dict(code="server_error",message=str(exc)))
        yield event("failed",response=response)


def install(app, base):
    @app.post("/v1/responses")
    async def responses(body: dict):
        try:
            req = convert(body)
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            return JSONResponse({"error":{"message":str(exc),"type":"invalid_request_error"}},400)
        # Fixed server-side URL. Reuse Muse's HTTP admission queue and cancellation.
        client = httpx.AsyncClient(trust_env=False,timeout=httpx.Timeout(None, connect=5))
        try:
            upstream = await client.send(client.build_request("POST", base+"/v1/chat/completions",
                                                              json=req),stream=True)
        except BaseException as exc:
            with anyio.CancelScope(shield=True):
                await client.aclose()
            if isinstance(exc, httpx.HTTPError):
                raise HTTPException(502,"Muse unavailable") from exc
            raise
        async def close():
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
                await client.aclose()
        if upstream.status_code != 200 or not body.get("stream"):
            try:
                if upstream.status_code != 200:
                    headers = {k:v for k,v in upstream.headers.items() if k in ("content-type","retry-after")}
                    return Response(await upstream.aread(), upstream.status_code, headers=headers)
                async for e in events(upstream, req["model"]):
                    if e["type"] in ("response.completed","response.incomplete","response.failed"):
                        return JSONResponse(e["response"],502 if e["type"]=="response.failed" else 200)
            finally:
                await close()
        async def stream():
            try:
                async for e in events(upstream, req["model"]):
                    yield "event: "+e["type"]+"\ndata: "+json.dumps(e,ensure_ascii=False)+"\n\n"
            finally:
                await close()
        return StreamingResponse(stream(),media_type="text/event-stream",
                                 headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
