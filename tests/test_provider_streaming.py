"""The real providers with the SDK replaced by a stub (no network), run inside a ChatSession."""
from types import SimpleNamespace as NS

import anthropic
import httpx2
import openai
import pytest

from llm_chat.core.error import BadRequest, ConnectionFailed, RateLimited
from llm_chat.core.provider import (
    ChatRequest, Message, Stop, TextBlock, TextDelta, ToolCall, ToolResult, ToolSpec, Usage,
)
from llm_chat.core.session import ChatSession
from llm_chat.core.usage import UsageTracker
from llm_chat.providers.anthropic_provider import AnthropicProvider
from llm_chat.providers.openai_provider import OpenAiProvider


class StubCreate:
    """Stands in for `messages.create` / `chat.completions.create`.

    Returns the scripted items as a stream; an exception in the script is raised at that point.
    """

    def __init__(self, *items):
        self.items = items
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        # Copy the messages: the session passes its own list, which changes after the turn.
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})
        return self._stream()

    def _stream(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item


def session_for(provider) -> ChatSession:
    return ChatSession(provider, "m", sleep=lambda seconds: None, usage=UsageTracker(pricing={}))


def collect(session, content="hi"):
    """Run one turn; return (yielded texts, raised exception or None)."""
    texts = []
    try:
        for event in session.send(content):
            texts.append(event.text)
    except Exception as ex:
        return texts, ex
    return texts, None


# ---- Anthropic ----

def a_usage(**kw):
    fields = dict(input_tokens=None, output_tokens=None, cache_creation_input_tokens=None, cache_read_input_tokens=None)
    fields.update(kw)
    return NS(**fields)


def message_start(input_tokens=10, cache_read=0, cache_write=0):
    usage = a_usage(input_tokens=input_tokens, output_tokens=1,
                    cache_read_input_tokens=cache_read, cache_creation_input_tokens=cache_write)
    return NS(type="message_start", message=NS(usage=usage))


def text_delta(text):
    return NS(type="content_block_delta", delta=NS(type="text_delta", text=text))


def message_delta(output_tokens, stop_reason="end_turn"):
    return NS(type="message_delta", usage=a_usage(output_tokens=output_tokens), delta=NS(stop_reason=stop_reason))


@pytest.fixture
def anthropic_session():
    return session_for(AnthropicProvider(api_key="test"))


def use_stub(session, stub):
    if isinstance(session.provider, AnthropicProvider):
        session.provider._client = NS(messages=NS(create=stub))
    else:
        session.provider._client = NS(chat=NS(completions=NS(create=stub)))
    return stub


def test_anthropic_streams_text_and_usage(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(
        message_start(input_tokens=12, cache_read=100, cache_write=20),
        NS(type="content_block_start", index=0, content_block=NS(type="text")),
        text_delta("Hel"),
        NS(type="content_block_delta", delta=NS(type="thinking_delta", thinking="hmm")),
        text_delta("lo"),
        message_delta(output_tokens=7),
        NS(type="message_stop"),
    ))
    texts, error = collect(anthropic_session)
    assert error is None
    assert texts == ["Hel", "lo"]
    u = anthropic_session.last_usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_input_tokens, u.cache_creation_input_tokens) == (12, 7, 100, 20)
    assert anthropic_session.conversation.messages[-1] == Message.assistant("Hello")
    assert stub.calls[0]["stream"] is True


def test_anthropic_sends_system_and_history_separately(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(1)))
    anthropic_session.conversation.system = "be brief"
    collect(anthropic_session, "hi")
    call = stub.calls[0]
    assert call["system"] == "be brief"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert call["model"] == anthropic_session.model


@pytest.mark.parametrize("network_error", [
    httpx2.ReadError("connection reset"),
    httpx2.RemoteProtocolError("peer closed connection"),
    httpx2.ReadTimeout("timed out"),
])
def test_anthropic_connection_lost_mid_stream_becomes_connection_failed(anthropic_session, network_error):
    use_stub(anthropic_session, StubCreate(message_start(), text_delta("Hel"), network_error))
    texts, error = collect(anthropic_session)
    assert texts == ["Hel"]
    assert isinstance(error, ConnectionFailed)
    assert anthropic_session.conversation.messages == []


def test_anthropic_connection_lost_before_text_is_retried(anthropic_session):
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return StubCreate(message_start(), httpx2.ReadError("reset"))(**kwargs)
        return StubCreate(message_start(), text_delta("ok"), message_delta(1))(**kwargs)

    use_stub(anthropic_session, create)
    texts, error = collect(anthropic_session)
    assert error is None
    assert texts == ["ok"]
    assert calls == 2


def test_anthropic_sdk_error_is_mapped(anthropic_session):
    response = httpx2.Response(429, request=httpx2.Request("POST", "https://example.invalid"))
    error = anthropic.APIStatusError("slow down", response=response, body=None)
    use_stub(anthropic_session, StubCreate(error))
    anthropic_session.max_retries = 0
    _, raised = collect(anthropic_session)
    assert isinstance(raised, RateLimited)


# ---- OpenAI ----

def chunk(text=None, usage=None, finish_reason=None):
    choices = [NS(delta=NS(content=text), finish_reason=finish_reason)] if usage is None else []
    return NS(choices=choices, usage=usage)


def o_usage(prompt, completion, cached=None):
    details = NS(cached_tokens=cached, cache_write_tokens=None) if cached is not None else None
    return NS(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=details)


@pytest.fixture
def openai_session():
    return session_for(OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test"))


def test_openai_streams_text_and_usage(openai_session):
    stub = use_stub(openai_session, StubCreate(
        chunk("Hel"), chunk(None), chunk(""), chunk("lo"),
        chunk(usage=o_usage(100, 7, cached=60)),
    ))
    texts, error = collect(openai_session)
    assert error is None
    assert texts == ["Hel", "lo"]
    u = openai_session.last_usage
    assert (u.input_tokens, u.cache_read_input_tokens, u.output_tokens) == (40, 60, 7)
    assert stub.calls[0]["stream_options"] == {"include_usage": True}


def test_openai_puts_system_prompt_first_without_storing_it(openai_session):
    stub = use_stub(openai_session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    openai_session.conversation.system = "be brief"
    collect(openai_session, "hi")
    assert stub.calls[0]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert all(m.role != "system" for m in openai_session.conversation.messages)


def test_openai_without_system_prompt_sends_only_history(openai_session):
    stub = use_stub(openai_session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    collect(openai_session, "hi")
    assert stub.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


# ---- reply limit and stop reason ----

def test_anthropic_sends_reply_limit(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(1)))
    anthropic_session.max_tokens = 777
    collect(anthropic_session)
    assert stub.calls[0]["max_tokens"] == 777


@pytest.mark.parametrize("api_value, expected", [
    ("end_turn", "end_turn"),
    ("stop_sequence", "end_turn"),
    ("max_tokens", "max_tokens"),
    ("model_context_window_exceeded", "context_full"),
    ("refusal", "refusal"),
    (None, "end_turn"),
])
def test_anthropic_stop_reason(anthropic_session, api_value, expected):
    use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(5, stop_reason=api_value)))
    collect(anthropic_session)
    assert anthropic_session.last_stop_reason == expected


def test_anthropic_message_delta_still_updates_usage(anthropic_session):
    use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(42, stop_reason="max_tokens")))
    collect(anthropic_session)
    assert anthropic_session.last_usage.output_tokens == 42


@pytest.mark.parametrize("api_value, expected", [
    ("stop", "end_turn"),
    ("length", "max_tokens"),
    ("content_filter", "refusal"),
])
def test_openai_finish_reason(openai_session, api_value, expected):
    use_stub(openai_session, StubCreate(chunk("ok"), chunk(None, finish_reason=api_value), chunk(usage=o_usage(5, 1))))
    collect(openai_session)
    assert openai_session.last_stop_reason == expected


def test_openai_finish_reason_in_same_chunk_as_text(openai_session):
    use_stub(openai_session, StubCreate(chunk("cut", finish_reason="length"), chunk(usage=o_usage(5, 1))))
    texts, _ = collect(openai_session)
    assert texts == ["cut"]
    assert openai_session.last_stop_reason == "max_tokens"


@pytest.mark.parametrize("base_url, param", [
    ("http://localhost:11434/v1/", "max_tokens"),
    ("http://127.0.0.1:11434/v1/", "max_tokens"),
    ("http://[::1]:11434/v1/", "max_tokens"),
    ("https://api.openai.com/v1", "max_completion_tokens"),
    ("https://my-proxy.example.com/v1", "max_completion_tokens"),
])
def test_openai_limit_parameter_name(base_url, param):
    session = session_for(OpenAiProvider(base_url=base_url, api_key="test"))
    stub = use_stub(session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    session.max_tokens = 321
    collect(session)
    call = stub.calls[0]
    assert call[param] == 321
    other = "max_completion_tokens" if param == "max_tokens" else "max_tokens"
    assert other not in call


# ---- OpenAI SDK errors inside stream() ----

OPENAI_REQUEST = httpx2.Request("POST", "https://example.invalid")


def openai_status_error(cls, status):
    return cls("msg", response=httpx2.Response(status, request=OPENAI_REQUEST), body=None)


def test_openai_rate_limit_when_starting_the_stream(openai_session):
    use_stub(openai_session, StubCreate(openai_status_error(openai.RateLimitError, 429)))
    openai_session.max_retries = 0
    _, error = collect(openai_session)
    assert isinstance(error, RateLimited)
    assert openai_session.conversation.messages == []


def test_openai_rate_limit_is_retried(openai_session):
    calls = 0

    def create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise openai_status_error(openai.RateLimitError, 429)
        return StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1)))(**kwargs)

    use_stub(openai_session, create)
    texts, error = collect(openai_session)
    assert error is None
    assert texts == ["ok"]
    assert calls == 2


def test_openai_connection_lost_mid_stream(openai_session):
    # The OpenAI SDK wraps network errors while streaming in APIConnectionError.
    use_stub(openai_session, StubCreate(chunk("Hel"), openai.APIConnectionError(request=OPENAI_REQUEST)))
    texts, error = collect(openai_session)
    assert texts == ["Hel"]
    assert isinstance(error, ConnectionFailed)
    assert openai_session.conversation.messages == []


def test_openai_error_event_mid_stream(openai_session):
    # An error sent inside the stream arrives as a plain APIError.
    use_stub(openai_session, StubCreate(chunk("Hel"), openai.APIError("server said no", request=OPENAI_REQUEST, body=None)))
    _, error = collect(openai_session)
    assert isinstance(error, BadRequest)
    assert "server said no" in str(error)
    assert isinstance(error.__cause__, openai.APIError)


def test_openai_broken_stream_reports_no_tokens(openai_session):
    # Usage comes in the last chunk, so a stream that breaks records nothing (review L6).
    use_stub(openai_session, StubCreate(chunk("Hel"), openai.APIConnectionError(request=OPENAI_REQUEST)))
    collect(openai_session)
    assert openai_session.usage.by_model == {}


# ---- prompt caching (review M7) ----

def test_anthropic_requests_prompt_caching(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(1)))
    collect(anthropic_session)
    assert stub.calls[0]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_caching_on_every_request(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(1)))
    collect(anthropic_session, "q1")
    stub.items = (message_start(cache_read=500), text_delta("ok"), message_delta(1))
    collect(anthropic_session, "q2")
    assert [c["cache_control"] for c in stub.calls] == [{"type": "ephemeral"}] * 2
    assert anthropic_session.last_usage.cache_read_input_tokens == 500


def test_openai_does_not_send_cache_control(openai_session):
    # OpenAI caches automatically; the parameter doesn't exist there.
    stub = use_stub(openai_session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    collect(openai_session)
    assert "cache_control" not in stub.calls[0]


def test_anthropic_ctrl_c_mid_stream_records_tokens_from_message_start(anthropic_session):
    use_stub(anthropic_session, StubCreate(message_start(input_tokens=10), text_delta("Hel"), KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        collect(anthropic_session)
    mu = anthropic_session.usage.by_model["m"]
    assert (mu.requests, mu.input_tokens, mu.output_tokens) == (1, 10, 1)


# ---- temperature ----

def test_openai_sends_temperature_when_set(openai_session):
    stub = use_stub(openai_session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    openai_session.temperature = 0.0
    collect(openai_session)
    assert stub.calls[0]["temperature"] == 0.0


def test_openai_omits_temperature_by_default(openai_session):
    stub = use_stub(openai_session, StubCreate(chunk("ok"), chunk(usage=o_usage(5, 1))))
    collect(openai_session)
    assert "temperature" not in stub.calls[0]


def test_anthropic_never_sends_temperature(anthropic_session):
    stub = use_stub(anthropic_session, StubCreate(message_start(), text_delta("ok"), message_delta(1)))
    collect(anthropic_session)
    assert "temperature" not in stub.calls[0]
    assert anthropic_session.provider.supports_temperature is False


# ---- tool calls ----

ADD = ToolSpec("add", "Add two numbers", {"type": "object", "properties": {"a": {"type": "number"}}})
CALL = ToolCall("call_1", "add", {"a": 2, "b": 3})
TOOL_TURN = [
    Message.user("2+3?"),
    Message.assistant("Adding.", (CALL,)),
    Message.from_tool_results((ToolResult("call_1", "5"), ToolResult("call_2", "bad", is_error=True))),
]


def request(messages=(Message.user("hi"),), tools=()) -> ChatRequest:
    return ChatRequest(model="m", system="", messages=list(messages), max_tokens=100, tools=list(tools))


def stream(provider, stub, req=None) -> list:
    use_stub(NS(provider=provider), stub)
    return list(provider.stream(req or request()))


def tool_use_start(index, call_id, name):
    return NS(type="content_block_start", index=index, content_block=NS(type="tool_use", id=call_id, name=name))


def json_delta(index, part):
    return NS(type="content_block_delta", index=index, delta=NS(type="input_json_delta", partial_json=part))


def test_anthropic_streams_a_tool_call_once_its_block_ends():
    provider = AnthropicProvider(api_key="test")
    events = stream(provider, StubCreate(
        message_start(),
        NS(type="content_block_start", index=0, content_block=NS(type="text")),
        text_delta("Adding."),
        NS(type="content_block_stop", index=0),
        tool_use_start(1, "call_1", "add"),
        json_delta(1, '{"a": 2, '),
        json_delta(1, '"b": 3}'),
        NS(type="content_block_stop", index=1),
        message_delta(9, stop_reason="tool_use"),
    ))
    assert [e for e in events if not isinstance(e, Usage)] == [TextDelta("Adding."), CALL, Stop("tool_use")]


def test_anthropic_tool_call_without_arguments():
    provider = AnthropicProvider(api_key="test")
    events = stream(provider, StubCreate(tool_use_start(0, "c", "now"), NS(type="content_block_stop", index=0)))
    assert events == [ToolCall("c", "now", {})]


def test_anthropic_invalid_tool_arguments_are_marked_on_the_call():
    provider = AnthropicProvider(api_key="test")
    [call] = stream(provider, StubCreate(tool_use_start(0, "c", "add"), json_delta(0, '{"a":'),
                                         NS(type="content_block_stop", index=0)))
    assert (call.id, call.name, call.arguments, call.raw_arguments) == ("c", "add", {}, '{"a":')
    assert call.arguments_error.startswith("Expecting value")


def test_anthropic_sends_tools_and_tool_turns():
    provider = AnthropicProvider(api_key="test")
    stub = StubCreate(message_start(), text_delta("5"), message_delta(1))
    stream(provider, stub, request(TOOL_TURN, tools=[ADD]))
    call = stub.calls[0]
    assert call["tools"] == [{"name": "add", "description": "Add two numbers", "input_schema": ADD.parameters}]
    assert call["messages"] == [
        {"role": "user", "content": "2+3?"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Adding."},
            {"type": "tool_use", "id": "call_1", "name": "add", "input": {"a": 2, "b": 3}},
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1", "content": "5", "is_error": False},
            {"type": "tool_result", "tool_use_id": "call_2", "content": "bad", "is_error": True},
        ]},
    ]


def test_anthropic_leaves_out_blank_text_next_to_a_tool_call():
    provider = AnthropicProvider(api_key="test")
    stub = StubCreate()
    stream(provider, stub, request([Message.user("q"), Message.assistant(" \n", (CALL,))]))
    assert [b["type"] for b in stub.calls[0]["messages"][1]["content"]] == ["tool_use"]


def test_anthropic_sends_results_and_text_of_one_message_in_order():
    provider = AnthropicProvider(api_key="test")
    stub = StubCreate()
    results_and_text = Message("user", (ToolResult("call_1", "5"), TextBlock("Thanks.")))
    stream(provider, stub, request([Message.user("q"), Message.assistant("", (CALL,)), results_and_text]))
    assert stub.calls[0]["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "5", "is_error": False},
        {"type": "text", "text": "Thanks."},
    ]


def test_anthropic_sends_no_tools_parameter_without_tools():
    provider = AnthropicProvider(api_key="test")
    stub = StubCreate()
    stream(provider, stub)
    assert "tools" not in stub.calls[0]


def tool_chunk(index, call_id=None, name=None, arguments=None, finish_reason=None):
    part = NS(index=index, id=call_id, function=NS(name=name, arguments=arguments))
    return NS(choices=[NS(delta=NS(content=None, tool_calls=[part]), finish_reason=finish_reason)], usage=None)


def test_openai_streams_tool_calls_when_the_model_finishes():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    events = stream(provider, StubCreate(
        chunk("Adding."),
        tool_chunk(0, "call_1", "add", '{"a": 2,'),
        tool_chunk(1, "call_2", "add", "{}"),
        tool_chunk(0, arguments=' "b": 3}'),
        chunk(None, finish_reason="tool_calls"),
        chunk(usage=o_usage(5, 1)),
    ))
    assert [e for e in events if not isinstance(e, Usage)] == [
        TextDelta("Adding."), CALL, ToolCall("call_2", "add", {}), Stop("tool_use"),
    ]


def test_openai_tool_call_without_id_or_finish_reason():
    # Some compatible servers send no call id, or end the stream without a finish reason.
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    part = NS(index=0, id=None, function=None)
    events = stream(provider, StubCreate(
        NS(choices=[NS(delta=NS(content=None, tool_calls=[part]), finish_reason=None)], usage=None),
        tool_chunk(0, name="now"),
    ))
    assert events == [ToolCall("call_0", "now", {})]


def test_openai_sends_tools_and_tool_turns():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    stub = StubCreate(chunk("5"), chunk(usage=o_usage(5, 1)))
    stream(provider, stub, request(TOOL_TURN, tools=[ADD]))
    call = stub.calls[0]
    assert call["tools"] == [{"type": "function", "function": {
        "name": "add", "description": "Add two numbers", "parameters": ADD.parameters}}]
    assert call["messages"] == [
        {"role": "user", "content": "2+3?"},
        {"role": "assistant", "content": "Adding.", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "5"},
        {"role": "tool", "tool_call_id": "call_2", "content": "Error: bad"},
    ]


def test_openai_tool_call_message_without_text_has_null_content():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    stub = StubCreate()
    stream(provider, stub, request([Message.user("q"), Message.assistant("", (CALL,))]))
    assert stub.calls[0]["messages"][1]["content"] is None


def test_openai_assistant_message_without_tool_calls_has_no_tool_calls_key():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    stub = StubCreate()
    stream(provider, stub, request([Message.user("q"), Message.assistant("a"), Message.user("q2")]))
    assert stub.calls[0]["messages"][1] == {"role": "assistant", "content": "a"}


def test_openai_sends_tool_results_before_the_text_of_the_same_message():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    stub = StubCreate()
    second = ToolCall("call_2", "add", {"a": 1, "b": 1})
    results_and_text = Message("user", (TextBlock("Thanks."), ToolResult("call_1", "5"), ToolResult("call_2", "2")))
    stream(provider, stub, request([Message.user("q"), Message.assistant("", (CALL, second)), results_and_text]))
    assert stub.calls[0]["messages"][2:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "5"},
        {"role": "tool", "tool_call_id": "call_2", "content": "2"},
        {"role": "user", "content": "Thanks."},
    ]


def test_openai_arguments_that_are_not_an_object_are_marked_on_the_call():
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    events = stream(provider, StubCreate(tool_chunk(0, "c", "add", "[1, 2]", finish_reason="tool_calls")))
    assert events[0] == ToolCall("c", "add", {}, raw_arguments="[1, 2]", arguments_error="not a JSON object")


def test_openai_sends_an_undecodable_call_back_with_empty_arguments():
    """Ollama rejects a request whose tool call arguments aren't valid JSON."""
    provider = OpenAiProvider(base_url="http://localhost:11434/v1/", api_key="test")
    stub = StubCreate()
    bad = ToolCall("c", "add", {}, raw_arguments='{"a":', arguments_error="Expecting value")
    stream(provider, stub, request([Message.user("q"), Message.assistant("", (bad,)),
                                    Message.from_tool_results((ToolResult("c", "invalid", is_error=True),))]))
    assert stub.calls[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"
