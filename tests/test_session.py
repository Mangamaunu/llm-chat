"""ChatSession: history, usage, retries and the tool loop, tested through FakeProvider."""
import pytest

from llm_chat.core.error import BadRequest, ConnectionFailed, LLMError, Overloaded, RateLimited, ServerError, ToolLoopLimit
from llm_chat.core.provider import Message, TextDelta, ToolCall, ToolResult, ToolSpec
from llm_chat.core.tools import Tool
from llm_chat.core.usage import UsageTracker
from fake_provider import FAKE_MODEL, Reply, chat, make_session, tool_reply


# ---- normal turns ----

def test_yields_chunks_in_order():
    session = make_session(Reply(["Hel", "lo", "!"]))
    assert list(session.send("hi")) == [TextDelta("Hel"), TextDelta("lo"), TextDelta("!")]


def test_turn_adds_user_and_joined_assistant_message():
    session = make_session(Reply(["Hel", "lo"]))
    chat(session, "hi")
    assert session.conversation.messages == [
        Message.user("hi"),
        Message.assistant("Hello"),
    ]


def test_next_request_includes_previous_turns():
    session = make_session("first answer", "second answer")
    chat(session, "q1")
    chat(session, "q2")
    assert session.provider.requests[1].messages == [
        Message.user("q1"),
        Message.assistant("first answer"),
        Message.user("q2"),
    ]


def test_system_prompt_is_kept_out_of_messages():
    session = make_session("arr")
    session.conversation.system = "You are a pirate."
    chat(session, "hi")
    assert session.provider.requests[0].system == "You are a pirate."
    assert all(m.role != "system" for m in session.conversation.messages)


def test_changed_model_is_used_for_the_next_request():
    session = make_session("ok")
    session.model = "other-model"
    chat(session, "hi")
    assert session.provider.requests[0].model == "other-model"
    assert session.last_usage.model == "other-model"


def test_reset_clears_history_and_last_turn_but_keeps_system_prompt():
    session = make_session(Reply(["cut"], stop_reason="max_tokens"))
    session.conversation.system = "sys"
    chat(session, "hi")
    session.reset()
    assert session.conversation.messages == []
    assert session.conversation.history_tokens == 0
    assert session.conversation.system == "sys"
    assert (session.last_usage, session.turn_usage, session.last_stop_reason) == (None, [], None)


def test_empty_reply_is_not_stored():
    # Anthropic rejects empty assistant messages, so one would break every later request.
    session = make_session(Reply([]))
    assert chat(session, "hi") == ""
    assert session.conversation.messages == []


def test_empty_reply_keeps_earlier_history():
    session = make_session("first", Reply([]))
    chat(session, "q1")
    before = list(session.conversation.messages)
    chat(session, "q2")
    assert session.conversation.messages == before


def test_chat_continues_normally_after_empty_reply():
    session = make_session(Reply([]), "ok")
    chat(session, "q1")
    assert chat(session, "q2") == "ok"
    assert session.provider.requests[1].messages == [Message.user("q2")]


def test_empty_reply_tokens_are_still_recorded():
    # The request was answered (and billed) even though the text is empty.
    session = make_session(Reply([], input_tokens=40, output_tokens=3))
    chat(session, "hi")
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens, mu.output_tokens) == (1, 40, 3)


# ---- usage ----

def test_successful_turn_sets_last_usage_and_records_it():
    session = make_session(Reply(["ok"], input_tokens=100, output_tokens=20))
    chat(session, "hi")
    assert session.last_usage.input_tokens == 100
    assert session.last_usage.output_tokens == 20
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens, mu.output_tokens) == (1, 100, 20)


def test_history_tokens_is_whole_prompt_plus_reply():
    session = make_session(Reply(["ok"], input_tokens=100, output_tokens=20, cache_read=300, cache_write=50))
    chat(session, "hi")
    assert session.conversation.history_tokens == 100 + 300 + 50 + 20


def test_usage_accumulates_over_turns():
    session = make_session(
        Reply(input_tokens=10, output_tokens=1),
        Reply(input_tokens=30, output_tokens=2),
    )
    chat(session, "a")
    chat(session, "b")
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens, mu.output_tokens) == (2, 40, 3)
    assert session.last_usage.input_tokens == 30


# ---- retries ----

@pytest.mark.parametrize("error", [RateLimited, Overloaded, ServerError, ConnectionFailed])
def test_retryable_error_is_retried_then_succeeds(error):
    session = make_session(error("temporary"), "ok")
    assert chat(session, "hi") == "ok"
    assert len(session.provider.requests) == 2
    assert len(session.provider.sleeps) == 1
    assert session.conversation.messages[-1] == Message.assistant("ok")


def test_retry_resends_the_same_messages():
    session = make_session(ServerError("boom"), "ok")
    chat(session, "hi")
    assert session.provider.requests[0].messages == session.provider.requests[1].messages == [Message.user("hi")]


def test_on_retry_is_called_once_per_retry():
    calls = []
    session = make_session(RateLimited("slow"), ServerError("boom"), "ok",
                        on_retry=lambda attempt, delay, exc: calls.append((attempt, delay, type(exc))))
    chat(session, "hi")
    assert [(a, e) for a, _, e in calls] == [(1, RateLimited), (2, ServerError)]
    assert [d for _, d, _ in calls] == session.provider.sleeps


def test_retry_without_callback_prints_nothing(capsys):
    session = make_session(RateLimited("slow down"), "ok")
    chat(session, "hi")
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_usage_tracker_can_be_passed_in():
    tracker = UsageTracker(pricing={})
    session = make_session("ok", usage=tracker)
    chat(session, "hi")
    assert session.usage is tracker
    assert tracker.by_model[FAKE_MODEL].requests == 1


def test_gives_up_after_max_retries():
    session = make_session(*[ServerError("down")] * 3, max_retries=2)
    with pytest.raises(ServerError):
        chat(session, "hi")
    assert len(session.provider.requests) == 3  # first try + 2 retries
    assert len(session.provider.sleeps) == 2
    assert session.conversation.messages == []


def test_zero_max_retries_means_one_attempt():
    session = make_session(ServerError("down"), max_retries=0)
    with pytest.raises(ServerError):
        chat(session, "hi")
    assert len(session.provider.requests) == 1
    assert session.provider.sleeps == []


@pytest.mark.parametrize("error", [BadRequest("bad"), LLMError("base"), ValueError("bug")])
def test_non_retryable_error_is_raised_at_once(error):
    session = make_session(error)
    with pytest.raises(type(error)):
        chat(session, "hi")
    assert len(session.provider.requests) == 1
    assert session.provider.sleeps == []


def test_no_retry_once_text_was_shown():
    session = make_session(Reply(["Hel"], error=ServerError("cut")), "never used")
    received = []
    with pytest.raises(ServerError):
        for event in session.send("hi"):
            received.append(event.text)
    assert received == ["Hel"]
    assert len(session.provider.requests) == 1
    assert session.provider.sleeps == []
    assert session.conversation.messages == []


def test_server_retry_after_sets_minimum_delay():
    session = make_session(RateLimited("wait", retry_after=3), "ok")
    chat(session, "hi")
    assert session.provider.sleeps == [3]


def test_retry_after_is_capped_by_max_delay():
    session = make_session(RateLimited("wait", retry_after=120), "ok", retry_max_delay=10)
    chat(session, "hi")
    assert session.provider.sleeps == [10]


def test_backoff_delay_stays_within_exponential_bounds():
    session = make_session(*[ServerError("down")] * 4, "ok", retry_base_delay=1.0, retry_max_delay=5.0)
    chat(session, "hi")
    for attempt, delay in enumerate(session.provider.sleeps):
        assert 0 <= delay <= min(5.0, 2 ** attempt)


def test_failed_attempt_with_tokens_is_still_billed():
    session = make_session(Reply([], input_tokens=50, error=ServerError("cut")), Reply(input_tokens=50, output_tokens=5))
    chat(session, "hi")
    mu = session.usage.by_model[FAKE_MODEL]
    assert mu.requests == 2
    assert mu.input_tokens == 100


def test_failed_attempt_without_tokens_is_not_recorded():
    session = make_session(ServerError("refused"), Reply(input_tokens=50, output_tokens=5))
    chat(session, "hi")
    assert session.usage.by_model[FAKE_MODEL].requests == 1


# ---- failures keep history valid ----

def test_failure_removes_only_the_unanswered_user_message():
    session = make_session("first", BadRequest("bad"))
    chat(session, "q1")
    before = list(session.conversation.messages)
    with pytest.raises(BadRequest):
        chat(session, "q2")
    assert session.conversation.messages == before


def test_failure_keeps_previous_last_usage_and_history_tokens():
    session = make_session(Reply(input_tokens=40, output_tokens=4), BadRequest("bad"))
    chat(session, "q1")
    last_usage, history_tokens = session.last_usage, session.conversation.history_tokens
    with pytest.raises(BadRequest):
        chat(session, "q2")
    assert session.last_usage is last_usage
    assert session.conversation.history_tokens == history_tokens


def test_stopping_the_stream_early_removes_the_user_message():
    session = make_session(Reply(["a", "b", "c"]))
    stream = session.send("hi")
    next(stream)
    stream.close()
    assert session.conversation.messages == []


def test_keyboard_interrupt_is_not_retried():
    session = make_session(KeyboardInterrupt(), "never used")
    with pytest.raises(KeyboardInterrupt):
        chat(session, "hi")
    assert len(session.provider.requests) == 1
    assert session.conversation.messages == []


# ---- tokens of an interrupted reply are still counted ----

def test_ctrl_c_mid_reply_records_tokens_already_used():
    # Like Anthropic: input tokens arrive before the text (message_start).
    session = make_session(Reply(["Hel"], input_tokens=50, error=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        chat(session, "hi")
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens) == (1, 50)
    assert session.conversation.messages == []


def test_closing_the_stream_early_records_tokens_already_used():
    session = make_session(Reply(["a", "b", "c"], input_tokens=50))
    stream = session.send("hi")
    next(stream)
    stream.close()
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens) == (1, 50)
    assert session.conversation.messages == []


def test_ctrl_c_before_any_token_count_records_nothing():
    # Like OpenAI: the counts come only at the end, so nothing is known yet.
    session = make_session(Reply(["Hel"], input_tokens=50, usage_at_end=True, error=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        chat(session, "hi")
    assert session.usage.by_model == {}


def test_ctrl_c_during_retry_wait_does_not_count_the_attempt_twice():
    def interrupted_sleep(delay):
        raise KeyboardInterrupt

    session = make_session(Reply([], input_tokens=50, error=ServerError("down")), "never used", sleep=interrupted_sleep)
    with pytest.raises(KeyboardInterrupt):
        chat(session, "hi")
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens) == (1, 50)


def test_can_chat_again_after_a_failure():
    session = make_session(BadRequest("bad"), "ok")
    with pytest.raises(BadRequest):
        chat(session, "q1")
    assert chat(session, "q2") == "ok"
    assert session.conversation.messages == [
        Message.user("q2"),
        Message.assistant("ok"),
    ]


@pytest.mark.parametrize("chunks", [[""], ["", ""], [" "], ["\n", "  "]])
def test_reply_without_visible_text_is_not_stored(chunks):
    # Anthropic rejects assistant messages that are empty or only whitespace.
    session = make_session(Reply(chunks))
    chat(session, "hi")
    assert session.conversation.messages == []


# ---- stop reason and reply limit ----

def test_default_reply_limit():
    assert make_session().max_tokens == 4096


def test_stop_reason_of_finished_turn():
    session = make_session(Reply(["cut"], stop_reason="max_tokens"))
    chat(session, "hi")
    assert session.last_stop_reason == "max_tokens"


def test_stop_reason_resets_on_the_next_turn():
    session = make_session(Reply(["cut"], stop_reason="max_tokens"), "full answer")
    chat(session, "q1")
    chat(session, "q2")
    assert session.last_stop_reason == "end_turn"


def test_stop_reason_comes_from_the_successful_attempt():
    # The failed attempt reported max_tokens; the retry that succeeded did not.
    session = make_session(Reply([], stop_reason="max_tokens", error=ServerError("cut")), "ok")
    chat(session, "hi")
    assert session.last_stop_reason == "end_turn"


def test_reply_cut_at_limit_is_kept_in_history():
    session = make_session(Reply(["partial"], stop_reason="max_tokens"))
    chat(session, "hi")
    assert session.conversation.messages[-1] == Message.assistant("partial")


# ---- retry waits are injectable ----

def test_sessions_sleep_with_time_sleep_by_default():
    import inspect
    import time

    from llm_chat.core.session import ChatSession

    assert inspect.signature(ChatSession.__init__).parameters["sleep"].default is time.sleep


def test_custom_sleep_receives_each_delay():
    waits = []
    session = make_session(ServerError("a"), ServerError("b"), "ok", sleep=waits.append)
    chat(session, "hi")
    assert len(waits) == 2


# ---- usage reported after the text (OpenAI) vs before it (Anthropic) ----

@pytest.mark.parametrize("usage_at_end", [False, True])
def test_usage_is_the_same_whenever_it_arrives(usage_at_end):
    session = make_session(Reply(["ok"], input_tokens=30, output_tokens=4, usage_at_end=usage_at_end))
    chat(session, "hi")
    u = session.last_usage
    assert (u.input_tokens, u.output_tokens) == (30, 4)
    assert session.conversation.history_tokens == 34
    assert session.usage.by_model[FAKE_MODEL].requests == 1


def test_stream_broken_before_text_with_usage_at_end_is_retried_and_not_billed():
    # OpenAI sends usage in the last chunk, so a broken stream reports no tokens.
    session = make_session(
        Reply([], input_tokens=50, error=ServerError("cut"), usage_at_end=True),
        Reply(["ok"], input_tokens=50, output_tokens=5, usage_at_end=True),
    )
    assert chat(session, "hi") == "ok"
    mu = session.usage.by_model[FAKE_MODEL]
    assert (mu.requests, mu.input_tokens) == (1, 50)  # only the attempt that finished


def test_stream_broken_after_text_with_usage_at_end_records_nothing():
    session = make_session(Reply(["Hel"], input_tokens=50, error=ServerError("cut"), usage_at_end=True))
    with pytest.raises(ServerError):
        chat(session, "hi")
    assert session.usage.by_model == {}
    assert session.last_usage is None
    assert session.conversation.messages == []


def test_stream_broken_after_text_with_usage_at_start_is_billed():
    # Anthropic sends input tokens in message_start, before any text.
    session = make_session(Reply(["Hel"], input_tokens=50, error=ServerError("cut")))
    with pytest.raises(ServerError):
        chat(session, "hi")
    assert session.usage.by_model[FAKE_MODEL].input_tokens == 50


# ---- the tool loop ----

ADD = Tool(
    ToolSpec("add", "Add two numbers", {"type": "object", "properties": {"a": {}, "b": {}}}),
    run=lambda a, b: a + b,
)


def fail(**kwargs):
    raise RuntimeError("disk full")


FAILING = Tool(ToolSpec("fail", "Always fails", {"type": "object"}), run=fail)

CALL = ToolCall("call_1", "add", {"a": 2, "b": 3})


def test_tools_are_offered_to_the_model():
    session = make_session("ok", tools=[ADD])
    chat(session, "hi")
    assert list(session.provider.requests[0].tools) == [ADD.spec]


def test_tool_call_is_run_and_its_result_sent_back():
    session = make_session(tool_reply(CALL), "It is 5.", tools=[ADD])
    assert chat(session, "2+3?") == "It is 5."
    assert session.provider.requests[1].messages == [
        Message.user("2+3?"),
        Message.assistant("", (CALL,)),
        Message.from_tool_results((ToolResult("call_1", "5"),)),
    ]


def test_tool_turn_is_kept_in_history():
    session = make_session(tool_reply(CALL), "It is 5.", tools=[ADD])
    chat(session, "2+3?")
    assert [m.role for m in session.conversation.messages] == ["user", "assistant", "user", "assistant"]
    assert session.conversation.messages[-1] == Message.assistant("It is 5.")


def test_send_yields_tool_calls_and_results_between_the_text():
    session = make_session(tool_reply(CALL, chunks=["Let me add. "]), "5", tools=[ADD])
    events = list(session.send("2+3?"))
    assert events == [TextDelta("Let me add. "), CALL, ToolResult("call_1", "5"), TextDelta("5")]


def test_text_before_a_tool_call_is_kept_with_the_call():
    session = make_session(tool_reply(CALL, chunks=["Let me add."]), "5", tools=[ADD])
    chat(session, "2+3?")
    assert session.conversation.messages[1] == Message.assistant("Let me add.", (CALL,))


def test_several_calls_in_one_reply_are_answered_together():
    second = ToolCall("call_2", "add", {"a": 1, "b": 1})
    session = make_session(tool_reply(CALL, second), "done", tools=[ADD])
    chat(session, "hi")
    assert session.provider.requests[1].messages[-1] == Message.from_tool_results(
        (ToolResult("call_1", "5"), ToolResult("call_2", "2")))


def test_unknown_tool_is_reported_to_the_model():
    session = make_session(tool_reply(ToolCall("c", "nope", {})), "sorry", tools=[ADD])
    chat(session, "hi")
    result = session.provider.requests[1].messages[-1].tool_results[0]
    assert result == ToolResult("c", "unknown tool 'nope'", is_error=True)


def test_failing_tool_is_reported_to_the_model():
    session = make_session(tool_reply(ToolCall("c", "fail", {})), "sorry", tools=[FAILING])
    chat(session, "hi")
    result = session.provider.requests[1].messages[-1].tool_results[0]
    assert result == ToolResult("c", "RuntimeError: disk full", is_error=True)


def test_wrong_arguments_are_reported_to_the_model():
    session = make_session(tool_reply(ToolCall("c", "add", {"a": 1})), "sorry", tools=[ADD])
    chat(session, "hi")
    result = session.provider.requests[1].messages[-1].tool_results[0]
    assert result.is_error and result.content.startswith("TypeError")


def test_invalid_json_arguments_are_reported_to_the_model():
    bad = ToolCall("c", "add", {}, raw_arguments='{"a": 2,', arguments_error="Expecting property name")
    session = make_session(tool_reply(bad), tool_reply(CALL), "It is 5.", tools=[ADD])
    assert chat(session, "2+3?") == "It is 5."
    result = session.provider.requests[1].messages[-1].tool_results[0]
    assert result == ToolResult(
        "c", 'the arguments are invalid JSON: Expecting property name. You sent: {"a": 2,', is_error=True)


def test_each_request_of_a_tool_turn_is_recorded():
    session = make_session(
        tool_reply(CALL, input_tokens=10, output_tokens=5),
        Reply(["5"], input_tokens=30, output_tokens=2),
        tools=[ADD],
    )
    chat(session, "2+3?")
    assert [(u.input_tokens, u.output_tokens) for u in session.turn_usage] == [(10, 5), (30, 2)]
    assert session.last_usage.input_tokens == 30
    assert session.usage.by_model[FAKE_MODEL].requests == 2
    assert session.conversation.history_tokens == 32


def test_request_after_a_tool_call_is_retried():
    session = make_session(tool_reply(CALL), ServerError("down"), "5", tools=[ADD])
    assert chat(session, "2+3?") == "5"
    assert len(session.provider.sleeps) == 1
    assert session.provider.requests[1].messages == session.provider.requests[2].messages


def test_failure_after_a_tool_call_removes_the_whole_turn():
    session = make_session("first", tool_reply(CALL), BadRequest("bad"), tools=[ADD])
    chat(session, "q1")
    before = list(session.conversation.messages)
    with pytest.raises(BadRequest):
        chat(session, "2+3?")
    assert session.conversation.messages == before


def test_empty_reply_after_a_tool_call_removes_the_whole_turn():
    session = make_session(tool_reply(CALL), Reply([]), tools=[ADD])
    chat(session, "2+3?")
    assert session.conversation.messages == []


def test_too_many_tool_rounds_fail_the_turn():
    runs = []
    counting = Tool(ToolSpec("count", "", {}), run=lambda: runs.append(1) or "ok")
    call = ToolCall("c", "count", {})
    session = make_session(*[tool_reply(call)] * 3, tools=[counting], max_tool_rounds=2)
    with pytest.raises(ToolLoopLimit):
        chat(session, "hi")
    assert len(session.provider.requests) == 3
    assert len(runs) == 2
    assert session.conversation.messages == []


def test_ctrl_c_while_a_tool_runs_removes_the_turn():
    def interrupted():
        raise KeyboardInterrupt

    slow = Tool(ToolSpec("slow", "", {}), run=interrupted)
    session = make_session(tool_reply(ToolCall("c", "slow", {})), tools=[slow])
    with pytest.raises(KeyboardInterrupt):
        chat(session, "hi")
    assert session.conversation.messages == []
