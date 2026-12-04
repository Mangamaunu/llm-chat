"""Command-line options and the chat loop, with FakeProvider in place of a real API."""
import builtins

import pytest

from llm_chat import cli
from llm_chat.core.error import BadRequest, ServerError
from llm_chat.core.provider import Message, ToolCall, ToolSpec
from llm_chat.core.session import ChatSession
from llm_chat.core.tools import Tool
from llm_chat.core.usage import UsageTracker
from llm_chat.tools import BUILTIN_TOOLS
from fake_provider import FAKE_MODEL, FAKE_PRICING, FakeProvider, Reply, tool_reply


def fake_inputs(monkeypatch, lines: list) -> list[str]:
    """Replace input() with the given lines. An exception in the list is raised
    at that point (e.g. KeyboardInterrupt for Ctrl+C). After the last line: EOF.
    Returns the list of prompts that were shown."""
    inputs = iter(lines)
    prompts: list[str] = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        try:
            item = next(inputs)
        except StopIteration:
            raise EOFError
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(builtins, "input", fake_input)
    return prompts


def factory(provider: FakeProvider):
    """A PROVIDERS entry that returns `provider`, choosing the model like the real factories."""
    def make(model=None):
        return provider, model or FAKE_MODEL
    return make


def use_provider(monkeypatch, provider: FakeProvider, **session_kwargs) -> list[ChatSession]:
    """Make main() use `provider`. Returns the list that receives the session main() builds.

    session_kwargs go to ChatSession; by default retries don't really wait and fake prices are used.
    """
    monkeypatch.setitem(cli.PROVIDERS, "anthropic", factory(provider))
    monkeypatch.setitem(cli.PROVIDERS, "openai", factory(provider))
    session_kwargs.setdefault("sleep", provider.sleeps.append)
    session_kwargs.setdefault("usage", UsageTracker(pricing=FAKE_PRICING))
    sessions = []
    build_session = cli.build_session

    def build(args):
        sessions.append(build_session(args, **session_kwargs))
        return sessions[-1]

    monkeypatch.setattr(cli, "build_session", build)
    return sessions


def run(monkeypatch, provider: FakeProvider, lines: list, argv: list[str] | None = None, **session_kwargs) -> ChatSession:
    """Run main() with `provider` and the given input lines; the input ends with EOF. Returns the session."""
    sessions = use_provider(monkeypatch, provider, **session_kwargs)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    fake_inputs(monkeypatch, lines)
    cli.main(argv or [])
    return sessions[0]


# ---- parse_args ----

def test_defaults():
    args = cli.parse_args([])
    assert (args.provider, args.model, args.max_history_tokens) == ("anthropic", None, None)


def test_all_options():
    args = cli.parse_args(["--provider", "openai", "--model", "llama3.2", "--max-history-tokens", "400"])
    assert (args.provider, args.model, args.max_history_tokens) == ("openai", "llama3.2", 400)


@pytest.mark.parametrize("argv", [
    ["--provider", "gemini"],
    ["--max-history-tokens", "abc"],
    ["--max-history-tokens", "0"],
    ["--max-history-tokens", "-5"],
    ["--max-tool-rounds", "0"],
    ["--max-tool-rounds", "-1"],
    ["--max-tool-rounds", "abc"],
])
def test_invalid_options_exit(argv):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(argv)
    assert exc.value.code == 2


# ---- the chat loop ----

def test_prints_provider_and_model_on_start(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(), [])
    assert capsys.readouterr().out.startswith("[anthropic: fake-model]")


def test_options_are_applied_to_session(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [], ["--model", "m2", "--max-history-tokens", "500"])
    assert session.model == "m2"
    assert session.conversation.max_history_tokens == 500


def test_reply_and_usage_line(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["Hel", "lo"], input_tokens=12, output_tokens=3)), ["hi"])
    out = capsys.readouterr().out
    assert "Hello\n" in out
    assert "[fake-model: 12 in / 3 out, $0.000018]" in out


def test_unpriced_model_shows_na(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(input_tokens=1, output_tokens=1)), ["hi"], ["--model", "unpriced-model"])
    assert "[unpriced-model: 1 in / 1 out, n/a]" in capsys.readouterr().out


def test_empty_lines_are_skipped(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), ["", "   ", "hi"])
    assert len(session.provider.requests) == 1


def test_commands_are_dispatched(monkeypatch):
    session = run(monkeypatch, FakeProvider(), ["/system be brief"])
    assert session.conversation.system == "be brief"
    assert session.provider.requests == []


def test_exit_command_stops_before_remaining_input(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), ["/exit", "hi"])
    assert session.provider.requests == []


def test_llm_error_is_shown_and_loop_continues(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(BadRequest("model not found"), "ok"), ["first", "second"])
    out = capsys.readouterr().out
    assert "[error: model not found]" in out
    assert "ok\n" in out


def test_trim_notice_is_printed(monkeypatch, capsys):
    long = "x" * 4000
    # Each message is ~1004 tokens: 2008 after turn 1, 4016 after turn 2, so turn 2 trims.
    run(monkeypatch, FakeProvider(*[Reply([long])] * 2), ["a" + long, "b" + long], ["--max-history-tokens", "3000"])
    err = capsys.readouterr().err
    assert "[history trimmed: dropped 2 old messages, ~2 008 tokens left]" in err
    assert err.count("[history trimmed") == 1


def test_no_trim_notice_without_limit(monkeypatch, capsys):
    long = "x" * 4000
    run(monkeypatch, FakeProvider(*[Reply([long])] * 3), ["a" + long, "b" + long, "c" + long])
    captured = capsys.readouterr()
    assert "[history trimmed" not in captured.out + captured.err


# ---- startup checks ----

def test_missing_anthropic_key_exits_with_message(monkeypatch, capsys):
    # Uses the real factory: the key check lives in _anthropic_provider().
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "ANTHROPIC_API_KEY" in captured.out + captured.err


def test_openai_provider_does_not_need_anthropic_key(monkeypatch, capsys):
    use_provider(monkeypatch, FakeProvider("ok"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    fake_inputs(monkeypatch, ["hi"])
    cli.main(["--provider", "openai"])
    assert "ok\n" in capsys.readouterr().out


# ---- the loop survives interruptions and unexpected errors ----

def test_ctrl_c_during_reply_keeps_chat_running(monkeypatch, capsys):
    session = run(monkeypatch, FakeProvider(Reply(["Hel"], error=KeyboardInterrupt()), "ok"), ["first", "second"])
    out = capsys.readouterr().out
    assert "[interrupted]" in out
    assert "ok\n" in out
    assert session.conversation.messages == [
        Message.user("second"),
        Message.assistant("ok"),
    ]


def test_ctrl_c_while_waiting_to_retry_keeps_chat_running(monkeypatch, capsys):
    def interrupted_sleep(delay):
        raise KeyboardInterrupt

    run(monkeypatch, FakeProvider(ServerError("down"), "ok"), ["first", "second"],
                  sleep=interrupted_sleep)
    out = capsys.readouterr().out
    assert "[interrupted]" in out
    assert "ok\n" in out


def test_unexpected_error_is_shown_and_loop_continues(monkeypatch, capsys):
    session = run(monkeypatch, FakeProvider(ValueError("bug"), "ok"), ["first", "second"])
    out = capsys.readouterr().out
    assert "[unexpected error: ValueError('bug')]" in out
    assert "ok\n" in out
    assert session.conversation.messages[0] == Message.user("second")


def test_unexpected_error_does_not_repeat_previous_usage_line(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(input_tokens=7, output_tokens=1), ValueError("bug")), ["first", "second"])
    out = capsys.readouterr().out
    assert out.count("[fake-model: 7 in / 1 out") == 1


def test_cost_includes_tokens_of_an_interrupted_reply(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["Hel"], input_tokens=50, error=KeyboardInterrupt())), ["hi", "/cost"])
    out = capsys.readouterr().out
    assert "[interrupted]" in out
    assert "Session cost (1 requests)" in out
    assert "No API requests yet" not in out


def test_interrupt_does_not_repeat_previous_usage_line(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(input_tokens=7, output_tokens=1), Reply(["Hel"], error=KeyboardInterrupt())), ["first", "second"])
    out = capsys.readouterr().out
    assert out.count("[fake-model: 7 in / 1 out") == 1


def test_empty_reply_does_not_repeat_previous_usage_or_trim_lines(monkeypatch, capsys):
    long = "x" * 4000
    # Turn 2 trims; turn 3 is empty and must not print turn 2's lines again.
    run(monkeypatch, FakeProvider(Reply([long]), Reply([long], input_tokens=3000, output_tokens=1004), Reply([])), ["a" + long, "b" + long, "c"], ["--max-history-tokens", "3000"])
    captured = capsys.readouterr()
    assert captured.out.count("[fake-model: 3000 in / 1004 out") == 1
    assert captured.err.count("[history trimmed") == 1


def test_empty_reply_prints_notice(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply([])), ["hi"])
    assert "[empty reply]" in capsys.readouterr().out


def test_empty_chunk_inside_reply_is_not_an_empty_reply(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["Hel", "", "lo"])), ["hi"])
    out = capsys.readouterr().out
    assert "Hello\n" in out
    assert "[empty reply]" not in out


def test_reply_of_only_empty_chunks_prints_notice(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["", ""])), ["hi"])
    assert "[empty reply]" in capsys.readouterr().out


def test_whitespace_chunks_are_printed(monkeypatch, capsys):
    # Models often stream spaces and line breaks as separate chunks.
    run(monkeypatch, FakeProvider(Reply(["Hello", " ", "world", "\n\n", "Bye"])), ["hi"])
    assert "Hello world\n\nBye\n" in capsys.readouterr().out


# ---- --max-tokens and stop-reason notices ----

def test_max_tokens_option_sets_session_limit(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [], ["--max-tokens", "500"])
    assert session.max_tokens == 500


def test_without_max_tokens_option_default_is_kept(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [])
    assert session.max_tokens == 4096


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_invalid_max_tokens_exits(value):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["--max-tokens", value])
    assert exc.value.code == 2


@pytest.mark.parametrize("stop_reason, notice", [
    ("max_tokens", "[reply cut: reached the 300-token limit, use --max-tokens to raise it]"),
    ("context_full", "[reply cut: the model's context window is full, use /reset or --max-history-tokens]"),
    ("refusal", "[the model declined to answer]"),
])
def test_stop_reason_notice(monkeypatch, capsys, stop_reason, notice):
    run(monkeypatch, FakeProvider(Reply(["partial"], stop_reason=stop_reason)), ["hi"], ["--max-tokens", "300"])
    assert notice in capsys.readouterr().err


def test_normal_end_prints_no_notice(monkeypatch, capsys):
    run(monkeypatch, FakeProvider("done"), ["hi"])
    err = capsys.readouterr().err
    assert "[reply cut" not in err
    assert "declined" not in err


def test_empty_reply_cut_at_limit_shows_both_notices(monkeypatch, capsys):
    # A reasoning model can spend the whole limit thinking and return no text.
    run(monkeypatch, FakeProvider(Reply([], stop_reason="max_tokens")), ["hi"])
    captured = capsys.readouterr()
    assert "[empty reply]" in captured.out
    assert "[reply cut: reached the 4096-token limit" in captured.err


def test_cut_notice_is_not_repeated_after_error(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["partial"], stop_reason="max_tokens"), BadRequest("bad")), ["first", "second"])
    assert capsys.readouterr().err.count("[reply cut") == 1


def test_unknown_stop_reason_does_not_crash(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(["ok"], stop_reason="something_new"), "second"), ["first", "again"])
    assert "second\n" in capsys.readouterr().out


# ---- prices file problems (H3) ----

def test_prices_problem_prints_warning_and_chat_works(monkeypatch, capsys, tmp_path):
    from llm_chat.core.usage import PRICING_ENV

    monkeypatch.setenv(PRICING_ENV, str(tmp_path / "nope.toml"))
    # UsageTracker() loads from the (missing) file, like a real ChatSession.
    run(monkeypatch, FakeProvider(Reply(input_tokens=5, output_tokens=1)), ["hi"], usage=UsageTracker())
    captured = capsys.readouterr()
    assert "[warning: could not load prices from" in captured.err
    assert "costs will show n/a]" in captured.err
    assert "[fake-model: 5 in / 1 out, n/a]" in captured.out


def test_no_warning_when_prices_load(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(), [])
    assert "[warning" not in capsys.readouterr().err


def test_python_dash_m_runs_the_cli():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-m", "llm_chat", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "usage: llm-chat" in result.stdout


# ---- provider factories and `python -m llm_chat` ----

def test_anthropic_factory_creates_anthropic_provider(monkeypatch):
    from llm_chat.providers.anthropic_provider import AnthropicProvider

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    provider, _ = cli.PROVIDERS["anthropic"]()
    assert isinstance(provider, AnthropicProvider)


def test_openai_factory_creates_openai_provider():
    from llm_chat.providers.openai_provider import OpenAiProvider

    provider, _ = cli.PROVIDERS["openai"]()
    assert isinstance(provider, OpenAiProvider)


# Set after the modules were imported: the environment is read when the provider is created.

def test_anthropic_model_from_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-env")
    assert cli.PROVIDERS["anthropic"]()[1] == "claude-env"


def test_anthropic_default_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert cli.PROVIDERS["anthropic"]()[1] == cli.ANTHROPIC_DEFAULT_MODEL


def test_openai_settings_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-env")
    provider, model = cli.PROVIDERS["openai"]()
    assert model == "gpt-env"
    assert str(provider._client.base_url) == "https://api.example.com/v1/"
    assert provider._client.api_key == "sk-env"
    assert provider._limit_param == "max_completion_tokens"


def test_openai_defaults_point_at_ollama(monkeypatch):
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    provider, model = cli.PROVIDERS["openai"]()
    assert model == cli.OPENAI_DEFAULT_MODEL
    assert str(provider._client.base_url) == cli.OPENAI_DEFAULT_BASE_URL
    assert provider._limit_param == "max_tokens"


@pytest.mark.parametrize("name, env", [("anthropic", "ANTHROPIC_MODEL"), ("openai", "OPENAI_MODEL")])
def test_model_option_wins_over_environment(monkeypatch, name, env):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv(env, "from-env")
    assert cli.PROVIDERS[name]("from-option")[1] == "from-option"


# ---- retry notice ----

def test_retry_prints_notice_to_stderr(monkeypatch, capsys):
    from llm_chat.core.error import RateLimited

    run(monkeypatch, FakeProvider(RateLimited("slow down"), "ok"), ["hi"], max_retries=3)
    captured = capsys.readouterr()
    assert "[RateLimited, retry 1/3 in" in captured.err
    assert "ok\n" in captured.out


def test_package_main_module_calls_cli(monkeypatch, capsys):
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["llm-chat", "--help"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("llm_chat", run_name="__main__")
    assert exc.value.code == 0
    assert "usage: llm-chat" in capsys.readouterr().out


# ---- multi-line input and line editing (review L4) ----

Q = '"""'


def sent(session: ChatSession) -> list[str]:
    """The user messages the provider received, in order."""
    return [r.messages[-1].text for r in session.provider.requests]


def test_multiline_block_is_sent_as_one_message(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [Q, "line one", "line two", Q])
    assert sent(session) == ["line one\nline two"]


def test_multiline_block_keeps_indentation_and_inner_blank_lines(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [Q, "", "def f():", "    return 1", "", "print(f())", "", Q])
    assert sent(session) == ["def f():\n    return 1\n\nprint(f())"]


def test_text_before_opening_quotes_is_kept(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [f"Explain this code: {Q}", "x = 1", Q])
    assert sent(session) == ["Explain this code:\nx = 1"]


def test_text_before_closing_quotes_is_kept(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [Q, "first", f"last{Q}"])
    assert sent(session) == ["first\nlast"]


def test_continuation_lines_get_their_own_prompt(monkeypatch):
    use_provider(monkeypatch, FakeProvider("ok"))
    prompts = fake_inputs(monkeypatch, [Q, "a", Q])
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cli.main([])
    assert prompts[1:3] == ["... ", "... "]


def test_quotes_closed_on_the_same_line_are_plain_text(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [f"{Q}hi{Q}"])
    assert sent(session) == [f"{Q}hi{Q}"]


def test_quotes_in_the_middle_of_a_line_are_plain_text(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [f"what does {Q} mean in python?"])
    assert sent(session) == [f"what does {Q} mean in python?"]


def test_block_starting_with_slash_is_a_message_not_a_command(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), [Q, "/usr/bin/python crashes, why?", Q])
    assert sent(session) == ["/usr/bin/python crashes, why?"]


def test_command_with_multiline_argument(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [f"/system {Q}", "You are a pirate.", "Answer briefly.", Q])
    assert session.conversation.system == "You are a pirate.\nAnswer briefly."
    assert session.provider.requests == []


def test_empty_block_sends_nothing(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [Q, "", "   ", Q])
    assert session.provider.requests == []


def test_ctrl_c_inside_block_cancels_only_the_block(monkeypatch, capsys):
    session = run(monkeypatch, FakeProvider("ok"), [Q, "half a thought", KeyboardInterrupt(), "next question"])
    assert "[cancelled]" in capsys.readouterr().out
    assert sent(session) == ["next question"]


def test_ctrl_d_inside_block_quits(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [Q, "unfinished"])  # EOF follows
    assert session.provider.requests == []


def test_ctrl_c_at_the_prompt_still_quits(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [KeyboardInterrupt(), "never read"])
    assert session.provider.requests == []


def test_single_line_input_is_still_stripped(monkeypatch):
    session = run(monkeypatch, FakeProvider("ok"), ["   hello   "])
    assert sent(session) == ["hello"]


def test_line_editing_is_enabled(monkeypatch):
    import sys

    monkeypatch.delitem(sys.modules, "readline", raising=False)
    run(monkeypatch, FakeProvider(), [])
    assert "readline" in sys.modules


def test_missing_readline_is_fine(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "readline", None)  # makes `import readline` fail
    cli.enable_line_editing()


# ---- cached tokens in the usage line (review M7) ----

def test_usage_line_without_cache_is_unchanged(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(input_tokens=120, output_tokens=50)), ["hi"])
    out = capsys.readouterr().out
    assert "[fake-model: 120 in / 50 out, $0.000220]" in out
    assert "cache" not in out


def test_usage_line_shows_cache_reads(monkeypatch, capsys):
    # fake-model: input $1, cache read $0.1, output $2 per 1M tokens
    run(monkeypatch, FakeProvider(Reply(input_tokens=120, output_tokens=50, cache_read=15_300)), ["hi"])
    assert "[fake-model: 120 in + 15 300 cached / 50 out, $0.001750]" in capsys.readouterr().out


def test_usage_line_shows_cache_writes(monkeypatch, capsys):
    # cache write $1.25 per 1M tokens
    run(monkeypatch, FakeProvider(Reply(input_tokens=120, output_tokens=50, cache_write=900)), ["hi"])
    assert "[fake-model: 120 in + 900 cache write / 50 out, $0.001345]" in capsys.readouterr().out


def test_usage_line_shows_cache_reads_and_writes(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(Reply(input_tokens=120, output_tokens=50, cache_read=15_300, cache_write=900)), ["hi"])
    assert "[fake-model: 120 in + 15 300 cached + 900 cache write / 50 out, $0.002875]" in capsys.readouterr().out


def test_usage_line_shows_cache_tokens_for_unpriced_model(monkeypatch, capsys):
    # Token counts are known even when the price isn't.
    run(monkeypatch, FakeProvider(Reply(input_tokens=120, output_tokens=50, cache_read=15_300)), ["hi"], ["--model", "unpriced-model"])
    assert "[unpriced-model: 120 in + 15 300 cached / 50 out, n/a]" in capsys.readouterr().out


# ---- TTFT, speed and total time ----

def fake_clock(monkeypatch, *values: float) -> None:
    """Make time.perf_counter() return `values` one by one."""
    times = iter(values)
    monkeypatch.setattr(cli.time, "perf_counter", lambda: next(times))


def test_prints_ttft_speed_and_total(monkeypatch, capsys):
    # perf_counter() is called three times: start, first text, end.
    fake_clock(monkeypatch, 10.0, 10.5, 12.5)
    run(monkeypatch, FakeProvider(Reply(["Hello"], output_tokens=100)), ["hi"])
    assert "[TTFT 0.50s, 50 tok/s, total 2.50s]" in capsys.readouterr().err


def test_no_timing_line_without_text(monkeypatch, capsys):
    fake_clock(monkeypatch, 10.0, 12.5)  # only start and end: no first text
    run(monkeypatch, FakeProvider(Reply([""])), ["hi"])
    assert "[TTFT" not in capsys.readouterr().err


def test_speed_is_na_when_reply_ends_with_first_text(monkeypatch, capsys):
    # The whole reply arrived at once: no time between first text and end.
    fake_clock(monkeypatch, 10.0, 10.5, 10.5)
    run(monkeypatch, FakeProvider(Reply(["Hello"], output_tokens=100)), ["hi"])
    assert "[TTFT 0.50s, n/a, total 0.50s]" in capsys.readouterr().err


# ---- --temperature ----

def test_temperature_default_is_none():
    assert cli.parse_args([]).temperature is None


@pytest.mark.parametrize("value", ["0", "0.7", "2"])
def test_temperature_accepted_for_openai(value):
    args = cli.parse_args(["--provider", "openai", "--temperature", value])
    assert args.temperature == float(value)


@pytest.mark.parametrize("value", ["-0.1", "2.1", "abc", "nan"])
def test_temperature_out_of_range_exits(value):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["--provider", "openai", "--temperature", value])
    assert exc.value.code == 2


def test_temperature_rejected_for_anthropic(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.parse_args(["--temperature", "0.5"])
    assert exc.value.code == 2
    assert "not supported by --provider anthropic" in capsys.readouterr().err


def test_temperature_option_sets_session_temperature(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [], ["--provider", "openai", "--temperature", "0"])
    assert session.temperature == 0.0   # 0 is a real value, not "unset"


def test_without_temperature_option_session_temperature_is_none(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [], ["--provider", "openai"])
    assert session.temperature is None


# ---- tool turns ----

ADD = Tool(ToolSpec("add", "Add two numbers", {"type": "object"}), run=lambda a, b: a + b)


def test_tool_call_is_shown_and_each_request_gets_a_usage_line(monkeypatch, capsys):
    provider = FakeProvider(
        tool_reply(ToolCall("c1", "add", {"a": 2, "b": 3}), chunks=["Adding."], input_tokens=10, output_tokens=5),
        Reply(["It is 5."], input_tokens=30, output_tokens=2),
    )
    run(monkeypatch, provider, ["2+3?"], tools=[ADD])
    captured = capsys.readouterr()
    assert 'Adding.\nIt is 5.\n' in captured.out
    assert '[tool: add({"a": 2, "b": 3})]' in captured.err
    assert "[fake-model: 10 in / 5 out" in captured.out
    assert "[fake-model: 30 in / 2 out" in captured.out


def test_failing_tool_is_shown(monkeypatch, capsys):
    provider = FakeProvider(tool_reply(ToolCall("c1", "nope", {})), "sorry")
    run(monkeypatch, provider, ["hi"], tools=[ADD])
    assert "[tool error: unknown tool 'nope']" in capsys.readouterr().err


def test_tool_loop_limit_is_shown_as_an_error(monkeypatch, capsys):
    call = ToolCall("c1", "add", {"a": 1, "b": 1})
    run(monkeypatch, FakeProvider(*[tool_reply(call)] * 2, "ok"), ["hi", "again"], tools=[ADD], max_tool_rounds=1)
    out = capsys.readouterr().out
    assert "[error: the model was still calling tools after 1 rounds]" in out
    assert "ok\n" in out


# ---- built-in tools ----

def test_tool_options_default():
    args = cli.parse_args([])
    assert (args.no_tools, args.max_tool_rounds) == (False, 10)


def test_session_gets_the_builtin_tools(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [])
    assert set(session.tools) == {"get_current_time", "calculate"}
    assert tuple(session.tools.values()) == BUILTIN_TOOLS


def test_tools_are_sent_to_the_model(monkeypatch):
    provider = FakeProvider("hi")
    run(monkeypatch, provider, ["hello"])
    assert [t.name for t in provider.requests[0].tools] == ["get_current_time", "calculate"]


def test_no_tools_option(monkeypatch):
    provider = FakeProvider("hi")
    session = run(monkeypatch, provider, ["hello"], ["--no-tools"])
    assert session.tools == {}
    assert provider.requests[0].tools == ()


def test_max_tool_rounds_option(monkeypatch):
    session = run(monkeypatch, FakeProvider(), [], ["--max-tool-rounds", "3"])
    assert session.max_tool_rounds == 3


def test_calculate_runs_in_a_turn(monkeypatch, capsys):
    provider = FakeProvider(tool_reply(ToolCall("c1", "calculate", {"expression": "1234.5 * 678 / 9"})), "92999")
    run(monkeypatch, provider, ["how much?"])
    assert provider.requests[1].messages[-1].tool_results[0].content == "92999"
    assert '[tool: calculate({"expression": "1234.5 * 678 / 9"})]' in capsys.readouterr().err


def test_hint_when_the_model_does_not_support_tools(monkeypatch, capsys):
    error = BadRequest("registry.ollama.ai/library/llama3:8b does not support tools")
    run(monkeypatch, FakeProvider(error), ["hi"], ["--provider", "openai"])
    out = capsys.readouterr().out
    assert "does not support tools]" in out
    assert "start with --no-tools" in out


def test_no_hint_for_other_errors(monkeypatch, capsys):
    run(monkeypatch, FakeProvider(BadRequest("model not found")), ["hi"])
    assert "--no-tools" not in capsys.readouterr().out


def test_no_hint_when_tools_are_off(monkeypatch, capsys):
    error = BadRequest("llama3:8b does not support tools")
    run(monkeypatch, FakeProvider(error), ["hi"], ["--provider", "openai", "--no-tools"])
    assert "start with --no-tools" not in capsys.readouterr().out
