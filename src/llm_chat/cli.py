import argparse
import functools
import json
import os
import sys
import time

from .commands import Context, dispatch
from .core.conversation import Conversation
from .core.error import LLMError
from .core.provider import Provider, TextDelta, ToolCall, ToolResult
from .core.retry import describe
from .core.session import ChatSession
from .core.usage import RequestUsage
from .tools import BUILTIN_TOOLS


ANTHROPIC_DEFAULT_MODEL = "claude-opus-5-5"
# Defaults point at a local Ollama server, which serves an OpenAI-compatible API.
OPENAI_DEFAULT_BASE_URL = "http://localhost:11434/v1/"
OPENAI_DEFAULT_API_KEY = "ollama"  # Ollama ignores the key, but the OpenAI SDK requires one
OPENAI_DEFAULT_MODEL = "llama3.2"


def _anthropic_provider(model: str | None = None) -> tuple[Provider, str]:
    from .providers.anthropic_provider import AnthropicProvider

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[error: No ANTHROPIC_API_KEY found]", file=sys.stderr)
        sys.exit(1)

    model = model or os.environ.get("ANTHROPIC_MODEL", ANTHROPIC_DEFAULT_MODEL)
    return AnthropicProvider(api_key=api_key), model


def _openai_provider(model: str | None = None) -> tuple[Provider, str]:
    from .providers.openai_provider import OpenAiProvider

    provider = OpenAiProvider(
        base_url=os.environ.get("OPENAI_BASE_URL", OPENAI_DEFAULT_BASE_URL),
        api_key=os.environ.get("OPENAI_API_KEY", OPENAI_DEFAULT_API_KEY),
    )
    return provider, model or os.environ.get("OPENAI_MODEL", OPENAI_DEFAULT_MODEL)


# --provider value -> function that creates that provider and picks the model (it gets --model or None)
PROVIDERS = {
    "anthropic": _anthropic_provider,
    "openai": _openai_provider,
}


_STOP_REASONS = {
    "max_tokens":   lambda x: f"[reply cut: reached the {x}-token limit, use --max-tokens to raise it]",
    "context_full": lambda _: "[reply cut: the model's context window is full, use /reset or --max-history-tokens]",
    "refusal":      lambda _: "[the model declined to answer]",
}


BLOCK = '"""'


def enable_line_editing() -> None:
    """Arrow keys, line editing and input history for input().

    Importing readline is all it takes. It isn't available on Windows; input()
    still works there, just without editing.
    """
    try:
        import readline  # noqa: F401
    except ImportError:
        pass


def _print_retry(max_retries: int, attempt: int, delay: float, exc: Exception) -> None:
    """Retry notice on stderr. build_session() binds max_retries, so ChatSession calls it with (attempt, delay, exc)."""
    print(f"[{describe(exc)}, retry {attempt}/{max_retries} in {delay:.1f}s]", file=sys.stderr, flush=True)


def read_input(prompt: str) -> tuple[str, bool]:
    """Read one message or command. Returns (text, is_command).

    A line that ends with an unclosed \"\"\" starts a multi-line block, which ends at
    the next line ending with \"\"\". Text before the opening quotes is kept, so
    `/system \"\"\"` sets a multi-line system prompt. A block without such a prefix
    is always a message, even if it starts with "/" (a file path, for example).

    EOFError and KeyboardInterrupt from the first line are passed to the caller;
    Ctrl+C inside a block only cancels the block.
    """
    line = input(prompt).strip()
    if not (line.endswith(BLOCK) and line.count(BLOCK) % 2 == 1):
        return line, line.startswith("/")

    head = line[: -len(BLOCK)].strip()
    lines = []
    try:
        while True:
            part = input("... ")
            if part.rstrip().endswith(BLOCK):
                last = part.rstrip()[: -len(BLOCK)]
                if last.strip():
                    lines.append(last)
                break
            lines.append(part)
    except KeyboardInterrupt:
        print("\n[cancelled]")
        return "", False

    # Keep indentation inside the block (code); drop blank lines around it.
    body = "\n".join(lines).strip("\n")
    if not body.strip():
        body = ""
    text = f"{head}\n{body}" if head and body else head or body
    return text, head.startswith("/")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="llm-chat", description="Chat with an LLM in the terminal.")
    parser.add_argument("--provider", choices=PROVIDERS, default="anthropic", help="which API to use (default: %(default)s)")
    parser.add_argument("--model", help="model to use instead of the provider's default")
    parser.add_argument("--max-tokens", type=int, metavar="N", help="maximum length of a reply in tokens (default: 4096)")
    parser.add_argument("--max-history-tokens", type=int, default=None, metavar="N", help="trim old messages when history exceeds N tokens")
    parser.add_argument("--temperature", type=float, metavar="T", help="sampling temperature, 0-2 (openai provider only; current Claude models reject it)")
    parser.add_argument("--no-tools", action="store_true", help="don't give the model tools (for models without tool support)")
    parser.add_argument("--max-tool-rounds", type=int, default=10, metavar="N", help="most tool rounds in one reply (default: %(default)s)")

    args = parser.parse_args(argv)

    if args.max_tokens is not None and args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")

    if args.max_history_tokens is not None and args.max_history_tokens <= 0:
        parser.error("--max-history-tokens must be positive")

    if args.temperature is not None:
        if not 0 <= args.temperature <= 2:
            parser.error("--temperature must be between 0 and 2")
        if args.provider == "anthropic":
            parser.error("--temperature is not supported by --provider anthropic (current Claude models reject sampling parameters)")

    if args.max_tool_rounds <= 0:
        parser.error("--max-tool-rounds must be positive")

    return args


def build_session(args: argparse.Namespace, **kwargs) -> ChatSession:
    """The session for the parsed options. kwargs go to ChatSession and take precedence over the options."""
    provider, model = PROVIDERS[args.provider](args.model)
    options = {
        "conversation": Conversation(max_history_tokens=args.max_history_tokens),
        "temperature": args.temperature,
        "tools": () if args.no_tools else BUILTIN_TOOLS,
        "max_tool_rounds": args.max_tool_rounds,
    }
    if args.max_tokens:
        options["max_tokens"] = args.max_tokens
    session = ChatSession(provider, model, **(options | kwargs))
    if session.on_retry is None:
        session.on_retry = functools.partial(_print_retry, session.max_retries)
    return session


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    session = build_session(args)

    if session.usage.pricing_error:
        print(f"[warning: {session.usage.pricing_error}; costs will show n/a]", file=sys.stderr)

    enable_line_editing()
    ctx = Context(session=session)
    print(f"[{args.provider}: {session.model}]")

    while True:
        try:
            line, is_command = read_input("How can I help you today?\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if is_command:
            if not dispatch(ctx, line):
                break
        else:
            run_turn(session, line)


def run_turn(session: ChatSession, line: str) -> None:
    """Send one message, print the reply as it arrives, then the usage and any notices."""
    try:
        start = time.perf_counter()
        first = None
        got_text = False
        line_open = False
        for event in session.send(line):
            match event:
                case TextDelta(text=text):
                    if text.strip():
                        got_text = True
                        if first is None:
                            first = time.perf_counter()   # first visible text
                    print(text, end="", flush=True)
                    line_open = not text.endswith("\n")
                case ToolCall(name=name, arguments=arguments, raw_arguments=raw):
                    if line_open:
                        print()
                        line_open = False
                    shown = raw if raw is not None else json.dumps(arguments, ensure_ascii=False)
                    print(f"[tool: {name}({shown})]", file=sys.stderr, flush=True)
                case ToolResult(is_error=True, content=content):
                    print(f"[tool error: {content}]", file=sys.stderr, flush=True)
        end = time.perf_counter()

    except LLMError as ex:
        print(f"\n[error: {ex}]")
        if session.tools and "does not support tools" in str(ex):
            print("[this model can't use tools: start with --no-tools, or pick a model that supports them, such as qwen3:8b]")
        return
    except KeyboardInterrupt:
        print("\n[interrupted]")
        return
    except Exception as ex:
        print(f"\n[unexpected error: {ex!r}]")
        return

    if not got_text:
        print("[empty reply]", end="")

    print()
    for u in session.turn_usage:
        print(_usage_line(session, u))

    output_tokens = sum(u.output_tokens for u in session.turn_usage)
    if first is not None and session.turn_usage:
        generation = end - first
        speed = f"{output_tokens / generation:.0f} tok/s" if generation > 0 else "n/a"
        print(f"[TTFT {first - start:.2f}s, {speed}, total {end - start:.2f}s]", file=sys.stderr)

    formatter = _STOP_REASONS.get(session.last_stop_reason)
    if formatter:
        print(formatter(session.max_tokens), file=sys.stderr, flush=True)

    if session.last_trimmed:
        tokens = f"{session.conversation.history_tokens:,}".replace(",", " ")
        print(f"[history trimmed: dropped {session.last_trimmed} old messages, ~{tokens} tokens left]",
              file=sys.stderr, flush=True)


def _usage_line(session: ChatSession, u: RequestUsage) -> str:
    priced = session.usage.cost_of(u)
    cost = f"${priced[0]:.6f}" if priced else "n/a"
    tokens = f"{u.input_tokens} in"
    if u.cache_read_input_tokens:
        tokens += f" + {u.cache_read_input_tokens:,} cached".replace(",", " ")
    if u.cache_creation_input_tokens:
        tokens += f" + {u.cache_creation_input_tokens:,} cache write".replace(",", " ")
    return f"[{u.model}: {tokens} / {u.output_tokens} out, {cost}]"
