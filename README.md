# llm-chat

A terminal chat app for large language models. It streams replies as they are
generated, keeps the conversation history, lets the model call tools (a clock
and a calculator), retries temporary API errors, trims old messages when the
history gets too long, and shows token usage and cost.

```
$ llm-chat --provider openai
[openai: llama3.2]
How can I help you today?
What is TCP in one sentence?
TCP is a protocol that delivers data between programs reliably and in order.
[llama3.2: 34 in / 17 out, $0.000000]
```

## Supported APIs

| `--provider` | SDK | Works with |
|---|---|---|
| `anthropic` (default) | [`anthropic`](https://github.com/anthropics/anthropic-sdk-python) Python SDK | Claude models through the Anthropic API |
| `openai` | [`openai`](https://github.com/openai/openai-python) Python SDK | The OpenAI API, or any OpenAI-compatible server. By default it connects to a local [Ollama](https://ollama.com) server |

Both APIs share the same chat loop, retries, history trimming, tool loop and cost
tracking (see [How it works](#how-it-works)).

## Requirements

- Python 3.12 or newer
- For `--provider anthropic`: an Anthropic API key
- For `--provider openai`: either Ollama running locally (free) or an OpenAI API key

## Installation

```bash
git clone <repo-url> llm-chat
cd llm-chat
python3 -m venv .venv
source .venv/bin/activate
pip install -e .            # or: pip install -e ".[dev]" to also get the test tools
```

This installs the `llm-chat` command into the virtual environment. Editable
mode (`-e`) is for working on the code; to just use the app, a normal install
works too, for example `pipx install .` puts `llm-chat` on your PATH in its own
environment. `python -m llm_chat` starts the app as well.

## Configuration

Settings are read from environment variables. The app does not load a `.env`
file, so export them in your shell.

| Variable | Default | Used by |
|---|---|---|
| `ANTHROPIC_API_KEY` | none (required) | `anthropic` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | `anthropic` |
| `OPENAI_BASE_URL` | `http://localhost:11434/v1/` (Ollama) | `openai` |
| `OPENAI_API_KEY` | `ollama` (Ollama ignores it) | `openai` |
| `OPENAI_MODEL` | `llama3.2` | `openai` |
| `LLM_CHAT_PRICING` | the bundled `pricing.toml` | both: path to your own prices file |

`--model` on the command line takes precedence over `ANTHROPIC_MODEL` and `OPENAI_MODEL`.

## Running

### Claude (Anthropic API)

```bash
export ANTHROPIC_API_KEY=sk-ant-...
llm-chat
llm-chat --model claude-sonnet-5-5
```

### Local model with Ollama (free)

```bash
# once: install Ollama from https://ollama.com, then download a model
ollama pull llama3.2

ollama serve                # skip if the Ollama app is already running
llm-chat --provider openai
llm-chat --provider openai --model qwen3:8b
```

The model needs tool support, because the app gives it [tools](#tools) by
default. `llama3.2` and `qwen3:8b` support them; models that don't, such as
`llama3:8b`, need `--no-tools`:

```bash
llm-chat --provider openai --model llama3:8b --no-tools
```

### OpenAI API

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export OPENAI_API_KEY=sk-...
llm-chat --provider openai --model gpt-5.4-mini
```

### Command-line options

| Option | Description |
|---|---|
| `--provider {anthropic,openai}` | Which API to use (default: `anthropic`) |
| `--model MODEL` | Model to use instead of the provider's default |
| `--max-tokens N` | Maximum length of a reply in tokens (default: 4096) |
| `--max-history-tokens N` | Trim old messages when the history exceeds N tokens (default: no limit) |
| `--temperature T` | Sampling temperature from 0 to 2 (default: the server's own). `openai` provider only, see [Temperature](#temperature) |
| `--no-tools` | Don't give the model tools, for models without tool support. See [Tools](#tools) |
| `--max-tool-rounds N` | Most times one reply may send tool results back to the model (default: 10) |
| `-h`, `--help` | Show help |

## Chat commands

Type these instead of a message:

| Command | Description |
|---|---|
| `/help` | Show available commands |
| `/system` | Show the current system prompt |
| `/system <text>` | Set the system prompt |
| `/system off` | Remove the system prompt |
| `/model` | Show the current model |
| `/model <name>` | Switch model for the next requests |
| `/temperature` | Show the current temperature |
| `/temperature <0-2>` | Set the temperature for the next requests (`openai` provider only) |
| `/temperature off` | Go back to the server's default temperature |
| `/reset` | Clear the conversation history (the system prompt is kept) |
| `/cost` | Show token usage and cost for this session, per model |
| `/tools` | Show the tools the model can use |
| `/exit`, `/quit`, `/q` | Quit (Ctrl+D also works) |

## Typing messages

Arrow keys move the cursor, and up/down go through earlier inputs
(this uses Python's `readline`; on Windows plain input is used).

To send several lines at once, for example code, type `"""` on its own line,
then the text, then `"""` again:

```
How can I help you today?
"""
... def add(a, b):
...     return a + b
... Why is this slow?
... """
```

- Indentation and blank lines inside the block are kept.
- Text before the opening `"""` is kept too: `Explain this: """` starts the
  message with "Explain this:". The same works for commands:
  `/system """` sets a multi-line system prompt.
- A block is always sent as a message, even if its first line starts with `/`.
- Ctrl+C inside a block cancels it; Ctrl+C at the normal prompt quits.

## How it works

### Streaming and history

Reply text is printed as it arrives. Each finished turn (your message and the
reply) is added to the history and sent with the next request. If a request
fails, your unanswered message is removed so the history stays valid. If you
press Ctrl+C during a reply, the reply is dropped (`[interrupted]`) and the chat
goes on. A reply with no text is not saved, and the app prints `[empty reply]`.

### Tools

The model gets two tools and decides itself when to call them:

| Tool | What it does |
|---|---|
| `get_current_time(timezone)` | The current date and time in an IANA time zone such as `Europe/Moscow`, `Asia/Tokyo` or `UTC` (case doesn't matter), for example `2026-12-04T15:30:00+03:00 (Friday, MSK)` |
| `calculate(expression)` | Evaluates an arithmetic expression exactly: `+ - * / // % **`, parentheses, `sqrt(x)`, `abs(x)`, `round(x, n)`, `pi` and `e` |

```
What time is it in Tokyo?
[tool: get_current_time({"timezone": "Asia/Tokyo"})]
It's 21:30 on Friday in Tokyo.
```

A reply with tool calls takes several requests, and each gets its own usage line.

When the model calls a tool, the app runs it, sends the result back and asks the
model again, until it answers without calling a tool. One reply may send tool
results back at most 10 times (`--max-tool-rounds N`); after that the reply
fails with `[error: the model was still calling tools after 10 rounds]` and is
removed from the history.

- A tool that fails, an unknown tool name or wrong arguments don't stop the
  reply: the error goes back to the model as the tool's result, so it can try
  again. For example, `2^10` gets "use ** instead", and the model usually
  corrects itself.
- Each call is shown on stderr, for example `[tool: calculate({"expression": "2**10"})]`,
  and a failed one as `[tool error: ...]`.
- Each request of the reply gets its own usage line, and each is counted in `/cost`.
- History trimming drops whole turns, so a tool call is never separated from its result.
- `/tools` lists the tools the model has.

**Models without tool support.** Ollama rejects a request with tools for such a
model (for example `llama3:8b`); the app then suggests starting with
`--no-tools`, which turns the tools off.

**The calculator is safe to give to a model.** It never uses `eval`: the
expression is parsed with `ast` and evaluated by the app's own code, which
allows only numbers, the operators, the three functions and the two constants
above. Anything else, such as names, attributes (`().__class__`) or
`__import__("os")`, is refused. Work is limited too: input over 200 characters
is refused before parsing, and results over 1000 digits (`9**9**9**9`,
`round(5, -10**9)`) are refused before they are computed.

The time zone database comes with macOS and Linux; on Windows the app installs
the `tzdata` package for it.

To add a tool, write a `Tool` (`core/tools.py`): a `ToolSpec` (name,
description, JSON Schema of the arguments) and a Python function that gets the
arguments as keyword arguments. Put it in `tools/` and add it to `BUILTIN_TOOLS`
in `tools/__init__.py`.

### Reply length

Replies are limited to 4096 tokens; change this with `--max-tokens N`. With
reasoning models the limit also covers the model's reasoning, so a low limit
can leave no room for the answer itself.

When the model stops early, the app says why (on stderr):

| Notice | Meaning |
|---|---|
| `[reply cut: reached the N-token limit, use --max-tokens to raise it]` | The reply hit the limit. The partial reply stays in the history, so you can ask the model to continue. |
| `[reply cut: the model's context window is full, use /reset or --max-history-tokens]` | The conversation is too long for the model. |
| `[the model declined to answer]` | The model refused, or the provider's content filter stopped the reply. |

The OpenAI API calls the limit `max_completion_tokens`, while Ollama expects
the older `max_tokens`. The app sends `max_tokens` when `OPENAI_BASE_URL`
points at `localhost`, `127.0.0.1` or `::1`, and `max_completion_tokens` everywhere else.

### Temperature

Temperature controls how random the replies are: `0` almost always picks the
most likely next token, so the same question gets nearly the same answer, and
higher values give more varied answers (see the [experiment](#temperature-1)).

```bash
llm-chat --provider openai --temperature 0     # consistent answers
llm-chat --provider openai --temperature 1.2   # more varied answers
```

Without `--temperature` the app sends no temperature at all, so the server's
default applies (usually 0.8 for Ollama, 1 for OpenAI). `/temperature` changes it
during a chat.

It only works with `--provider openai`. Current Claude models, including the
default `claude-opus-5-5`, reject sampling parameters with an error, so
`--temperature` with `--provider anthropic` stops at startup, and `/temperature`
refuses to set a value there.

### Retries

Temporary errors are retried up to 5 times with exponential backoff and jitter
(1 s base, 30 s maximum). If the server sends a `retry-after` header, the app
waits at least that long. Each retry is reported on stderr, for example
`[RateLimited, retry 1/5 in 2.3s]`.

| Retried | Not retried |
|---|---|
| Rate limits (429), overloaded (529), server errors (5xx), connection failures | Invalid requests, authentication errors, unknown models, exhausted OpenAI quota |

A reply that breaks after text was already shown is not retried, because that
would print the text twice.

Each SDK's errors are mapped to the app's own error types in `core/error.py`,
so the retry logic doesn't depend on either SDK.

### History trimming

With `--max-history-tokens N`, the app checks the history size after each turn.
It takes the size from the token counts the API reports, so it costs nothing extra.
When the size is over N, the oldest turns are dropped until it is under N × 0.5.
Two limits mean trimming happens every few turns rather than on every turn.

- The system prompt is never removed; it is stored separately from the messages.
- The newest turn is always kept, even if it alone is larger than N.
- Messages are dropped in user/assistant pairs, as both APIs expect.

After trimming, the app prints a message such as
`[history trimmed: dropped 6 old messages, ~9 800 tokens left]` to stderr.

The API only reports the size of the whole prompt, not of each message. To know
how much a dropped message frees up, the app works out how many tokens per
character this conversation uses (the real total divided by the number of
characters) and applies that to the message. This works for any language:
Russian text, for example, has two to three times more tokens per character
than English.

With Ollama, keep N below the model's context window (`num_ctx`): Ollama
silently cuts longer prompts itself.

### Usage and cost

After each reply the app prints the input and output tokens and the cost, for example
`[claude-opus-5-5: 1204 in / 310 out, $0.011016]`. `/cost` shows session totals,
including prompt-cache reads and writes and the money saved by caching.

`/cost` also counts requests that didn't finish (an error, a retry, or Ctrl+C
during a reply), as far as the API had reported their tokens. Anthropic reports
the input tokens when the reply starts, so they are counted; the output tokens
are reported only at the end, so the text generated before Ctrl+C is not.
OpenAI and Ollama report all counts only at the end, so an interrupted request
there is not counted at all.

### Prompt caching

Each request sends the whole conversation again. To avoid paying the full price
for it every turn, requests to Claude ask Anthropic to cache the prompt
(`cache_control`): the part that was already sent in the last 5 minutes is read
from the cache at about a tenth of the input price, and only the new part is
charged in full. Writing to the cache costs 1.25× the input price once. OpenAI
caches long prompts automatically, so nothing is needed there.

When part of the prompt came from the cache, the usage line says so:

```
[claude-opus-5-5: 120 in + 15 300 cached / 310 out, $0.009740]
```

- `in` is the new, uncached part of the prompt, at the full price.
- `cached` was read from the cache, at the cache-read price.
- `cache write` (when shown) was written to the cache for the next turns.

Short prompts are not cached; each model has a minimum length. The cache only
helps while the beginning of the prompt stays the same, so these start a new
cache on the next request: changing the system prompt (`/system`), switching
model (`/model`), `/reset`, and history trimming (`--max-history-tokens`), which
removes the oldest messages. A pause of more than 5 minutes also ends the cache.

Prices come from [`src/llm_chat/pricing.toml`](src/llm_chat/pricing.toml) in
USD per 1M tokens; the file is installed together with the app. It also supports
a higher price tier for long prompts. Models that aren't listed show `n/a`;
local Ollama models are listed at $0.

Prices change. To use your own prices without editing the installed file,
point `LLM_CHAT_PRICING` at a copy:

```bash
cp src/llm_chat/pricing.toml ~/my-prices.toml   # then edit it
export LLM_CHAT_PRICING=~/my-prices.toml
```

If the file is missing or broken, the app prints a warning at startup and keeps
working; costs then show `n/a`.

## Project structure

```
src/llm_chat/
  cli.py                  command-line options and the chat loop
  commands.py             /commands
  __main__.py             lets `python -m llm_chat` start the app
  pricing.toml            model prices
  core/                   provider-independent logic
    provider.py           the Provider interface: ChatRequest, Message, and the events
                          TextDelta, ToolCall, Usage, Stop
    session.py            ChatSession: turns, retries, usage bookkeeping, the tool loop
    conversation.py       Conversation: system prompt, history, history trimming
    tools.py              Tool and running tool calls
    error.py              SDK-independent error types
    retry.py              retry decisions and backoff delays
    usage.py              token usage, loading prices, cost calculation
  tools/                  the tools the CLI gives the model
    calculator.py         calculate: arithmetic without eval
    clock.py              get_current_time
  providers/              one Provider per API SDK
    anthropic_provider.py Anthropic SDK
    openai_provider.py    OpenAI SDK (also Ollama)
tests/                    unit tests (no network)
.github/workflows/        CI: runs the tests on every push
```

The session and the provider are joined by composition, not inheritance. A
provider sends one request and turns the API's stream into events:

| Event | Meaning |
|---|---|
| `TextDelta(text)` | a piece of the reply |
| `ToolCall(id, name, arguments)` | the model asks to run a tool; sent once its arguments are complete |
| `Usage(...)` | token counts; a field left `None` isn't reported by this event |
| `Stop(reason)` | why the model stopped: `end_turn`, `tool_use`, `max_tokens`, `context_full` or `refusal` |

It knows nothing about the history, retries, costs or tools being run: that is
`ChatSession`'s job, which works the same with every provider.

`core/` doesn't know which tools exist either: it runs any `Tool` it is given.
Only `cli.py` chooses the tools, from `tools/`.

`core/` doesn't import anything from `providers/` or `cli.py`, so the chat logic
can be reused without the terminal or a particular SDK. It prints nothing and
reads no environment variables: `cli.py` reads the settings, creates the
provider and the `ChatSession`, and sets `session.on_retry` to print the retry notices.

### Adding another API

1. Write a class with `supports_temperature` and a `stream(request)` method
   (the `Provider` protocol in `core/provider.py`). It sends `request.system`,
   `request.messages` and `request.tools` and yields the events above. Take the
   API key and other connection settings as constructor arguments; the model and
   the reply limit come in each `ChatRequest`. Each `Message` holds its content
   as blocks in order (`TextBlock`, `ToolCall`, `ToolResult`); convert them one by
   one into the API's format.
2. Convert the SDK's errors to the types in `core/error.py`. The retry logic
   decides what to retry from those types.
3. Put it in `providers/`. In `cli.py`, add a factory that reads the
   environment variables and returns the provider and the model (it gets the
   `--model` value or `None`), and register it in `PROVIDERS`.
4. Add the SDK to `dependencies` in `pyproject.toml`, with an upper bound on
   the major version.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest
python -m pytest --cov=llm_chat --cov-report=term-missing   # with coverage
```

The tests use `FakeProvider` (`tests/fake_provider.py`), a `Provider` that plays
back scripted replies, tool calls and errors, so no API key or network is
needed; `make_session()` puts a `ChatSession` on it. A reply can deliver its
token counts before the text (like Anthropic) or after it (like OpenAI,
`usage_at_end=True`). Retries don't really wait: the delays are recorded in
`session.provider.sleeps`. It counts tokens like a real API, about
`chars_per_token` characters per token (4 by default; 1.5 imitates Russian
text). The trimming rules are tested on `Conversation` directly
(`tests/test_conversation.py`), without a session. The tools are tested on
their own: `tests/test_calculator.py` includes the attacks and the inputs that
would hang a naive calculator, and `tests/test_clock.py` uses a fixed clock. The real providers are tested
with a stub in place of the SDK (`tests/test_provider_streaming.py`).

GitHub Actions runs the tests on every push and pull request, on Python 3.12
and 3.13 (`.github/workflows/tests.yml`). It installs the package without `-e`
and fails if coverage drops below 95%. To run the same check locally:

```bash
pip install ".[dev]"
python -m pytest -o pythonpath= --cov=llm_chat --cov-fail-under=95
```

## Experiments

### Temperature

Model: `llama3.2` (local), prompt: `Write one sentence about a cat`. Five
attempts for each temperature. After each attempt, `/reset` cleared the
history, so every attempt started with a clean context.

**Temperature 0.0**

1. The sleek black cat with bright green eyes sat serenely on the windowsill, watching the world go by with an air of quiet contentment.
2. The sleek black cat with bright green eyes sat serenely on the windowsill, watching the world go by with an air of quiet contentment.
3. The sleek black cat with bright green eyes sat serenely on the windowsill, watching the world go by with an air of quiet contentment.
4. The sleek black cat with bright green eyes sat serenely on the windowsill, watching the world go by with an air of quiet contentment.
5. The sleek black cat with bright green eyes sat serenely on the windowsill, watching the world go by with an air of quiet contentment.

**Temperature 1.0**

1. The cat curled up on the windowsill, its eyes gazing lazily at the birds outside as the morning sunlight danced across its soft fur.
2. The sleek black cat with vibrant green eyes sat serenely on the windowsill, watching the world outside with a tranquil intensity.
3. The adorable little grey cat curled up in the sunbeam, purring contentedly as it chased the occasional fly with a quick flick of its tail.
4. The sleek and agile feline padded silently across the soft cushion, her bright green eyes gleaming with instinctive curiosity.
5. The sleek black cat with piercing green eyes sat lazily on the windowsill, watching the birds outside with an air of casual elegance.

**Conclusion.** With a low temperature, the model is more consistent: it tends
to respond with the most probable tokens. With a high temperature, the model is
more creative: it uses less probable tokens more often.

### TTFT, TPS and cost

Prompt: `Explain how TCP establishes a connection, in 5 short paragraphs`,
`--max-tokens 1024`. One warm-up run, then 5 runs with `/reset` before each, so
every run started with a clean context. The table shows the median of the 5 runs.

| Model | TTFT | Speed | Total | Tokens in / out | Cost |
|---|---|---|---|-----------------|---|
| `claude-haiku-5-5` | 0.84 s | 213 tok/s | 3.47 s | 32 / 561        | $0.000284 |
| `claude-opus-5-5` | 1.85 s | 118 tok/s | 8.85 s | 32 / 814        | $0.016408 |
| `llama3:8b` (local) | 0.06 s | 89 tok/s | 3.47 s | 23 / 316        | $0 |

**Conclusion.**

- **TTFT.** Bigger models (like Claude Opus) have a longer TTFT. The local model
  starts answering almost instantly (0.06 s), because no request goes over the
  network and the warm-up run had already loaded the model into memory.
- **Speed.** Smaller models generate faster: Haiku is about 1.8× faster than
  Opus (213 vs 118 tok/s). The local model is the slowest (89 tok/s), but still
  faster than anyone reads.
- **Cost.** Opus costs about 58× more per request than Haiku ($0.016408 vs
  $0.000284): its output price is 40× higher, and it wrote about 45% more tokens.
  For 1,000 such requests, that is about $0.28 for Haiku and $16.41 for Opus.
- **Total time** depends on the reply length, not only on speed. Llama generates
  more slowly than Haiku, but its total time is the same (3.47 s), because its
  reply was about half as long.
- **Reply length** differs between models for the same prompt: "5 short
  paragraphs" gave 316, 561 and 814 tokens. A longer reply costs more and takes
  longer.
- **Token counts** can't be compared across providers: the same prompt is 32
  input tokens for Claude and 23 for Llama, because each model family has its
  own tokenizer.
- **Quality** was not compared. The cheapest or fastest model is only better if
  its answer is good enough.

### Strawberry

Model: `llama3:8b` (local).

| Prompt | Response from model                    | Correct Response |
|---|----------------------------------------|------------------|
| `Count "r" in "strawberry"` | The word "strawberry" contains 2 "r"s. | 3 "r"s           |
| `Reverse the string "Barcelona"` | The reversed string is "Onalcerab".    | "anolecraB"      |

**Conclusion.** Models see tokens, not words or letters. This is why they often fail at spelling or counting tasks.
For both cases the model gives wrong answers with full confidence.
The reversed string has all the right letters, but some are in the wrong order.
