"""History trimming end to end: ChatSession + Conversation with token counts from FakeProvider.

The trimming rules themselves are tested on Conversation directly in test_conversation.py.
"""
import pytest

from llm_chat.core.error import BadRequest
from llm_chat.core.session import ChatSession
from fake_provider import Reply, chat, estimate_tokens, make_session

# 400 characters ≈ 104 estimated tokens per message, so one turn ≈ 208 tokens.
LONG = "x" * 400


def run_turns(session: ChatSession, n: int) -> None:
    for i in range(n):
        session.provider.queue(Reply([f"answer {i} " + LONG]))
        chat(session, f"question {i} " + LONG)


def assert_valid_history(messages: list) -> None:
    assert len(messages) % 2 == 0
    for i, m in enumerate(messages):
        assert m.role == ("user" if i % 2 == 0 else "assistant")


# ---- estimate_tokens ----

@pytest.mark.parametrize("content, expected", [
    ("", 4),
    ("abc", 4),
    ("abcd", 5),
    ("x" * 400, 104),
])
def test_estimate_tokens(content, expected):
    assert estimate_tokens(len(content)) == expected


# ---- when trimming happens ----

def test_above_limit_trims_below_target():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 5)  # ~1040 tokens after the 5th turn
    assert session.last_trimmed > 0
    assert session.conversation.history_tokens <= 1000 * session.conversation.trim_target_ratio


def test_trimming_drops_whole_turns_and_keeps_roles_alternating():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 12)
    assert session.last_trimmed % 2 == 0
    assert_valid_history(session.conversation.messages)


def test_oldest_turns_are_dropped_first():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 5)
    first_kept = session.conversation.messages[0].text
    assert first_kept.startswith("question 3 ")
    assert session.conversation.messages[-1].text.startswith("answer 4 ")


def test_trimmed_messages_are_not_sent_again():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 5)
    session.provider.queue("ok")
    chat(session, "next")
    sent = [m.text for m in session.provider.requests[-1].messages]
    assert not any(c.startswith(("question 0 ", "answer 0 ")) for c in sent)


def test_last_trimmed_resets_on_the_next_turn():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 5)
    assert session.last_trimmed > 0
    run_turns(session, 1)
    assert session.last_trimmed == 0


def test_trimming_happens_again_as_history_grows():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    trims = 0
    for _ in range(15):
        run_turns(session, 1)
        trims += session.last_trimmed > 0
    assert trims >= 3
    assert session.conversation.history_tokens <= 1000


# ---- what is always kept ----

def test_system_prompt_survives_trimming():
    session = make_session()
    session.conversation.system = "You are a pirate."
    session.conversation.max_history_tokens = 1000
    run_turns(session, 6)
    session.provider.queue("arr")
    chat(session, "next")
    assert session.conversation.system == "You are a pirate."
    assert session.provider.requests[-1].system == "You are a pirate."


# ---- interaction with failures and reset ----

def test_failed_request_does_not_trim():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 4)  # just under the limit
    before = list(session.conversation.messages)
    session.provider.queue(BadRequest("bad"))
    with pytest.raises(BadRequest):
        chat(session, "q " + LONG * 10)
    assert session.conversation.messages == before


def test_reset_after_trimming_starts_fresh():
    session = make_session()
    session.conversation.max_history_tokens = 1000
    run_turns(session, 5)
    session.conversation.reset()
    assert session.conversation.messages == []
    assert session.conversation.history_tokens == 0
    run_turns(session, 1)
    assert session.last_trimmed == 0
    assert len(session.conversation.messages) == 2


@pytest.mark.parametrize("usage_at_end", [False, True])
def test_trimming_works_whenever_usage_arrives(usage_at_end):
    session = make_session()
    session.conversation.max_history_tokens = 1000
    for i in range(5):
        session.provider.queue(Reply([f"answer {i} " + LONG], usage_at_end=usage_at_end))
        chat(session, f"question {i} " + LONG)
    assert session.last_trimmed == 6
    assert session.conversation.messages[0].text.startswith("question 3 ")


# ---- size of dropped turns comes from the real token count (review M5) ----

# (characters per token, limit): Russian-like text, English, and dense text such as long identifiers.
LANGUAGES = [(1.5, 3000), (4, 1000), (8, 500)]


def real_size(session: ChatSession) -> int:
    """What the fake API would report for the current system prompt + history."""
    size = sum(session.provider.count(m.text) for m in session.conversation.messages)
    return size + (session.provider.count(session.conversation.system) if session.conversation.system else 0)


def run_until_trim(session: ChatSession, max_turns: int = 20) -> None:
    for i in range(max_turns):
        session.provider.queue(Reply([f"answer {i} " + LONG]))
        chat(session, f"question {i} " + LONG)
        if session.last_trimmed:
            return
    raise AssertionError("history was never trimmed")


@pytest.mark.parametrize("chars_per_token, limit", LANGUAGES)
def test_estimate_after_trim_matches_real_size(chars_per_token, limit):
    session = make_session(chars_per_token=chars_per_token)
    session.conversation.max_history_tokens = limit
    run_until_trim(session)
    real = real_size(session)
    assert abs(session.conversation.history_tokens - real) <= real * 0.02 + 2


@pytest.mark.parametrize("chars_per_token, limit", LANGUAGES)
def test_trim_ends_below_target(chars_per_token, limit):
    session = make_session(chars_per_token=chars_per_token)
    session.conversation.max_history_tokens = limit
    run_until_trim(session)
    assert real_size(session) <= limit * session.conversation.trim_target_ratio


@pytest.mark.parametrize("chars_per_token, limit", LANGUAGES)
def test_trim_does_not_drop_more_than_needed(chars_per_token, limit):
    # Putting back the most recently dropped turn would go over the target,
    # so every dropped turn was needed.
    session = make_session(chars_per_token=chars_per_token)
    session.conversation.max_history_tokens = limit
    run_until_trim(session)
    one_turn = session.provider.count("question 0 " + LONG) + session.provider.count("answer 0 " + LONG)
    assert real_size(session) + one_turn > limit * session.conversation.trim_target_ratio


def test_russian_text_keeps_as_much_history_as_fits():
    # ~556 tokens per turn, limit 3000, target 1500: two turns fit after a trim.
    # The old fixed estimate (~4 chars per token) dropped all but the last turn.
    session = make_session(chars_per_token=1.5)
    session.conversation.max_history_tokens = 3000
    run_until_trim(session)
    assert len(session.conversation.messages) == 4


def test_dense_text_is_not_trimmed_more_often_than_needed():
    # With few tokens per character the old estimate subtracted too much, ended
    # above the target and trimmed again two turns later.
    session = make_session(chars_per_token=8)
    session.conversation.max_history_tokens = 500
    trims = []
    for i in range(12):
        session.provider.queue(Reply([f"answer {i} " + LONG]))
        chat(session, f"question {i} " + LONG)
        if session.last_trimmed:
            trims.append(i)
    gaps = [b - a for a, b in zip(trims, trims[1:])]
    assert gaps and min(gaps) >= 3


def test_long_system_prompt_is_part_of_the_ratio():
    session = make_session(chars_per_token=1.5)
    session.conversation.system = "Ты пират. " * 100
    session.conversation.max_history_tokens = 4000
    run_until_trim(session)
    real = real_size(session)
    assert abs(session.conversation.history_tokens - real) <= real * 0.02 + 2
    assert_valid_history(session.conversation.messages)
    assert session.conversation.system == "Ты пират. " * 100
