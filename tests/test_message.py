import pytest

from llm_chat.core.provider import Message, TextBlock, ToolCall, ToolResult

CALL = ToolCall("call_1", "add", {"a": 2, "b": 3})
RESULT = ToolResult("call_1", "5")


def test_empty_content_is_rejected():
    with pytest.raises(ValueError):
        Message("user", ())


@pytest.mark.parametrize("role, block", [("user", CALL), ("assistant", RESULT)])
def test_block_of_the_wrong_role_is_rejected(role, block):
    with pytest.raises(ValueError):
        Message(role, (block,))


def test_assistant_puts_text_before_the_calls():
    second = ToolCall("call_2", "add", {"a": 1, "b": 1})
    assert Message.assistant("Adding.", (CALL, second)).content == (TextBlock("Adding."), CALL, second)


def test_assistant_leaves_out_blank_text():
    assert Message.assistant(" \n", (CALL,)).content == (CALL,)


def test_assistant_without_text_or_calls_is_rejected():
    with pytest.raises(ValueError):
        Message.assistant("  ")


def test_properties_read_the_blocks():
    message = Message("user", (RESULT, TextBlock("a"), TextBlock("b")))
    assert message.text == "ab"
    assert message.tool_results == (RESULT,)
    assert message.tool_calls == ()


def test_starts_turn_only_for_user_text():
    assert Message.user("hi").starts_turn
    assert not Message.from_tool_results((RESULT,)).starts_turn
    assert not Message.assistant("hi").starts_turn
