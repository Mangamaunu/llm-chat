"""The get_current_time tool, with a fixed clock."""
from datetime import datetime, timezone

import pytest

from llm_chat.core.provider import ToolCall
from llm_chat.core.tools import run_tool
from llm_chat.tools import clock
from llm_chat.tools.clock import GET_CURRENT_TIME, get_current_time

NOW = datetime(2026, 12, 4, 12, 30, 5, tzinfo=timezone.utc)


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(clock, "datetime", FixedDatetime)


@pytest.mark.parametrize("zone, expected", [
    ("UTC", "2026-12-04T12:30:05+00:00 (Friday, UTC)"),
    ("Europe/Moscow", "2026-12-04T15:30:05+03:00 (Friday, MSK)"),
    ("Asia/Tokyo", "2026-12-04T21:30:05+09:00 (Friday, JST)"),
    ("America/New_York", "2026-12-04T07:30:05-05:00 (Friday, EST)"),
    ("Pacific/Kiritimati", "2026-12-05T02:30:05+14:00 (Saturday, +14)"),
])
def test_time_in_zone(zone, expected):
    assert get_current_time(zone) == expected


@pytest.mark.parametrize("zone", ["Narnia", "Nope/Zone", "", "../x", "/etc/passwd", "Europe/", "Europe/Moscow\x00"])
def test_unknown_zone_suggests_the_format(zone):
    with pytest.raises(ValueError, match="unknown time zone .*IANA name"):
        get_current_time(zone)


@pytest.mark.parametrize("zone", ["europe/moscow", "EUROPE/MOSCOW", "Europe/moscow"])
def test_zone_name_ignores_case(zone):
    """The same on every system, not only where the file system ignores case."""
    assert get_current_time(zone) == "2026-12-04T15:30:05+03:00 (Friday, MSK)"


@pytest.mark.parametrize("zone", [5, None])
def test_zone_that_is_not_text(zone):
    with pytest.raises(ValueError, match="unknown time zone"):
        get_current_time(zone)


def test_error_goes_to_the_model_as_a_tool_result():
    result = run_tool({"get_current_time": GET_CURRENT_TIME},
                      ToolCall("c1", "get_current_time", {"timezone": "Narnia"}))
    assert result.is_error
    assert "unknown time zone 'Narnia'" in result.content


def test_missing_argument_goes_to_the_model_as_a_tool_result():
    result = run_tool({"get_current_time": GET_CURRENT_TIME}, ToolCall("c1", "get_current_time", {}))
    assert result.is_error


def test_spec():
    spec = GET_CURRENT_TIME.spec
    assert spec.name == "get_current_time"
    assert spec.parameters["required"] == ["timezone"]
    assert spec.parameters["additionalProperties"] is False
