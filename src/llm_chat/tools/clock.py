"""The get_current_time tool."""
import functools
from datetime import datetime
from zoneinfo import ZoneInfo, available_timezones

from ..core.provider import ToolSpec
from ..core.tools import Tool


def get_current_time(timezone: str) -> str:
    """The current time in an IANA time zone, with the weekday and the zone's abbreviation.

    The name is looked up in the list of known zones, ignoring case, so the result is the same on
    every system: a case-insensitive file system would otherwise accept "europe/moscow" on macOS
    while Linux refuses it. Only names from the list reach ZoneInfo, which reads them as files.
    """
    name = _zones().get(timezone.lower()) if isinstance(timezone, str) else None
    if name is None:
        raise ValueError(
            f"unknown time zone {timezone!r}; use an IANA name such as Europe/Moscow or UTC"
        )
    now = datetime.now(ZoneInfo(name))
    return f"{now.isoformat(timespec='seconds')} ({now:%A}, {now.tzname()})"


@functools.cache
def _zones() -> dict[str, str]:
    """Known zone names by their lower-case form."""
    return {name.lower(): name for name in available_timezones()}


GET_CURRENT_TIME = Tool(
    ToolSpec(
        name="get_current_time",
        description=(
            "Get the current date and time in a time zone. Use it whenever the answer depends on "
            "today's date or the current time."
        ),
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA time zone name, for example Europe/Moscow, America/New_York or UTC",
                },
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
    ),
    run=get_current_time,
)
