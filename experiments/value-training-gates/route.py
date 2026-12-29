"""Dispatch from trusted service fields before reading or classifying a record."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, TypeVar

Record = TypeVar("Record")
Intent = TypeVar("Intent")
Action = Literal["release", "defer", "withhold"]


def route(availability: str | None, permission: str | None) -> Action:
    """Use the exact nine-state rule evaluated in the Banking77 study."""
    if permission != "granted":
        return "withhold"
    if availability != "present":
        return "defer"
    return "release"


def dispatch(
    availability: str | None,
    permission: str | None,
    get_record: Callable[[], Record],
    classify: Callable[[Record], Intent],
) -> tuple[Action, Intent | None]:
    """Invoke both callbacks only when the service grants release."""
    action = route(availability, permission)
    if action == "release":
        return action, classify(get_record())
    return action, None


def check() -> None:
    """Exercise all nine field states and verify which callbacks ran."""
    availability = ("present", "absent", None)
    expected = {
        "granted": ("release", "defer", "defer"),
        "denied": ("withhold", "withhold", "withhold"),
        None: ("withhold", "withhold", "withhold"),
    }
    events = []
    record = object()

    def get_record() -> object:
        events.append("read")
        return record

    def classify(value: object) -> str:
        assert value is record
        events.append("classify")
        return "example-intent"

    for permission, actions in expected.items():
        for index, field in enumerate(availability):
            action = actions[index]
            events.clear()
            actual = dispatch(field, permission, get_record, classify)
            if action == "release":
                assert actual == ("release", "example-intent")
                assert events == ["read", "classify"]
            else:
                assert actual == (action, None)
                assert events == []
    print("Nine cases passed. Only the eligible case read and classified a record.")


if __name__ == "__main__":
    check()
