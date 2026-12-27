from datetime import date
from enum import Enum
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from agentcrux import ConfigError, tool
from agentcrux.tools import InvalidArguments


def test_schema_comes_from_hints_and_docstring():
    @tool
    def search(query: str, limit: Annotated[int, Field(ge=1)] = 5, *, json: bool = False):
        """Search the web.

        Use it for recent facts.

        Args:
            query: What to look for,
                in plain words.
            limit (int): How many results.

        Returns:
            Some results.
        """

    assert search.description.startswith("Search the web.\n\nUse it for recent facts.")
    assert "plain words" not in search.description
    assert search.input_schema == {
        "type": "object",
        "additionalProperties": False,
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "description": "What to look for, in plain words."},
            "limit": {
                "type": "integer",
                "minimum": 1,
                "default": 5,
                "description": "How many results.",
            },
            "json": {"type": "boolean", "default": False},
        },
    }


def test_a_parameter_may_be_called_title():
    @tool
    def rename(title: str):
        """Rename the page."""

    assert rename.input_schema["properties"] == {"title": {"type": "string"}}


def test_the_function_still_works_normally():
    @tool(name="add_numbers", description="Add.")
    def add(a: int, b: int = 1) -> int:
        return a + b

    assert add(2) == 3 and add.name == "add_numbers"


def test_arguments_arrive_as_the_declared_types():
    class Color(Enum):
        RED = "red"

    class Place(BaseModel):
        city: str

    seen = []

    @tool
    def book(day: date, place: Place, color: Color, mode: Literal["a", "b"] = "a"):
        """Book."""
        seen.append((day, place, color, mode))

    book.run({"day": "2030-01-02", "place": {"city": "Oslo"}, "color": "red"})
    assert seen == [(date(2030, 1, 2), Place(city="Oslo"), Color.RED, "a")]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [({}, "n: Field required"), ({"n": "x"}, "n: "), ({"n": 1, "extra": 2}, "extra: ")],
)
def test_bad_arguments_are_explained(arguments, message):
    @tool
    def double(n: int):
        """Double."""

    with pytest.raises(InvalidArguments, match=message):
        double.check_arguments(arguments)
    assert double.check_arguments({"n": "3"}) == {"n": 3}


def test_methods_can_be_tools():
    class Shop:
        def price(self, item: str) -> str:
            """Look up a price."""
            return f"{item}: 5"

    assert tool(Shop().price).run({"item": "tea"}) == "tea: 5"
    with pytest.raises(ConfigError, match="instance.method"):
        tool(Shop.price)


def test_unusable_functions_are_rejected_early():
    def no_docstring(a: int): ...

    def no_hint(a):
        """Doc."""

    def star(*args: int):
        """Doc."""

    def unknown(a: "Missing"):  # noqa: F821
        """Doc."""

    def unsupported(a: object.__class__.__subclasses__):
        """Doc."""

    for function in (no_docstring, no_hint, star, unknown, unsupported, lambda: None):
        with pytest.raises(ConfigError):
            tool(function)
