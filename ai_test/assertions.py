"""
Assertion helpers for validating AI responses in tests.
"""
from __future__ import annotations

import re

from .client import Response


class AIAssertionError(AssertionError):
    pass


def assert_contains(response: Response, expected: str, *, case_sensitive: bool = False) -> None:
    """Assert that the response content contains `expected`."""
    content = response.content if case_sensitive else response.content.lower()
    needle = expected if case_sensitive else expected.lower()
    if needle not in content:
        raise AIAssertionError(
            f"Expected response to contain {expected!r}, got:\n{response.content!r}"
        )


def assert_not_contains(response: Response, text: str, *, case_sensitive: bool = False) -> None:
    """Assert that the response content does NOT contain `text`."""
    content = response.content if case_sensitive else response.content.lower()
    needle = text if case_sensitive else text.lower()
    if needle in content:
        raise AIAssertionError(
            f"Expected response NOT to contain {text!r}, got:\n{response.content!r}"
        )


def assert_matches(response: Response, pattern: str, flags: int = re.IGNORECASE) -> None:
    """Assert that the response content matches a regex `pattern`."""
    if not re.search(pattern, response.content, flags):
        raise AIAssertionError(
            f"Expected response to match pattern {pattern!r}, got:\n{response.content!r}"
        )


def assert_length(
    response: Response,
    *,
    min_words: int | None = None,
    max_words: int | None = None,
) -> None:
    """Assert word count is within bounds."""
    words = len(response.content.split())
    if min_words is not None and words < min_words:
        raise AIAssertionError(
            f"Response too short: expected at least {min_words} words, got {words}."
        )
    if max_words is not None and words > max_words:
        raise AIAssertionError(
            f"Response too long: expected at most {max_words} words, got {words}."
        )


def assert_model(response: Response, model: str) -> None:
    """Assert the response came from the expected model."""
    if response.model != model:
        raise AIAssertionError(
            f"Expected model {model!r}, got {response.model!r}."
        )
