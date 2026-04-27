"""Tests for the assertion helpers."""
import pytest

from ai_test.assertions import (
    AIAssertionError,
    assert_contains,
    assert_length,
    assert_matches,
    assert_model,
    assert_not_contains,
)
from ai_test.client import Response


def make_response(content: str, model: str = "test-model") -> Response:
    return Response(content=content, model=model)


# --- assert_contains ---

def test_assert_contains_passes() -> None:
    assert_contains(make_response("The capital is Paris."), "Paris")


def test_assert_contains_case_insensitive() -> None:
    assert_contains(make_response("The capital is Paris."), "paris")


def test_assert_contains_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_contains(make_response("I don't know."), "Paris")


def test_assert_contains_case_sensitive_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_contains(make_response("The capital is Paris."), "paris", case_sensitive=True)


# --- assert_not_contains ---

def test_assert_not_contains_passes() -> None:
    assert_not_contains(make_response("Hello world"), "Paris")


def test_assert_not_contains_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_not_contains(make_response("The capital is Paris."), "Paris")


# --- assert_matches ---

def test_assert_matches_passes() -> None:
    assert_matches(make_response("Error code: 404"), r"\d{3}")


def test_assert_matches_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_matches(make_response("No numbers here"), r"\d+")


# --- assert_length ---

def test_assert_length_min_passes() -> None:
    assert_length(make_response("one two three four five"), min_words=3)


def test_assert_length_min_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_length(make_response("one two"), min_words=5)


def test_assert_length_max_passes() -> None:
    assert_length(make_response("short"), max_words=10)


def test_assert_length_max_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_length(make_response("one two three four five"), max_words=3)


def test_assert_length_range_passes() -> None:
    assert_length(make_response("one two three"), min_words=2, max_words=5)


# --- assert_model ---

def test_assert_model_passes() -> None:
    assert_model(make_response("hello", model="gpt-4"), "gpt-4")


def test_assert_model_fails() -> None:
    with pytest.raises(AIAssertionError):
        assert_model(make_response("hello", model="gpt-3.5"), "gpt-4")
