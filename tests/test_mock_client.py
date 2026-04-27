"""Tests for the MockAIClient."""
import pytest

from ai_test.client import Message, MockAIClient, Response


@pytest.fixture
def client() -> MockAIClient:
    return (
        MockAIClient(model="mock-model")
        .register(r"hello|hi", "Hello! How can I help you today?")
        .register(r"capital of france", "The capital of France is Paris.")
        .register(r"joke", "Why don't scientists trust atoms? Because they make up everything!")
    )


def test_response_type(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="Hello!")])
    assert isinstance(response, Response)


def test_matching_rule(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="Hi there")])
    assert "Hello" in response.content


def test_case_insensitive_match(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="HELLO")])
    assert "Hello" in response.content


def test_fallback_response(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="xyzzy")])
    assert response.content == client.fallback


def test_model_in_response(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="Hello")])
    assert response.model == "mock-model"


def test_usage_populated(client: MockAIClient) -> None:
    response = client.complete([Message(role="user", content="Hello")])
    assert "prompt_tokens" in response.usage
    assert "completion_tokens" in response.usage
    assert response.usage["completion_tokens"] > 0


def test_call_log(client: MockAIClient) -> None:
    client.complete([Message(role="user", content="Hello")])
    client.complete([Message(role="user", content="Tell me a joke")])
    assert len(client.call_log) == 2


def test_system_message_ignored_in_match(client: MockAIClient) -> None:
    messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="What is the capital of France?"),
    ]
    response = client.complete(messages)
    assert "Paris" in response.content


def test_first_matching_rule_wins(client: MockAIClient) -> None:
    """If the input matches multiple rules, the first registered rule wins."""
    c = MockAIClient().register(r"foo", "first").register(r"foo", "second")
    response = c.complete([Message(role="user", content="foo")])
    assert response.content == "first"
