# Matthew-Lawyer

A lightweight AI test framework for validating AI model outputs in Python.

## Structure

```
ai_test/
  client.py       – AIClient interface, MockAIClient, Message, Response
  assertions.py   – Assertion helpers (assert_contains, assert_matches, …)
tests/
  test_mock_client.py   – MockAIClient unit tests
  test_assertions.py    – Assertion helper unit tests
```

## Quick Start

```bash
pip install pytest
python3 -m pytest tests/ -v
```

## MockAIClient

Use `MockAIClient` to simulate AI responses without hitting a real API:

```python
from ai_test.client import Message, MockAIClient

client = (
    MockAIClient(model="my-model")
    .register(r"capital of france", "The capital of France is Paris.")
    .register(r"hello|hi", "Hello! How can I help you?")
)

response = client.complete([Message(role="user", content="What is the capital of France?")])
print(response.content)  # The capital of France is Paris.
```

Rules are matched (regex, case-insensitive) against the last user message in order;
the first match wins. If nothing matches the `fallback` string is returned.

## Assertion Helpers

```python
from ai_test.assertions import assert_contains, assert_length, assert_matches, assert_model

assert_contains(response, "Paris")
assert_not_contains(response, "London")
assert_matches(response, r"\bParis\b")
assert_length(response, min_words=3, max_words=50)
assert_model(response, "my-model")
```

All helpers raise `AIAssertionError` (a subclass of `AssertionError`) on failure.
