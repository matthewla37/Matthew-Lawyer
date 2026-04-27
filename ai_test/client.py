"""
Minimal AI client interface and mock implementation for testing.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str  # "system", "user", or "assistant"
    content: str


@dataclass
class Response:
    content: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class AIClient(ABC):
    """Abstract base class for AI clients."""

    @abstractmethod
    def complete(self, messages: list[Message], **kwargs: Any) -> Response:
        """Send messages and return a response."""


class MockAIClient(AIClient):
    """
    Deterministic mock AI client for testing.

    Responses are matched against registered rules (patterns → reply).
    If no rule matches, the fallback is returned.
    """

    def __init__(self, model: str = "mock-model") -> None:
        self.model = model
        self._rules: list[tuple[re.Pattern[str], str]] = []
        self._call_log: list[list[Message]] = []
        self.fallback = "I don't know how to answer that."

    def register(self, pattern: str, reply: str) -> "MockAIClient":
        """Add a pattern → reply rule (regex match against last user message)."""
        self._rules.append((re.compile(pattern, re.IGNORECASE), reply))
        return self

    @property
    def call_log(self) -> list[list[Message]]:
        """Read-only log of all calls made to this client."""
        return list(self._call_log)

    def complete(self, messages: list[Message], **kwargs: Any) -> Response:
        self._call_log.append(list(messages))
        user_text = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        reply = self.fallback
        for pattern, response in self._rules:
            if pattern.search(user_text):
                reply = response
                break
        tokens = len(reply.split())
        return Response(
            content=reply,
            model=self.model,
            usage={"prompt_tokens": len(user_text.split()), "completion_tokens": tokens},
        )
