"""Tests for discharge_agent/utils/llm_client.py (the hardened LLM wrapper).

Uses unittest.mock to simulate anthropic.Anthropic responses and exception
classes without making any real network calls.
"""
from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock

import anthropic
import pytest

from discharge_agent.utils.llm_client import (
    LLMCallError,
    RETRYABLE_STATUS_CODES,
    TRANSIENT_EXCEPTIONS,
    FATAL_EXCEPTIONS,
    call_claude,
    is_llm_error,
)


def _msg(text: str = "ok") -> MagicMock:
    msg = MagicMock(spec=anthropic.types.Message)
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg.content = [block]
    return msg


def test_successful_call_returns_message() -> None:
    client = MagicMock()
    client.messages.create.return_value = _msg("hi")
    result = call_claude(
        client=client,
        system="sys",
        user="hello",
        model="claude-sonnet-4-20250514",
        max_tokens=10,
        caller="test",
        max_attempts=3,
    )
    assert not is_llm_error(result)
    assert client.messages.create.call_count == 1


def test_text_only_user_is_wrapped_correctly() -> None:
    client = MagicMock()
    client.messages.create.return_value = _msg()
    call_claude(
        client=client,
        system="sys",
        user="plain text",
        model="claude-sonnet-4-20250514",
        max_tokens=10,
        caller="test",
    )
    sent_messages = client.messages.create.call_args.kwargs["messages"]
    assert sent_messages == [{"role": "user", "content": "plain text"}]


def test_vision_user_blocks_are_passed_through() -> None:
    client = MagicMock()
    client.messages.create.return_value = _msg()
    blocks = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}},
        {"type": "text", "text": "describe this"},
    ]
    call_claude(
        client=client, system="sys", user=blocks,
        model="claude-sonnet-4-20250514", max_tokens=10, caller="vision",
    )
    sent_messages = client.messages.create.call_args.kwargs["messages"]
    assert sent_messages[0]["role"] == "user"
    assert sent_messages[0]["content"] == blocks


def test_authentication_error_is_fatal_no_retry() -> None:
    client = MagicMock()
    err = anthropic.AuthenticationError(
        message="invalid x-api-key",
        response=MagicMock(status_code=401),
        body={"type": "error"},
    )
    client.messages.create.side_effect = err
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=3,
    )
    assert is_llm_error(result)
    assert isinstance(result, LLMCallError)
    assert result.fatal is True
    assert result.status_code == 401
    assert result.attempts == 1
    assert client.messages.create.call_count == 1


def test_bad_request_error_is_fatal_no_retry() -> None:
    client = MagicMock()
    err = anthropic.BadRequestError(
        message="bad input",
        response=MagicMock(status_code=400),
        body={"type": "error"},
    )
    client.messages.create.side_effect = err
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=3,
    )
    assert is_llm_error(result)
    assert result.fatal is True
    assert client.messages.create.call_count == 1


def test_rate_limit_error_is_retried() -> None:
    client = MagicMock()
    err = anthropic.RateLimitError(
        message="rate limited",
        response=MagicMock(status_code=429),
        body={"type": "error"},
    )
    client.messages.create.side_effect = [err, err, _msg("ok")]
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=3,
        min_wait_seconds=0.0, max_wait_seconds=0.0,
    )
    assert not is_llm_error(result)
    assert client.messages.create.call_count == 3


def test_internal_server_error_is_retried_then_fails() -> None:
    client = MagicMock()
    err = anthropic.InternalServerError(
        message="server error",
        response=MagicMock(status_code=500),
        body={"type": "error"},
    )
    client.messages.create.side_effect = err
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=3,
        min_wait_seconds=0.0, max_wait_seconds=0.0,
    )
    assert is_llm_error(result)
    assert result.fatal is False  # 500 is transient
    assert result.attempts == 3
    assert client.messages.create.call_count == 3


def test_timeout_is_retried() -> None:
    client = MagicMock()
    client.messages.create.side_effect = [
        anthropic.APITimeoutError(request=MagicMock()),
        _msg("ok"),
    ]
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=2,
        min_wait_seconds=0.0, max_wait_seconds=0.0,
    )
    assert not is_llm_error(result)
    assert client.messages.create.call_count == 2


def test_retryable_status_codes_includes_429_and_5xx() -> None:
    assert 429 in RETRYABLE_STATUS_CODES
    assert 500 in RETRYABLE_STATUS_CODES
    assert 502 in RETRYABLE_STATUS_CODES
    assert 503 in RETRYABLE_STATUS_CODES
    assert 504 in RETRYABLE_STATUS_CODES


def test_fatal_excludes_transient() -> None:
    assert anthropic.RateLimitError not in FATAL_EXCEPTIONS
    assert anthropic.InternalServerError not in FATAL_EXCEPTIONS
    assert anthropic.AuthenticationError in FATAL_EXCEPTIONS
    assert anthropic.BadRequestError in FATAL_EXCEPTIONS


def test_transient_includes_rate_limit_and_5xx() -> None:
    assert anthropic.RateLimitError in TRANSIENT_EXCEPTIONS
    assert anthropic.InternalServerError in TRANSIENT_EXCEPTIONS
    assert anthropic.APITimeoutError in TRANSIENT_EXCEPTIONS
    assert anthropic.APIConnectionError in TRANSIENT_EXCEPTIONS


def test_llm_call_error_dataclass_fields() -> None:
    err = LLMCallError(
        caller="x", message="m", exception_type="AuthenticationError",
        status_code=401, attempts=1, elapsed_seconds=0.5, fatal=True,
    )
    assert err.caller == "x"
    assert err.fatal is True
    assert err.status_code == 401


def test_call_claude_does_not_raise() -> None:
    """The whole point of the wrapper: callers never need to except."""
    client = MagicMock()
    client.messages.create.side_effect = RuntimeError("totally unexpected")
    # A non-Anthropic exception is also caught (via the broad except)
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=1,
    )
    # The broad except catches; result is LLMCallError
    assert is_llm_error(result)


def test_api_status_error_500_retried() -> None:
    """APIStatusError with status 500 should be retried."""
    client = MagicMock()
    err = anthropic.APIStatusError(
        message="boom",
        response=MagicMock(status_code=500),
        body={"type": "error"},
    )
    client.messages.create.side_effect = [err, _msg("ok")]
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=2,
        min_wait_seconds=0.0, max_wait_seconds=0.0,
    )
    # The wrapper should have retried; if the second call returned ok, we
    # get the message; if not, we get an LLMCallError. Either way, the
    # call was attempted twice.
    assert client.messages.create.call_count == 2


def test_api_status_error_400_not_retried() -> None:
    """APIStatusError with non-retryable status (400) is fatal."""
    client = MagicMock()
    err = anthropic.APIStatusError(
        message="bad request",
        response=MagicMock(status_code=400),
        body={"type": "error"},
    )
    client.messages.create.side_effect = err
    result = call_claude(
        client=client, system="s", user="u", model="m",
        max_tokens=10, caller="t", max_attempts=3,
    )
    assert is_llm_error(result)
    assert client.messages.create.call_count == 1
