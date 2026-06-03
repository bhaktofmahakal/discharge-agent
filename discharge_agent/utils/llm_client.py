"""Hardened LLM call wrapper for the discharge agent.

All Claude API calls (`messages.create`) in this codebase go through this
wrapper. The wrapper:

  1. **Classifies failures** by exception type and HTTP status code.
     `AuthenticationError` (401) is fatal -- no retry. `BadRequestError`
     (400/422) is fatal -- the prompt is malformed, retrying will not
     help. `RateLimitError` (429) and `InternalServerError` (5xx) and
     network timeouts are transient and get retried.
  2. **Backs off exponentially** with `tenacity`: 1s, 2s, 4s between
     attempts (capped at 30s) so we do not hammer the API after a burst.
  3. **Caps total attempts** at 3 to keep the agent responsive.
  4. **Emits a structured error dict** on final failure (not just an
     exception) so the calling tool can keep the agent loop alive and
     raise a `Flag` instead of crashing.

Callers:

    from discharge_agent.utils.llm_client import call_claude, LLMCallError
    response = call_claude(
        client=anthropic.Anthropic(api_key=...),
        system=...,
        user=...,
        model=ANTHROPIC_MODEL,
        max_tokens=2000,
        caller="PDFExtractor.extract_clinical_data_with_llm",
    )
    if isinstance(response, dict) and "error" in response:
        # LLMCallError path -- caller decides what to do
        ...
    # else: response is an anthropic Message
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import anthropic
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)


log = logging.getLogger(__name__)


# Transient exception classes that warrant a retry.
# Conservative: if we are not sure, we treat as fatal.
TRANSIENT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
)


# Fatal exception classes -- a retry will not help, raise immediately.
FATAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    anthropic.AuthenticationError,
    anthropic.BadRequestError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    anthropic.UnprocessableEntityError,
    anthropic.APIResponseValidationError,
)


def _is_retryable(exc: BaseException) -> bool:
    """Custom retry predicate: retry transient exceptions AND APIStatusError
    with a retryable status code (429, 5xx)."""
    if isinstance(exc, TRANSIENT_EXCEPTIONS):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        status = getattr(exc, "status_code", None)
        return status in RETRYABLE_STATUS_CODES
    return False


# Status codes the Anthropic SDK does not give a dedicated class for but
# that we want to retry on (5xx are usually transient).
RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504, 529}


@dataclass
class LLMCallError:
    """Returned instead of raising so the agent loop can stay alive.

    Attributes
    ----------
    caller: where the call came from (for the trace).
    message: human-readable description of the failure.
    exception_type: class name of the underlying exception.
    status_code: HTTP status code, if any.
    attempts: number of attempts made before giving up.
    elapsed_seconds: wall-clock time spent retrying.
    fatal: True when retry would not help (auth, bad request, etc.).
    """

    caller: str
    message: str
    exception_type: str
    status_code: Optional[int]
    attempts: int
    elapsed_seconds: float
    fatal: bool


def call_claude(
    client: anthropic.Anthropic,
    system: str,
    user: Union[str, List[Dict[str, Any]]],
    *,
    model: str,
    max_tokens: int,
    caller: str,
    max_attempts: int = 3,
    min_wait_seconds: float = 1.0,
    max_wait_seconds: float = 30.0,
) -> Union[anthropic.types.Message, LLMCallError]:
    """Call `client.messages.create(...)` with smart retry on transient failures.

    Parameters
    ----------
    client: an initialised `anthropic.Anthropic` client.
    system: the system prompt (string).
    user: the user message content -- either a string (text-only) or a
        list of content blocks (text + image blocks for vision).
    model: the model ID, e.g. `claude-sonnet-4-20250514`.
    max_tokens: the maximum number of output tokens.
    caller: a short string identifying the caller for logging. Use the
        function name, e.g. `PDFExtractor.extract_clinical_data_with_llm`.
    max_attempts: total attempts including the first one. Default 3.
    min_wait_seconds, max_wait_seconds: tenacity random-exponential
        backoff bounds.

    Returns
    -------
    On success: an `anthropic.types.Message` object.
    On failure: an `LLMCallError` (NOT an exception). Callers should
    check `isinstance(result, LLMCallError)` and handle the failure
    without crashing the agent loop.
    """
    if isinstance(user, str):
        messages: List[Dict[str, Any]] = [{"role": "user", "content": user}]
    else:
        messages = [{"role": "user", "content": list(user)}]

    started = time.monotonic()
    last_exc: Optional[BaseException] = None
    last_status: Optional[int] = None
    last_exc_type: str = "Unknown"
    attempts = 0

    try:
        for attempt in Retrying(
            stop=stop_after_attempt(max_attempts),
            wait=wait_random_exponential(multiplier=1, min=min_wait_seconds, max=max_wait_seconds),
            retry=retry_if_exception(_is_retryable),
            reraise=False,
        ):
            with attempt:
                attempts = attempt.retry_state.attempt_number
                try:
                    return client.messages.create(
                        model=model,
                        max_tokens=max_tokens,
                        system=system,
                        messages=messages,
                    )
                except FATAL_EXCEPTIONS as exc:
                    last_exc = exc
                    last_exc_type = type(exc).__name__
                    last_status = getattr(exc, "status_code", None)
                    raise
                except anthropic.APIStatusError as exc:
                    last_exc = exc
                    last_exc_type = type(exc).__name__
                    last_status = getattr(exc, "status_code", None)
                    if last_status in RETRYABLE_STATUS_CODES:
                        log.warning(
                            "[%s] attempt %s hit retryable status %s; retrying",
                            caller, attempts, last_status,
                        )
                        raise
                    raise
    except Exception as exc:
        last_exc = last_exc or exc
        last_exc_type = type(last_exc).__name__
        last_status = last_status if last_status is not None else getattr(last_exc, "status_code", None)

    elapsed = time.monotonic() - started
    fatal = last_exc_type in {t.__name__ for t in FATAL_EXCEPTIONS}
    log.error(
        "[%s] LLM call failed after %d attempt(s) in %.1fs -- %s (status=%s, fatal=%s)",
        caller, attempts, elapsed, last_exc_type, last_status, fatal,
    )
    return LLMCallError(
        caller=caller,
        message=f"{last_exc_type}: {last_exc}",
        exception_type=last_exc_type,
        status_code=last_status,
        attempts=attempts,
        elapsed_seconds=elapsed,
        fatal=fatal,
    )


def is_llm_error(result: Any) -> bool:
    """Convenience check for `call_claude` failure returns."""
    return isinstance(result, LLMCallError)
