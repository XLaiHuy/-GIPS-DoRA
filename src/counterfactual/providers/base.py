"""Base LLM Provider abstraction with rate-limiting, retries, and token accounting."""

import abc
import logging
import os
import random
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("counterfactual_pipeline")


class AuthenticationError(RuntimeError):
    """Raised when an API returns HTTP 401 Unauthorized or HTTP 403 Forbidden."""
    pass


class ProviderRequestError(RuntimeError):
    """Raised for non-retryable client errors returned by a provider API."""

    def __init__(self, family: str, model_name: str, status_code: int):
        self.family = family
        self.model_name = model_name
        self.status_code = int(status_code)
        super().__init__(
            f"API [{family}:{model_name}] rejected the request with HTTP {self.status_code}"
        )


class IncompleteResponseError(RuntimeError):
    """Raised when a provider reports that its completion was cut off."""

    def __init__(self, model_name: str, finish_reason: str, usage=None):
        self.model_name = model_name
        self.finish_reason = finish_reason
        usage = usage if isinstance(usage, dict) else {}
        self.usage = {
            key: usage[key]
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage.get(key), int)
        }
        completion_tokens = self.usage.get("completion_tokens", "unknown")
        super().__init__(
            f"Provider returned incomplete output for {model_name}: "
            f"finish_reason={finish_reason}, completion_tokens={completion_tokens}"
        )


class BaseProvider(abc.ABC):
    """Abstract base class for all LLM providers with rate-limiting and backoff."""

    _rate_limit_states = {}
    _rate_limit_registry_lock = threading.Lock()

    def __init__(
        self,
        family: str,
        model_name: str,
        rpm_limit: int = 30,
        max_retries: int = 5,
        base_backoff_sec: float = 2.0,
        max_backoff_sec: float = 60.0,
    ):
        self.family = family
        self.model_name = model_name
        self.rpm_limit = rpm_limit
        self.max_retries = max_retries
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec

        self.min_interval_sec = 60.0 / max(1, rpm_limit)
        self.last_call_time = 0.0
        self.total_calls = 0
        self.total_errors = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cached_input_tokens = 0
        self.usage_reports = 0
        self._counter_lock = threading.Lock()
        self.rate_limit_key = f"{family}:{model_name}"

    def record_usage(self, usage) -> None:
        """Accumulate token usage returned by OpenAI-compatible APIs."""
        if not isinstance(usage, dict):
            return
        try:
            input_tokens = max(0, int(usage.get("prompt_tokens", usage.get("input_tokens", 0))))
            output_tokens = max(0, int(usage.get("completion_tokens", usage.get("output_tokens", 0))))
            details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
            cached_tokens = max(0, int(details.get("cached_tokens", 0))) if isinstance(details, dict) else 0
        except (TypeError, ValueError):
            return
        if not input_tokens and not output_tokens:
            return
        with self._counter_lock:
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_cached_input_tokens += cached_tokens
            self.usage_reports += 1

    def _get_rate_limit_state(self):
        with self._rate_limit_registry_lock:
            state = self._rate_limit_states.get(self.rate_limit_key)
            if state is None:
                try:
                    max_in_flight = int(os.getenv("GENERATION_MAX_IN_FLIGHT_PER_KEY", "12"))
                except ValueError:
                    max_in_flight = 4
                max_in_flight = max(1, min(32, max_in_flight))
                state = {
                    "lock": threading.Lock(),
                    "semaphore": threading.BoundedSemaphore(max_in_flight),
                    "next_allowed": 0.0,
                    "interval": self.min_interval_sec,
                }
                self._rate_limit_states[self.rate_limit_key] = state
            else:
                state["interval"] = max(state["interval"], self.min_interval_sec)
            return state

    def _rate_limit_throttle(self) -> None:
        state = self._get_rate_limit_state()
        with state["lock"]:
            now = time.monotonic()
            wait_sec = state["next_allowed"] - now
            if self.last_call_time > 0:
                elapsed = time.time() - self.last_call_time
                if elapsed < self.min_interval_sec:
                    wait_sec = max(wait_sec, self.min_interval_sec - elapsed)
            if wait_sec > 0:
                time.sleep(wait_sec)
            now = time.monotonic()
            state["next_allowed"] = now + state["interval"]
            self.last_call_time = time.time()

    @abc.abstractmethod
    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Vendor-specific API implementation."""
        pass

    def _call_api_with_response_format(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        response_format: Optional[Dict[str, Any]],
    ) -> str:
        """Optional structured-output hook; providers may ignore unsupported formats."""
        return self._call_api(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def close(self) -> None:
        """Release provider resources. Subclasses may own persistent HTTP clients."""
        return None

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Thread-safe / retry-wrapped generation method with exponential backoff and jitter."""
        retries = 0
        last_exception = None
        use_remote_limits = "mock" not in self.family.lower() and "mock" not in self.model_name.lower()

        while retries <= self.max_retries:
            state = self._get_rate_limit_state() if use_remote_limits else None
            if state is not None:
                state["semaphore"].acquire()
            failure = None
            try:
                if use_remote_limits:
                    self._rate_limit_throttle()
                with self._counter_lock:
                    self.total_calls += 1
                result = self._call_api_with_response_format(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
                if not result or not result.strip():
                    raise ValueError("API returned empty string response.")
            except Exception as e:
                with self._counter_lock:
                    self.total_errors += 1
                last_exception = e
                failure = e
            finally:
                if state is not None:
                    state["semaphore"].release()

            if failure is None:
                return result.strip()

            # Immediate abort on 401 Unauthorized or 403 Forbidden.
            err_msg = str(failure)
            if (
                isinstance(failure, AuthenticationError)
                or "401" in err_msg
                or "403" in err_msg
                or "Unauthorized" in err_msg
                or "Forbidden" in err_msg
            ):
                logger.error(f"[{self.family}:{self.model_name}] Authentication failure: {failure}")
                if isinstance(failure, AuthenticationError):
                    raise failure
                raise AuthenticationError(
                    f"[{self.family}:{self.model_name}] Authentication failed: {failure}"
                ) from failure

            if isinstance(failure, IncompleteResponseError):
                raise failure

            if isinstance(failure, ProviderRequestError):
                raise failure

            retries += 1
            if retries > self.max_retries:
                break
            if (
                state is not None
                and ("429" in err_msg or "503" in err_msg or "Too Many Requests" in err_msg or "Overloaded" in err_msg)
            ):
                with state["lock"]:
                    state["next_allowed"] = max(state["next_allowed"], time.monotonic() + 4.0)
            backoff_calc = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** (retries - 1)))
            jitter = random.uniform(0.0, 1.0)
            wait_sec = backoff_calc + jitter

            logger.warning(
                f"[{self.family}:{self.model_name}] Call failed (retry {retries}/{self.max_retries}): {failure}. "
                f"Waiting {wait_sec:.1f}s..."
            )
            time.sleep(wait_sec)

        raise RuntimeError(
            f"[{self.family}:{self.model_name}] Exceeded max retries ({self.max_retries}). Last error: {last_exception}"
        )


# Alias for backward compatibility
BaseLLMProvider = BaseProvider
