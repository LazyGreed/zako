"""Scoped virtual key policy validation and thread-safe rate/budget enforcement.

Standalone, pure-stdlib module inspired by LiteLLM virtual key policies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import fnmatch
import json
import threading
import time
from typing import Any

_ALLOWED_POLICY_KEYS = frozenset(
    {
        "allowed_models",
        "rpm_limit",
        "tpm_limit",
        "max_total_tokens",
        "expires_at",
    }
)


def _is_valid_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_valid_timestamp(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    # Reject NaN, +/-inf, and negative timestamps.
    if fval != fval or fval in (float("inf"), float("-inf")) or fval < 0.0:
        return False
    return True


def _ceil_positive_seconds(remaining: float) -> int:
    if remaining <= 0.0:
        return 1
    whole = int(remaining)
    return whole if remaining == whole else whole + 1


@dataclass
class KeyPolicy:
    """Scoped access, rate-limit, token-budget, and expiration policy for a key."""

    allowed_models: list[str] | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    max_total_tokens: int | None = None
    expires_at: float | None = None

    def allows_model(self, model: str) -> bool:
        """Return True if *model* is permitted by ``allowed_models``."""
        if self.allowed_models is None:
            return True
        for pattern in self.allowed_models:
            if pattern == "*" or model == pattern or fnmatch.fnmatchcase(model, pattern):
                return True
        return False

    def is_expired(self, now: float | None = None) -> bool:
        """Return True if ``expires_at`` is set and has been reached."""
        if self.expires_at is None:
            return False
        ts = time.time() if now is None else float(now)
        return ts >= self.expires_at


@dataclass
class PolicyDecision:
    """Outcome of a policy check for an incoming request."""

    allowed: bool
    status_code: int = 200
    error_code: str = ""
    message: str = ""
    retry_after_s: int | None = None


def validate_key_policy(raw: dict[str, Any] | None) -> KeyPolicy:
    """Validate a raw policy mapping and return a normalized :class:`KeyPolicy`.

    Raises :class:`ValueError` on invalid types, unknown fields, or out-of-range values.
    """
    if raw is None:
        return KeyPolicy()
    if not isinstance(raw, dict):
        raise ValueError("Key policy must be a dictionary or None")

    unknown_keys = set(raw.keys()) - _ALLOWED_POLICY_KEYS
    if unknown_keys:
        joined = ", ".join(sorted(str(k) for k in unknown_keys))
        raise ValueError(f"Unknown key policy field(s): {joined}")

    allowed_models_raw = raw.get("allowed_models")
    allowed_models: list[str] | None
    if allowed_models_raw is None:
        allowed_models = None
    else:
        if not isinstance(allowed_models_raw, list):
            raise ValueError("allowed_models must be a list of non-empty strings or None")
        cleaned_models: list[str] = []
        for entry in allowed_models_raw:
            if not isinstance(entry, str) or not entry.strip():
                raise ValueError("Each entry in allowed_models must be a non-empty string")
            cleaned_models.append(entry.strip())
        allowed_models = cleaned_models

    rpm_raw = raw.get("rpm_limit")
    if rpm_raw is not None and not _is_valid_positive_int(rpm_raw):
        raise ValueError("rpm_limit must be a positive integer or None")

    tpm_raw = raw.get("tpm_limit")
    if tpm_raw is not None and not _is_valid_positive_int(tpm_raw):
        raise ValueError("tpm_limit must be a positive integer or None")

    max_tokens_raw = raw.get("max_total_tokens")
    if max_tokens_raw is not None and not _is_valid_positive_int(max_tokens_raw):
        raise ValueError("max_total_tokens must be a positive integer or None")

    expires_raw = raw.get("expires_at")
    expires_at: float | None
    if expires_raw is None:
        expires_at = None
    else:
        if not _is_valid_timestamp(expires_raw):
            raise ValueError("expires_at must be a non-negative finite Unix timestamp or None")
        expires_at = float(expires_raw)

    return KeyPolicy(
        allowed_models=allowed_models,
        rpm_limit=rpm_raw,
        tpm_limit=tpm_raw,
        max_total_tokens=max_tokens_raw,
        expires_at=expires_at,
    )


def policy_to_dict(policy: KeyPolicy) -> dict[str, Any]:
    """Serialize a :class:`KeyPolicy` to a plain JSON-compatible dictionary."""
    if not isinstance(policy, KeyPolicy):
        raise ValueError("policy must be a KeyPolicy instance")
    return {
        "allowed_models": list(policy.allowed_models) if policy.allowed_models is not None else None,
        "rpm_limit": policy.rpm_limit,
        "tpm_limit": policy.tpm_limit,
        "max_total_tokens": policy.max_total_tokens,
        "expires_at": policy.expires_at,
    }


def policy_to_json(policy: KeyPolicy) -> str:
    """Serialize a :class:`KeyPolicy` to a canonical JSON string."""
    return json.dumps(policy_to_dict(policy), separators=(",", ":"), sort_keys=True)


def policy_from_json(raw: str | None) -> KeyPolicy:
    """Parse and validate a :class:`KeyPolicy` from a JSON string."""
    if raw is None:
        return KeyPolicy()
    if not isinstance(raw, str):
        raise ValueError("Policy JSON must be a string or None")
    if not raw.strip():
        return KeyPolicy()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid key policy JSON: {exc}") from exc
    return validate_key_policy(parsed)


class KeyPolicyEnforcer:
    """Thread-safe sliding 60-second window enforcer for virtual key policies."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        if isinstance(window_seconds, bool) or not isinstance(window_seconds, (int, float)) or window_seconds <= 0:
            raise ValueError("window_seconds must be a positive number")
        self._window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._rpm_windows: dict[str, deque[float]] = {}
        self._tpm_windows: dict[str, deque[tuple[float, int]]] = {}

    def _key_str(self, key_id: str | int) -> str:
        return str(key_id)

    def _prune_locked(self, key: str, now: float) -> tuple[deque[float], deque[tuple[float, int]]]:
        cutoff = now - self._window_seconds

        rpm_dq = self._rpm_windows.get(key)
        if rpm_dq is not None:
            while rpm_dq and rpm_dq[0] <= cutoff:
                rpm_dq.popleft()
            if not rpm_dq:
                del self._rpm_windows[key]
                rpm_dq = None

        tpm_dq = self._tpm_windows.get(key)
        if tpm_dq is not None:
            while tpm_dq and tpm_dq[0][0] <= cutoff:
                tpm_dq.popleft()
            if not tpm_dq:
                del self._tpm_windows[key]
                tpm_dq = None

        return (rpm_dq if rpm_dq is not None else deque(), tpm_dq if tpm_dq is not None else deque())

    def _compute_tpm_retry_after(
        self,
        tpm_dq: deque[tuple[float, int]],
        current_tpm: int,
        estimated_tokens: int,
        tpm_limit: int,
        now: float,
    ) -> int:
        if not tpm_dq:
            return _ceil_positive_seconds(self._window_seconds)

        remaining_tpm = current_tpm
        target_ts = tpm_dq[-1][0]
        for entry_ts, entry_tokens in tpm_dq:
            remaining_tpm -= entry_tokens
            target_ts = entry_ts
            if estimated_tokens > 0:
                if remaining_tpm + estimated_tokens <= tpm_limit:
                    break
            else:
                if remaining_tpm < tpm_limit:
                    break

        return _ceil_positive_seconds((target_ts + self._window_seconds) - now)

    def check_request(
        self,
        key_id: str | int,
        policy: KeyPolicy,
        *,
        model: str | None = None,
        estimated_tokens: int = 0,
        total_tokens_used: int = 0,
        now: float | None = None,
    ) -> PolicyDecision:
        """Evaluate *policy* for *key_id* and record the request timestamp if allowed."""
        ts = time.time() if now is None else float(now)

        if policy.is_expired(now=ts):
            return PolicyDecision(
                allowed=False,
                status_code=401,
                error_code="key_expired",
                message="API key has expired.",
            )

        if model is not None and not policy.allows_model(model):
            return PolicyDecision(
                allowed=False,
                status_code=403,
                error_code="model_not_allowed",
                message=f"Model '{model}' is not allowed for this API key.",
            )

        if policy.max_total_tokens is not None and total_tokens_used >= policy.max_total_tokens:
            return PolicyDecision(
                allowed=False,
                status_code=429,
                error_code="token_budget_exceeded",
                message=(
                    f"Cumulative token budget exceeded "
                    f"({total_tokens_used}/{policy.max_total_tokens} tokens)."
                ),
            )

        est = max(0, int(estimated_tokens))
        key = self._key_str(key_id)

        with self._lock:
            rpm_dq, tpm_dq = self._prune_locked(key, ts)

            if policy.rpm_limit is not None and len(rpm_dq) >= policy.rpm_limit:
                retry_after = _ceil_positive_seconds((rpm_dq[0] + self._window_seconds) - ts)
                return PolicyDecision(
                    allowed=False,
                    status_code=429,
                    error_code="rate_limit_rpm",
                    message=f"RPM rate limit exceeded ({len(rpm_dq)}/{policy.rpm_limit} requests/min).",
                    retry_after_s=retry_after,
                )

            if policy.tpm_limit is not None:
                current_tpm = sum(tok for _, tok in tpm_dq)
                tpm_exceeded = (
                    (est > 0 and current_tpm + est > policy.tpm_limit)
                    or current_tpm >= policy.tpm_limit
                )
                if tpm_exceeded:
                    retry_after = self._compute_tpm_retry_after(
                        tpm_dq=tpm_dq,
                        current_tpm=current_tpm,
                        estimated_tokens=est,
                        tpm_limit=policy.tpm_limit,
                        now=ts,
                    )
                    return PolicyDecision(
                        allowed=False,
                        status_code=429,
                        error_code="rate_limit_tpm",
                        message=f"TPM rate limit exceeded ({current_tpm}/{policy.tpm_limit} tokens/min).",
                        retry_after_s=retry_after,
                    )

            active_rpm = self._rpm_windows.setdefault(key, deque())
            active_rpm.append(ts)

        return PolicyDecision(allowed=True)

    def record_tokens(
        self,
        key_id: str | int,
        tokens: int,
        now: float | None = None,
    ) -> None:
        """Record actual token consumption in the sliding window for *key_id*."""
        if tokens <= 0:
            return
        ts = time.time() if now is None else float(now)
        key = self._key_str(key_id)
        with self._lock:
            self._prune_locked(key, ts)
            active_tpm = self._tpm_windows.setdefault(key, deque())
            active_tpm.append((ts, int(tokens)))

    def get_window_usage(
        self,
        key_id: str | int,
        now: float | None = None,
    ) -> dict[str, int]:
        """Return current sliding-window ``rpm_used`` and ``tpm_used`` for *key_id*."""
        ts = time.time() if now is None else float(now)
        key = self._key_str(key_id)
        with self._lock:
            rpm_dq, tpm_dq = self._prune_locked(key, ts)
            return {
                "rpm_used": len(rpm_dq),
                "tpm_used": sum(tok for _, tok in tpm_dq),
            }

    def reset(self, key_id: str | int | None = None) -> None:
        """Clear sliding-window state for a single key or all keys."""
        with self._lock:
            if key_id is None:
                self._rpm_windows.clear()
                self._tpm_windows.clear()
            else:
                key = self._key_str(key_id)
                self._rpm_windows.pop(key, None)
                self._tpm_windows.pop(key, None)
