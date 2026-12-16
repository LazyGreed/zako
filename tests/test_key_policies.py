"""Unit tests for zako_serving.key_policies."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engines" / "zako" / "tools"))

from zako_serving.key_policies import (
    KeyPolicy,
    KeyPolicyEnforcer,
    PolicyDecision,
    policy_from_json,
    policy_to_dict,
    policy_to_json,
    validate_key_policy,
)


class TestPolicyValidationAndSerialization:
    def test_validate_none_and_empty_dict(self) -> None:
        assert validate_key_policy(None) == KeyPolicy()
        assert validate_key_policy({}) == KeyPolicy()

    def test_validate_full_policy_and_roundtrip(self) -> None:
        raw = {
            "allowed_models": ["qwen-*", "gemma-4-27b"],
            "rpm_limit": 60,
            "tpm_limit": 100_000,
            "max_total_tokens": 5_000_000,
            "expires_at": 1_800_000_000,
        }
        policy = validate_key_policy(raw)
        assert policy.allowed_models == ["qwen-*", "gemma-4-27b"]
        assert policy.rpm_limit == 60
        assert policy.tpm_limit == 100_000
        assert policy.max_total_tokens == 5_000_000
        assert policy.expires_at == 1_800_000_000.0

        as_dict = policy_to_dict(policy)
        assert as_dict == {
            "allowed_models": ["qwen-*", "gemma-4-27b"],
            "rpm_limit": 60,
            "tpm_limit": 100_000,
            "max_total_tokens": 5_000_000,
            "expires_at": 1_800_000_000.0,
        }
        # Mutating returned dict list must not mutate the policy.
        as_dict["allowed_models"].append("other")
        assert policy.allowed_models == ["qwen-*", "gemma-4-27b"]

        encoded = policy_to_json(policy)
        assert policy_from_json(encoded) == policy

    def test_policy_from_json_none_empty_and_null(self) -> None:
        assert policy_from_json(None) == KeyPolicy()
        assert policy_from_json("") == KeyPolicy()
        assert policy_from_json("   ") == KeyPolicy()
        assert policy_from_json("null") == KeyPolicy()

    @pytest.mark.parametrize(
        "bad_raw",
        [
            "not-a-dict",
            ["qwen-*"],
            123,
            {"unknown_field": 1},
            {"allowed_models": "qwen-*"},
            {"allowed_models": [123]},
            {"allowed_models": [""]},
            {"allowed_models": ["   "]},
            {"rpm_limit": 0},
            {"rpm_limit": -5},
            {"rpm_limit": 1.5},
            {"rpm_limit": True},
            {"rpm_limit": "10"},
            {"tpm_limit": 0},
            {"tpm_limit": -100},
            {"tpm_limit": False},
            {"max_total_tokens": 0},
            {"max_total_tokens": -1},
            {"max_total_tokens": True},
            {"expires_at": -1},
            {"expires_at": True},
            {"expires_at": "2026-01-01"},
            {"expires_at": float("nan")},
            {"expires_at": float("inf")},
            {"expires_at": float("-inf")},
        ],
    )
    def test_validate_rejects_invalid_inputs(self, bad_raw: object) -> None:
        with pytest.raises(ValueError):
            validate_key_policy(bad_raw)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_json", ["{not-json", "[1, 2]", "123", '"hello"', '{"rpm_limit": 0}'])
    def test_policy_from_json_rejects_invalid(self, bad_json: str) -> None:
        with pytest.raises(ValueError):
            policy_from_json(bad_json)

    def test_policy_from_json_rejects_non_string(self) -> None:
        with pytest.raises(ValueError):
            policy_from_json(123)  # type: ignore[arg-type]

    def test_policy_to_dict_rejects_non_policy(self) -> None:
        with pytest.raises(ValueError):
            policy_to_dict({"rpm_limit": 10})  # type: ignore[arg-type]


class TestExpiryEnforcement:
    def test_unexpired_and_expired_key(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(expires_at=1000.0)

        ok = enforcer.check_request("k1", policy, now=999.9)
        assert ok == PolicyDecision(allowed=True)

        exact = enforcer.check_request("k1", policy, now=1000.0)
        assert not exact.allowed
        assert exact.status_code == 401
        assert exact.error_code == "key_expired"
        assert exact.retry_after_s is None

        past = enforcer.check_request("k1", policy, now=1050.0)
        assert not past.allowed
        assert past.status_code == 401
        assert past.error_code == "key_expired"

    def test_expired_takes_precedence_and_does_not_record_rpm(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(
            expires_at=500.0,
            allowed_models=["only-this"],
            max_total_tokens=10,
            rpm_limit=1,
        )
        decision = enforcer.check_request(
            "k1",
            policy,
            model="disallowed",
            total_tokens_used=999,
            now=500.0,
        )
        assert not decision.allowed
        assert decision.status_code == 401
        assert decision.error_code == "key_expired"
        assert enforcer.get_window_usage("k1", now=500.0) == {"rpm_used": 0, "tpm_used": 0}


class TestModelAllowlist:
    def test_none_and_wildcard_allow_all(self) -> None:
        enforcer = KeyPolicyEnforcer()
        for policy in (KeyPolicy(allowed_models=None), KeyPolicy(allowed_models=["*"])):
            res = enforcer.check_request("k1", policy, model="anything/v1:latest", now=100.0)
            assert res.allowed

    def test_exact_and_glob_patterns(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(allowed_models=["qwen4-*", "gemma-4-27b", "embed-?-small"])

        assert enforcer.check_request("k1", policy, model="qwen4-35b-a3b", now=100.0).allowed
        assert enforcer.check_request("k1", policy, model="gemma-4-27b", now=100.0).allowed
        assert enforcer.check_request("k1", policy, model="embed-2-small", now=100.0).allowed

        denied = enforcer.check_request("k1", policy, model="llama-3-70b", now=100.0)
        assert not denied.allowed
        assert denied.status_code == 403
        assert denied.error_code == "model_not_allowed"
        assert "llama-3-70b" in denied.message

        # Case-sensitive glob check.
        denied_case = enforcer.check_request("k1", policy, model="QWEN4-35b", now=100.0)
        assert not denied_case.allowed
        assert denied_case.status_code == 403

    def test_empty_allowlist_denies_any_model_but_skips_when_model_is_none(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(allowed_models=[])

        assert enforcer.check_request("k1", policy, model=None, now=100.0).allowed
        denied = enforcer.check_request("k1", policy, model="qwen4", now=100.0)
        assert not denied.allowed
        assert denied.status_code == 403
        assert denied.error_code == "model_not_allowed"


class TestTokenBudget:
    def test_cumulative_token_budget(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(max_total_tokens=1000)

        assert enforcer.check_request("k1", policy, total_tokens_used=999, now=100.0).allowed

        at_limit = enforcer.check_request("k1", policy, total_tokens_used=1000, now=100.0)
        assert not at_limit.allowed
        assert at_limit.status_code == 429
        assert at_limit.error_code == "token_budget_exceeded"
        assert at_limit.retry_after_s is None

        over_limit = enforcer.check_request("k1", policy, total_tokens_used=1500, now=100.0)
        assert not over_limit.allowed
        assert over_limit.status_code == 429
        assert over_limit.error_code == "token_budget_exceeded"


class TestRpmSlidingWindow:
    def test_rpm_limit_and_window_recovery(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(rpm_limit=2)

        assert enforcer.check_request("k1", policy, now=100.0).allowed
        assert enforcer.check_request("k1", policy, now=120.0).allowed
        assert enforcer.get_window_usage("k1", now=125.0) == {"rpm_used": 2, "tpm_used": 0}

        blocked = enforcer.check_request("k1", policy, now=125.5)
        assert not blocked.allowed
        assert blocked.status_code == 429
        assert blocked.error_code == "rate_limit_rpm"
        # Oldest request at 100.0 expires at 160.0 -> 34.5s remaining -> ceil = 35
        assert blocked.retry_after_s == 35
        # Denied request must not have been recorded.
        assert enforcer.get_window_usage("k1", now=125.5)["rpm_used"] == 2

        # At 160.0 the first request (t=100.0) ages out.
        assert enforcer.check_request("k1", policy, now=160.0).allowed
        assert enforcer.get_window_usage("k1", now=160.0)["rpm_used"] == 2

        # Next request at 161.0 is blocked until t=180.0 (120.0 + 60.0) -> 19s
        blocked2 = enforcer.check_request("k1", policy, now=161.0)
        assert not blocked2.allowed
        assert blocked2.error_code == "rate_limit_rpm"
        assert blocked2.retry_after_s == 19

    def test_keys_are_isolated(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(rpm_limit=1)

        assert enforcer.check_request("k1", policy, now=100.0).allowed
        assert not enforcer.check_request("k1", policy, now=101.0).allowed
        assert enforcer.check_request("k2", policy, now=101.0).allowed
        assert enforcer.check_request(42, policy, now=101.0).allowed


class TestTpmSlidingWindow:
    def test_tpm_limit_estimated_and_recorded_recovery(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(tpm_limit=1000)

        assert enforcer.check_request("k1", policy, estimated_tokens=400, now=100.0).allowed
        enforcer.record_tokens("k1", 600, now=100.0)
        assert enforcer.get_window_usage("k1", now=110.0) == {"rpm_used": 1, "tpm_used": 600}

        # 600 + 500 > 1000 -> blocked until t=160.0 (50s from 110.0)
        blocked = enforcer.check_request("k1", policy, estimated_tokens=500, now=110.0)
        assert not blocked.allowed
        assert blocked.status_code == 429
        assert blocked.error_code == "rate_limit_tpm"
        assert blocked.retry_after_s == 50
        # Denied TPM request must not consume RPM slot.
        assert enforcer.get_window_usage("k1", now=110.0)["rpm_used"] == 1

        # 600 + 400 == 1000 -> allowed
        assert enforcer.check_request("k1", policy, estimated_tokens=400, now=110.0).allowed
        enforcer.record_tokens("k1", 400, now=110.0)
        assert enforcer.get_window_usage("k1", now=115.0) == {"rpm_used": 2, "tpm_used": 1000}

        # At 1000/1000 even estimated_tokens=0 is blocked until oldest (t=100.0) expires at 160.0 -> 45s
        blocked_zero = enforcer.check_request("k1", policy, estimated_tokens=0, now=115.0)
        assert not blocked_zero.allowed
        assert blocked_zero.error_code == "rate_limit_tpm"
        assert blocked_zero.retry_after_s == 45

        # Request needing 800 tokens needs BOTH 600 (t=100) and 400 (t=110) to expire -> t=170.0 -> 55s
        blocked_large = enforcer.check_request("k1", policy, estimated_tokens=800, now=115.0)
        assert not blocked_large.allowed
        assert blocked_large.error_code == "rate_limit_tpm"
        assert blocked_large.retry_after_s == 55

        # At t=160.0, the 600 tokens from t=100.0 have expired, leaving 400 used.
        assert enforcer.get_window_usage("k1", now=160.0) == {"rpm_used": 1, "tpm_used": 400}
        assert enforcer.check_request("k1", policy, estimated_tokens=600, now=160.0).allowed

    def test_record_non_positive_tokens_is_ignored(self) -> None:
        enforcer = KeyPolicyEnforcer()
        enforcer.record_tokens("k1", 0, now=100.0)
        enforcer.record_tokens("k1", -50, now=100.0)
        assert enforcer.get_window_usage("k1", now=100.0) == {"rpm_used": 0, "tpm_used": 0}


class TestConcurrency:
    def test_concurrent_rpm_enforcement_is_thread_safe(self) -> None:
        enforcer = KeyPolicyEnforcer()
        policy = KeyPolicy(rpm_limit=15)
        barrier = threading.Barrier(40)
        allowed_count = 0
        denied_count = 0
        counter_lock = threading.Lock()

        def worker() -> None:
            nonlocal allowed_count, denied_count
            barrier.wait()
            decision = enforcer.check_request("shared-key", policy, now=1000.0)
            with counter_lock:
                if decision.allowed:
                    allowed_count += 1
                else:
                    denied_count += 1

        threads = [threading.Thread(target=worker) for _ in range(40)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert allowed_count == 15
        assert denied_count == 25
        assert enforcer.get_window_usage("shared-key", now=1000.0)["rpm_used"] == 15
