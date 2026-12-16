"""Tests for Pi Setup one-time bundle store and admin UI wiring."""

from __future__ import annotations

import time
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

import pytest

import sys
sys.path.insert(0, str(REPO_ROOT / 'engines/zako/tools'))
from zako_serving.pi_setup import (
    build_pi_models_payload,
    consume_pi_setup_bundle,
    create_pi_setup_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_build_pi_models_payload_valid() -> None:
    payload = build_pi_models_payload(
        {
            "provider": "zako",
            "baseUrl": "https://dgx.tail00ea52.ts.net/v1",
            "apiKey": "zako_abc123",
            "api": "openai-completions",
            "models": [
                {
                    "id": "qwen4-35b-a3b",
                    "reasoning": True,
                    "thinkingLevelMap": {"low": "low", "high": "high", "xhigh": "xhigh"},
                    "input": ["text", "image"],
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                },
                {
                    "id": "gemma-4-26b-a4b-it",
                    "reasoning": True,
                    "thinkingLevelMap": {"off": "off", "low": "low", "medium": "medium", "high": "high"},
                    "input": ["text", "image"],
                    "contextWindow": 65536,
                    "maxTokens": 8192,
                },
            ],
        }
    )
    assert payload["$schema"] == "https://pi.dev/schemas/models.schema.json"
    prov = payload["providers"]["zako"]
    assert prov["baseUrl"] == "https://dgx.tail00ea52.ts.net/v1"
    assert prov["apiKey"] == "zako_abc123"
    assert prov["api"] == "openai-completions"
    assert len(prov["models"]) == 2
    assert prov["models"][0]["thinkingLevelMap"]["xhigh"] == "xhigh"
    assert prov["models"][1]["input"] == ["text", "image"]


def test_build_pi_models_payload_rejects_missing_key() -> None:
    with pytest.raises(ValueError, match="apiKey"):
        build_pi_models_payload(
            {
                "provider": "zako",
                "baseUrl": "https://dgx.tail00ea52.ts.net/v1",
                "apiKey": "",
                "models": [{"id": "qwen4-35b-a3b", "contextWindow": 131072, "maxTokens": 32768}],
            }
        )


def test_pi_setup_bundle_single_use_and_expiry() -> None:
    payload = {"providers": {"zako": {"apiKey": "zako_123"}}}
    tok, _ = create_pi_setup_bundle(payload, ttl_sec=60.0)
    assert consume_pi_setup_bundle(tok) == payload
    # Single-use: second read must return None
    assert consume_pi_setup_bundle(tok) is None

    tok_exp, _ = create_pi_setup_bundle(payload, ttl_sec=0.01)
    time.sleep(0.03)
    assert consume_pi_setup_bundle(tok_exp) is None


def test_admin_ui_has_pi_setup_view_and_asset() -> None:
    op_src = (REPO_ROOT / "engines/zako/tools/zako_serving/operator_api.py").read_text(encoding="utf-8")
    assert "/admin/admin/pi_setup.js" in op_src
    html = (REPO_ROOT / "engines/zako/tools/zako_serving/web/admin_ui.html").read_text(encoding="utf-8")
    assert 'data-view="pi-setup"' in html
    assert 'id="sec-pi-setup"' in html
    assert "/admin/admin/pi_setup.js" in html
