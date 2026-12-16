"""One-time 15-minute Pi setup bundle store and payload builder."""

from __future__ import annotations

import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

PI_SETUP_TTL_SEC = 900.0
_MAX_BUNDLES = 256
_LOCK = threading.Lock()
_BUNDLES: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def _prune_locked(now: float) -> None:
    expired = [tok for tok, (exp, _) in _BUNDLES.items() if exp <= now]
    for tok in expired:
        _BUNDLES.pop(tok, None)


def build_pi_models_payload(body: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize an admin Pi Setup request into a Pi models.json fragment."""
    provider = str(body.get("provider") or "zako").strip()
    if not provider:
        raise ValueError("provider is required")

    base_url = str(body.get("baseUrl") or "").strip()
    if not base_url:
        raise ValueError("baseUrl is required")

    api_key = str(body.get("apiKey") or "").strip()
    if not api_key:
        raise ValueError("apiKey is required")

    api = str(body.get("api") or "openai-completions").strip() or "openai-completions"

    raw_models = body.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("models must be a non-empty list")

    models: List[Dict[str, Any]] = []
    for item in raw_models:
        if not isinstance(item, dict):
            raise ValueError("each model entry must be an object")
        mid = str(item.get("id") or "").strip()
        if not mid:
            raise ValueError("each model entry requires an id")

        entry: Dict[str, Any] = {
            "id": mid,
            "reasoning": bool(item.get("reasoning", True)),
        }
        tmap = item.get("thinkingLevelMap")
        if isinstance(tmap, dict) and tmap:
            entry["thinkingLevelMap"] = {
                str(k): v for k, v in tmap.items() if isinstance(k, str)
            }
        inp = item.get("input")
        if isinstance(inp, list) and inp:
            entry["input"] = [str(x) for x in inp if str(x).strip()]
        else:
            entry["input"] = ["text"]

        try:
            ctx = int(item.get("contextWindow") or 0)
        except (TypeError, ValueError):
            ctx = 0
        if ctx <= 0:
            raise ValueError(f"model '{mid}' requires positive contextWindow")
        entry["contextWindow"] = ctx

        try:
            max_tok = int(item.get("maxTokens") or 0)
        except (TypeError, ValueError):
            max_tok = 0
        if max_tok <= 0:
            raise ValueError(f"model '{mid}' requires positive maxTokens")
        entry["maxTokens"] = min(max_tok, ctx)

        models.append(entry)

    return {
        "$schema": "https://pi.dev/schemas/models.schema.json",
        "providers": {
            provider: {
                "baseUrl": base_url,
                "apiKey": api_key,
                "api": api,
                "models": models,
            }
        },
    }


def create_pi_setup_bundle(
    payload: Dict[str, Any], *, ttl_sec: float = PI_SETUP_TTL_SEC
) -> Tuple[str, float]:
    """Store a Pi models.json payload under a single-use token with TTL."""
    now = time.time()
    expires_at = now + max(0.0, float(ttl_sec))
    token = secrets.token_urlsafe(24)
    with _LOCK:
        _prune_locked(now)
        if len(_BUNDLES) >= _MAX_BUNDLES:
            oldest = min(_BUNDLES.items(), key=lambda kv: kv[1][0])[0]
            _BUNDLES.pop(oldest, None)
        _BUNDLES[token] = (expires_at, payload)
    return token, expires_at


def consume_pi_setup_bundle(token: str) -> Optional[Dict[str, Any]]:
    """Pop and return the payload for a valid, unexpired token (single-use)."""
    tok = str(token or "").strip()
    if not tok:
        return None
    now = time.time()
    with _LOCK:
        _prune_locked(now)
        item = _BUNDLES.pop(tok, None)
    if item is None:
        return None
    expires_at, payload = item
    if expires_at <= now:
        return None
    return payload
