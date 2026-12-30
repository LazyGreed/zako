"""Zako gateway client & read-only SEAMS Scope Reviewer (Appendix C.3)."""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExpansionProposal:
    leaf_ids: list[str]
    reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    raw_content: str = ""


class ZakoClient:
    """Minimal stdlib OpenAI-compatible client for the local Zako gateway."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8990",
        api_key: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("ZAKO_API_KEY", "")
        self.timeout_s = timeout_s

    def chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ValueError("ZAKO_API_KEY or explicit api_key is required")
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))


def _parse_expansion_json(text: str, max_leaves: int) -> tuple[list[str], str]:
    """Extract submit_boundary_expansion JSON safely; returns ([], reason) on unparseable output."""
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
    except Exception:
        return [], "unparseable_reviewer_output"
    if not isinstance(obj, dict):
        return [], "invalid_reviewer_payload"
    raw_ids = obj.get("leaf_ids", [])
    if not isinstance(raw_ids, list):
        return [], "invalid_leaf_ids"
    ids = [str(x) for x in raw_ids if isinstance(x, str)][:max_leaves]
    reason = str(obj.get("reason", "")).strip() or "reviewer_decision"
    return ids, reason


def run_scope_reviewer(
    client: ZakoClient,
    model: str,
    boundary_summary: dict[str, Any],
    evolve_report: str,
    controller_outcome: dict[str, Any],
    max_leaves: int = 3,
    max_tokens: int = 1024,
) -> ExpansionProposal:
    """Invoke the read-only SEAMS Scope Reviewer over the Zako gateway."""
    system_prompt = (
        "You are the read-only SEAMS Scope Reviewer. You CANNOT edit files or modify the workspace. "
        "Decide whether the next evolution iteration requires unfreezing 0 to "
        f"{max_leaves} currently eligible frozen atomic components into probationary scope. "
        "Only select IDs present in `eligible_frozen`. Return an empty `leaf_ids` list when the current "
        "boundary is sufficient or evidence is weak. Output ONLY a single JSON object matching:\n"
        '{"leaf_ids": ["..."], "reason": "concise evidence-backed rationale"}'
    )
    user_prompt = (
        f"Evolution report (truncated to 8,000 chars):\n{evolve_report[:8000]}\n\n"
        f"Authoritative controller outcome:\n{json.dumps(controller_outcome, indent=2)}\n\n"
        f"Authoritative current modification boundary:\n{json.dumps(boundary_summary, indent=2)}\n\n"
        f"Select 0..={max_leaves} IDs strictly from `eligible_frozen` and output ONLY the JSON object."
    )
    resp = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    content = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    usage = resp.get("usage") or {}
    leaf_ids, reason = _parse_expansion_json(content, max_leaves=max_leaves)
    return ExpansionProposal(
        leaf_ids=leaf_ids,
        reason=reason,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_tokens=int(
            usage.get("cached_tokens")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        ),
        raw_content=content,
    )
