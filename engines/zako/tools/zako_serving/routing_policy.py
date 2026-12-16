"""Thread-safe routing policy primitives for zako-gateway.

Inspired by yetone/magpie and BerriAI/litellm. Pure Python stdlib with zero
dependencies on gateway or http_adapter so routing policy state can be tested
and composed independently.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import threading
import time
from typing import Any, Iterable, Sequence

VALID_GROUP_STRATEGIES: frozenset[str] = frozenset({"priority", "round_robin"})


# ---------------------------------------------------------------------------
# 1. RoutingGroupRegistry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RoutingGroup:
    name: str
    members: tuple[str, ...]
    strategy: str = "priority"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "members": list(self.members),
            "strategy": self.strategy,
            "description": self.description,
        }


def _normalize_members(members: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in members:
        item = str(raw).strip()
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return tuple(cleaned)


class RoutingGroupRegistry:
    """Thread-safe registry for virtual model routing groups.

    Supports priority and round-robin ordering plus recursive resolution of
    nested groups with cycle detection.
    """

    def __init__(self, groups: dict[str, dict[str, Any]] | None = None) -> None:
        self._lock = threading.RLock()
        self._groups: dict[str, _RoutingGroup] = {}
        self._rr_cursors: dict[str, int] = {}
        if groups:
            self.load_groups(groups)

    def _build_group(
        self,
        name: str,
        members: Sequence[str] | Iterable[str],
        strategy: str = "priority",
        description: str = "",
    ) -> _RoutingGroup:
        group_name = str(name).strip()
        if not group_name:
            raise ValueError("Routing group name must not be empty")
        strat = str(strategy).strip().lower()
        if strat not in VALID_GROUP_STRATEGIES:
            raise ValueError(
                f"Invalid routing strategy {strategy!r}; expected one of "
                f"{sorted(VALID_GROUP_STRATEGIES)}"
            )
        normalized = _normalize_members(members)
        return _RoutingGroup(
            name=group_name,
            members=normalized,
            strategy=strat,
            description=str(description),
        )

    def set_group(
        self,
        name: str,
        members: Sequence[str] | Iterable[str],
        strategy: str = "priority",
        description: str = "",
    ) -> dict[str, Any]:
        group = self._build_group(
            name=name,
            members=members,
            strategy=strategy,
            description=description,
        )
        with self._lock:
            self._groups[group.name] = group
            self._rr_cursors[group.name] = 0
            return group.to_dict()

    def delete_group(self, name: str) -> bool:
        group_name = str(name).strip()
        with self._lock:
            removed = self._groups.pop(group_name, None)
            self._rr_cursors.pop(group_name, None)
            return removed is not None

    def get_group(self, name: str) -> dict[str, Any] | None:
        group_name = str(name).strip()
        with self._lock:
            group = self._groups.get(group_name)
            return group.to_dict() if group is not None else None

    def list_groups(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {name: group.to_dict() for name, group in self._groups.items()}

    def load_groups(self, groups: dict[str, dict[str, Any]]) -> None:
        validated: dict[str, _RoutingGroup] = {}
        for name, spec in groups.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Routing group {name!r} spec must be a dict")
            validated[str(name).strip()] = self._build_group(
                name=name,
                members=spec.get("members", ()),
                strategy=spec.get("strategy", "priority"),
                description=spec.get("description", ""),
            )
        with self._lock:
            self._groups = validated
            self._rr_cursors = {name: 0 for name in validated}

    def resolve_candidates(self, model_id: str) -> list[str]:
        """Resolve a model or virtual group into deduplicated ordered candidates.

        If ``model_id`` is not a registered group, returns ``[model_id]``.
        Nested groups are recursively flattened with cycle detection. Groups
        using the ``round_robin`` strategy rotate their starting offset on each
        resolution while retaining all members as ordered fallbacks.
        """
        target = str(model_id).strip()
        if not target:
            return []

        with self._lock:
            if target not in self._groups:
                return [target]

            resolved: list[str] = []
            seen_models: set[str] = set()
            visiting_groups: set[str] = set()

            def _expand(group_name: str) -> None:
                if group_name in visiting_groups:
                    return
                group = self._groups.get(group_name)
                if group is None:
                    if group_name not in seen_models:
                        seen_models.add(group_name)
                        resolved.append(group_name)
                    return

                visiting_groups.add(group_name)
                try:
                    members = group.members
                    if group.strategy == "round_robin" and len(members) > 1:
                        cursor = self._rr_cursors.get(group_name, 0) % len(members)
                        ordered = members[cursor:] + members[:cursor]
                        self._rr_cursors[group_name] = (cursor + 1) % len(members)
                    else:
                        ordered = members

                    for member in ordered:
                        if member in self._groups:
                            _expand(member)
                        elif member not in seen_models:
                            seen_models.add(member)
                            resolved.append(member)
                finally:
                    visiting_groups.remove(group_name)

            _expand(target)
            return resolved


# ---------------------------------------------------------------------------
# 2. NodeCooldownTracker (circuit breaker)
# ---------------------------------------------------------------------------


@dataclass
class _NodeCooldownState:
    consecutive_failures: int = 0
    total_failures: int = 0
    trips: int = 0
    cooldown_until: float = 0.0
    last_error: str = ""
    last_failure_at: float | None = None
    last_success_at: float | None = None


class NodeCooldownTracker:
    """Per-node circuit breaker with exponential backoff cooldowns."""

    def __init__(
        self,
        failure_threshold: int = 3,
        base_cooldown_sec: float = 15.0,
        max_cooldown_sec: float = 300.0,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if base_cooldown_sec <= 0:
            raise ValueError("base_cooldown_sec must be > 0")
        if max_cooldown_sec < base_cooldown_sec:
            raise ValueError("max_cooldown_sec must be >= base_cooldown_sec")

        self.failure_threshold = int(failure_threshold)
        self.base_cooldown_sec = float(base_cooldown_sec)
        self.max_cooldown_sec = float(max_cooldown_sec)
        self._lock = threading.Lock()
        self._states: dict[str, _NodeCooldownState] = {}

    def _status_unlocked(
        self,
        node_name: str,
        state: _NodeCooldownState | None,
        ts: float,
    ) -> dict[str, Any]:
        if state is None:
            return {
                "node": node_name,
                "cooling_down": False,
                "remaining_sec": 0.0,
                "consecutive_failures": 0,
                "total_failures": 0,
                "trips": 0,
                "cooldown_until": 0.0,
                "last_error": "",
                "last_failure_at": None,
                "last_success_at": None,
            }
        remaining = max(0.0, state.cooldown_until - ts)
        return {
            "node": node_name,
            "cooling_down": remaining > 0.0,
            "remaining_sec": remaining,
            "consecutive_failures": state.consecutive_failures,
            "total_failures": state.total_failures,
            "trips": state.trips,
            "cooldown_until": state.cooldown_until,
            "last_error": state.last_error,
            "last_failure_at": state.last_failure_at,
            "last_success_at": state.last_success_at,
        }

    def record_failure(
        self,
        node_name: str,
        error: str = "",
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.get(node_name)
            if state is None:
                state = _NodeCooldownState()
                self._states[node_name] = state

            state.consecutive_failures += 1
            state.total_failures += 1
            state.last_error = str(error)
            state.last_failure_at = ts

            if state.consecutive_failures >= self.failure_threshold:
                state.trips += 1
                backoff = min(
                    self.base_cooldown_sec * (2 ** (state.trips - 1)),
                    self.max_cooldown_sec,
                )
                state.cooldown_until = ts + backoff

            return self._status_unlocked(node_name, state, ts)

    def record_success(self, node_name: str, now: float | None = None) -> None:
        ts = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.get(node_name)
            if state is None:
                state = _NodeCooldownState(last_success_at=ts)
                self._states[node_name] = state
                return
            state.consecutive_failures = 0
            state.trips = 0
            state.cooldown_until = 0.0
            state.last_error = ""
            state.last_success_at = ts

    def clear(self, node_name: str) -> None:
        with self._lock:
            self._states.pop(node_name, None)

    def is_cooling_down(self, node_name: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            state = self._states.get(node_name)
            if state is None:
                return False
            return state.cooldown_until > ts

    def status(self, node_name: str, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            return self._status_unlocked(node_name, self._states.get(node_name), ts)

    def all_statuses(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            return {
                node_name: self._status_unlocked(node_name, state, ts)
                for node_name, state in self._states.items()
            }


# ---------------------------------------------------------------------------
# 3. StickySessionStore (cache-TTL session affinity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _StickyEntry:
    node_name: str
    model_id: str
    expires_at: float


class StickySessionStore:
    """Thread-safe LRU + TTL store pinning session keys to backend nodes."""

    def __init__(
        self,
        default_ttl_sec: float = 300.0,
        max_entries: int = 4096,
    ) -> None:
        if default_ttl_sec <= 0:
            raise ValueError("default_ttl_sec must be > 0")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")

        self.default_ttl_sec = float(default_ttl_sec)
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _StickyEntry] = OrderedDict()
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._expired: int = 0

    def _purge_expired_unlocked(self, ts: float) -> int:
        expired_keys = [
            key for key, entry in self._entries.items() if ts >= entry.expires_at
        ]
        for key in expired_keys:
            del self._entries[key]
        self._expired += len(expired_keys)
        return len(expired_keys)

    def get(
        self,
        session_key: str,
        model_id: str | None = None,
        now: float | None = None,
    ) -> str | None:
        if not session_key:
            return None
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._entries.get(session_key)
            if entry is None:
                self._misses += 1
                return None
            if ts >= entry.expires_at:
                del self._entries[session_key]
                self._expired += 1
                self._misses += 1
                return None
            if model_id is not None and entry.model_id != model_id:
                self._misses += 1
                return None
            self._entries.move_to_end(session_key)
            self._hits += 1
            return entry.node_name

    def pin(
        self,
        session_key: str,
        node_name: str,
        model_id: str = "",
        ttl_sec: float | None = None,
        now: float | None = None,
    ) -> None:
        if not session_key or not node_name:
            return
        ts = time.time() if now is None else float(now)
        ttl = self.default_ttl_sec if ttl_sec is None else float(ttl_sec)
        with self._lock:
            if ttl <= 0:
                self._entries.pop(session_key, None)
                return
            self._entries[session_key] = _StickyEntry(
                node_name=node_name,
                model_id=model_id,
                expires_at=ts + ttl,
            )
            self._entries.move_to_end(session_key)
            if len(self._entries) > self.max_entries:
                self._purge_expired_unlocked(ts)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self._evictions += 1

    def invalidate_node(self, node_name: str) -> int:
        with self._lock:
            keys = [
                key
                for key, entry in self._entries.items()
                if entry.node_name == node_name
            ]
            for key in keys:
                del self._entries[key]
            return len(keys)

    def stats(self, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._purge_expired_unlocked(ts)
            return {
                "active_entries": len(self._entries),
                "max_entries": self.max_entries,
                "default_ttl_sec": self.default_ttl_sec,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "expired": self._expired,
            }


# ---------------------------------------------------------------------------
# 4. RoutingDecisionLog (Live Routing Inspector ring buffer)
# ---------------------------------------------------------------------------


class RoutingDecisionLog:
    """Thread-safe bounded ring buffer recording recent routing decisions."""

    def __init__(self, max_entries: int = 200) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._entries: deque[dict[str, Any]] = deque(maxlen=self.max_entries)
        self._seq: int = 0

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            stored = dict(entry)
            stored.setdefault("seq", self._seq)
            stored.setdefault("ts", time.time())
            self._entries.append(stored)
            return dict(stored)

    def list_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            recent = list(reversed(self._entries))[:limit]
            return [dict(item) for item in recent]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


__all__ = [
    "NodeCooldownTracker",
    "RoutingDecisionLog",
    "RoutingGroupRegistry",
    "StickySessionStore",
    "VALID_GROUP_STRATEGIES",
]
