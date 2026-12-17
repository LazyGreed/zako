"""HTTP route dispatchers for zako-gateway.

Separates health, models, admin/cluster/routing management, internal worker
lifecycle, and inference route matching from BaseHTTPRequestHandler plumbing.
"""
from __future__ import annotations

import importlib
import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, unquote

from .access_control import AccessControlError, AccessController
from .pi_setup import (
    PI_SETUP_TTL_SEC,
    build_pi_models_payload,
    consume_pi_setup_bundle,
    create_pi_setup_bundle,
)
from .gateway_cluster import (
    ClusterRouter,
    _node_from_json,
    _validate_node_updates,
)
from .model_discovery import positive_int, public_model, reconcile_model_catalog
from .operator_api import (
    handle_management_delete,
    handle_management_get,
    handle_management_patch,
    handle_management_post,
    parse_expires_at,
)
from .telemetry import collect_system_resources

_SERVING_PKG = __package__ or "zako_serving"
_key_policies = importlib.import_module(".key_policies", _SERVING_PKG)

__all__ = [
    "collect_cluster_system_resources",
    "handle_list_models",
    "handle_cluster_node_update",
    "dispatch_get",
    "dispatch_patch",
    "dispatch_put",
    "dispatch_delete",
    "dispatch_post",
]


def collect_cluster_system_resources(router: ClusterRouter) -> Dict[str, Any]:
    """Snapshot gateway host resources and each worker node's latest reported telemetry."""
    host_res = collect_system_resources()
    with router._lock:
        node_entries: List[Dict[str, Any]] = []
        for node in router._nodes.values():
            if not node.enabled:
                node_status = "disabled"
            elif node.draining:
                node_status = "draining"
            elif node.healthy:
                node_status = "healthy"
            else:
                node_status = "unhealthy"
            node_models = (
                list(node.discovered_models)
                if node.discovered_models
                else list(node.models)
            )
            node_entries.append(
                {
                    "name": node.name,
                    "tier": node.tier,
                    "status": node_status,
                    "url": node.url,
                    "active_requests": node.active_requests,
                    "models": node_models,
                    "system_resources": (
                        dict(node.system_resources)
                        if isinstance(node.system_resources, dict)
                        else None
                    ),
                }
            )
    return {
        "timestamp": time.time(),
        "host": host_res,
        "nodes": node_entries,
    }


def handle_list_models(handler: Any, router: ClusterRouter, auth: Any = None) -> None:
    """Aggregate, reconcile, and scope `/v1/models` across eligible cluster nodes."""
    candidates: Dict[str, List[Dict[str, Any]]] = {}
    with router._lock:
        nodes = [
            n
            for n in router._nodes.values()
            if n.enabled and n.healthy and not n.draining and not n.operator_hold
        ]
    for node in nodes:
        entries = [
            v
            for k, v in node.discovered_metadata.items()
            if not node.discovered_models or k in node.discovered_models
        ]
        if not entries:
            entries = router.fetch_live_models(node)
        if not entries:
            entries = [
                {"id": mid, "metadata_source": "node_advertisement"}
                for mid in node.discovered_models or node.models
                if mid != "*"
            ]
        for entry in entries:
            if not entry:
                continue
            mid = entry.get("id")
            if (
                not isinstance(mid, str)
                or not mid
                or mid == "*"
                or not node.supports_model(mid)
                or (node.discovered_models and mid not in node.discovered_models)
            ):
                continue
            ctx = positive_int(entry.get("context_window"))
            model_limit = node.concurrency_limit(mid)
            entry_slots = (
                positive_int(entry.get("execution_slots"))
                or positive_int(entry.get("max_concurrent"))
                or model_limit
            )
            eff_slots = min(entry_slots, model_limit)
            entry = {
                **entry,
                "context_window": min(ctx, node.max_ctx) if ctx else node.max_ctx,
                "execution_slots": eff_slots,
                "max_concurrent": eff_slots,
                "max_queue": (
                    entry.get("max_queue")
                    if type(entry.get("max_queue")) is int
                    else node.max_queue
                ),
                "available_slots": max(0, eff_slots - node.active_requests),
                "metadata_source": entry.get("metadata_source", "worker"),
                "routing_eligible": True,
            }
            scoped = public_model(entry, auth)
            if scoped is not None:
                candidates.setdefault(mid, []).append(scoped)

    merged = []
    for _mid, entries in sorted(candidates.items()):
        best = max(
            entries,
            key=lambda e: (e.get("context_window") or 0, e.get("max_output_tokens") or 0),
        )
        total_slots = sum(
            positive_int(e.get("max_concurrent")) or positive_int(e.get("execution_slots")) or 0
            for e in entries
        )
        avail_slots = sum(max(0, int(e.get("available_slots") or 0)) for e in entries)
        if total_slots > 0:
            avail_slots = min(avail_slots, total_slots)
        best = dict(best, worker_count=len(entries), available_slots=avail_slots)
        if auth is not None:
            best["available_slots"] = min(best["available_slots"], auth.eff_max_concurrent)
            if isinstance(best.get("limits"), dict):
                limits = dict(best["limits"])
                if total_slots > 0:
                    limits["max_concurrent_requests"] = min(
                        auth.eff_max_concurrent, total_slots
                    )
                ctx_win = positive_int(best.get("context_window"))
                if ctx_win is not None:
                    limits["max_context_tokens"] = min(auth.eff_max_ctx, ctx_win)
                best["limits"] = limits
        merged.append(best)
    handler._send_json(200, {"object": "list", "data": merged})


def handle_cluster_node_update(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
) -> bool:
    """Handle `PATCH`/`PUT /admin/api/cluster/nodes/<name>`."""
    if not path.startswith("/admin/api/cluster/nodes/"):
        return False
    raw_name = path[len("/admin/api/cluster/nodes/") :]
    if not raw_name or "/" in raw_name:
        return False
    actor = handler._require_admin()
    if actor is None:
        return True
    name = unquote(raw_name)
    existing = router.get_node(name)
    if existing is None:
        handler._send_error(
            404,
            f"Node '{name}' not found",
            "invalid_request_error",
            "node_not_found",
        )
        return True
    body = handler._read_json_object()
    if body is None:
        return True
    try:
        cleaned = _validate_node_updates(body)
    except ValueError as exc:
        handler._send_error(400, str(exc), "invalid_request_error", "invalid_node")
        return True
    old_draining = existing.draining
    if access_controller is not None:
        persisted = access_controller.set_node_policy(
            name,
            cleaned,
            strict_policy_bounds=False,
            actor_id=actor.user_id,
            actor_name=actor.username,
            event_type="node.updated",
        )
        updated_node = router.set_node_policy(name, persisted)
    else:
        updated_node = router.update_node(name, cleaned)
    if updated_node is None:
        handler._send_error(
            404,
            f"Node '{name}' not found",
            "invalid_request_error",
            "node_not_found",
        )
        return True
    if "draining" in cleaned and bool(cleaned["draining"]) != old_draining:
        router.forward_drain_to_node(name, draining=bool(cleaned["draining"]))
    handler._send_json(200, {"ok": True, "node": updated_node})
    return True


def dispatch_get(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
    query_str: str,
) -> None:
    """Route all gateway `GET` endpoints."""
    if handle_management_get(
        handler,
        access_controller,
        path,
        query_str,
        observed_models_fn=router.collect_observed_models,
        system_resources_fn=lambda: {
            "host": (sr := collect_cluster_system_resources(router))["host"],
            "nodes": sr["nodes"],
        },
        router=router,
    ):
        return

    if path in ("/health", "/v1/health"):
        status = router.get_cluster_status()
        healthy_nodes = status["healthy_nodes"]
        total_nodes = status["total_nodes"]
        is_ok = healthy_nodes >= 1 or total_nodes == 0
        handler._send_json(
            200 if is_ok else 503,
            {
                "status": "ok" if is_ok else "degraded",
                "role": "gateway",
                "healthy_nodes": healthy_nodes,
                "total_nodes": total_nodes,
            },
        )
        return

    if path == "/admin/api/system-resources":
        if handler._require_admin() is None:
            return
        handler._send_json(200, collect_cluster_system_resources(router))
        return

    if path == "/admin/api/cluster/schedules":
        if handler._require_admin() is None:
            return
        with router._lock:
            targets = []
            for node in router._nodes.values():
                node_models = (
                    list(node.discovered_models)
                    if node.discovered_models
                    else [m for m in node.models if m != "*"]
                )
                targets.append({
                    "node_name": node.name,
                    "healthy": bool(node.healthy and node.enabled and not node.draining),
                    "models": node_models,
                })
        handler._send_json(
            200,
            {
                "schedules": router.get_warm_schedules_status(),
                "available_targets": targets,
            },
        )
        return

    if path == "/admin/api/cluster":
        if handler._require_admin() is None:
            return
        cluster_status = router.get_cluster_status()
        observed_map = router.collect_observed_models()
        cluster_status["observed_models"] = [
            dict(v) for _, v in sorted(observed_map.items())
        ]
        if access_controller is not None:
            reconciled = reconcile_model_catalog(
                access_controller.list_model_configs(),
                observed_map,
            )
            cluster_status["config_drift"] = reconciled["config_drift"]
            cluster_status["unplanned_models"] = reconciled["unplanned_models"]
        handler._send_json(200, cluster_status)
        return

    if path == "/admin/api/routing/groups":
        if handler._require_admin() is None:
            return
        handler._send_json(200, {"groups": router.routing_groups.list_groups()})
        return

    if path == "/admin/api/routing/decisions":
        if handler._require_admin() is None:
            return
        qs = parse_qs(query_str)
        raw_limit = (qs.get("limit") or ["100"])[0]
        try:
            limit = max(1, min(1000, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 100
        handler._send_json(
            200,
            {
                "decisions": router.routing_log.list_recent(limit),
                "sticky": router.sticky_sessions.stats(),
                "cooldowns": router.cooldowns.all_statuses(),
            },
        )
        return

    if path.startswith("/v1/pi-setup/"):
        token = path[len("/v1/pi-setup/"):]
        if token and "/" not in token:
            bundle = consume_pi_setup_bundle(unquote(token))
            if bundle is None:
                handler._send_error(
                    404,
                    "Pi setup bundle not found, expired, or already used",
                    "invalid_request_error",
                    "not_found",
                )
                return
            handler._send_json(200, bundle)
            return

    if path in ("/v1/models", "/models"):
        auth = None
        if access_controller is not None and access_controller.is_auth_enabled():
            auth = handler._authenticate_inference()
            if auth is None:
                return
        handle_list_models(handler, router, auth)
        return

    handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")


def dispatch_patch(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
) -> None:
    """Route all gateway `PATCH` endpoints."""
    if path.startswith("/admin/api/keys/") and path.endswith("/policy"):
        raw_kid = path[len("/admin/api/keys/") : -len("/policy")]
        if raw_kid and "/" not in raw_kid:
            if handler._require_admin() is None:
                return
            assert access_controller is not None
            key_id = unquote(raw_kid)
            body = handler._read_json_object()
            if body is None:
                return
            policy_raw = body["policy"] if "policy" in body else body
            if policy_raw is not None and not isinstance(policy_raw, dict):
                handler._send_error(
                    400,
                    "Field 'policy' must be a JSON object or null",
                    "invalid_request_error",
                    "invalid_policy",
                )
                return
            try:
                validated = _key_policies.validate_key_policy(policy_raw)
            except ValueError as exc:
                handler._send_error(400, str(exc), "invalid_request_error", "invalid_policy")
                return
            updated = access_controller.update_api_key_policy(key_id, policy_raw)
            if not updated:
                handler._send_error(
                    404,
                    f"API key '{key_id}' not found",
                    "invalid_request_error",
                    "key_not_found",
                )
                return
            handler._send_json(
                200,
                {"ok": True, "policy": _key_policies.policy_to_dict(validated)},
            )
            return

    if handle_management_patch(
        handler,
        access_controller,
        path,
        on_model_config_updated=router.set_model_policy,
    ):
        return
    if handle_cluster_node_update(handler, router, access_controller, path):
        return
    handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")


def _upsert_routing_group(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    name: str,
    body: Dict[str, Any],
) -> None:
    try:
        group = router.routing_groups.set_group(
            name,
            members=body.get("members") or [],
            strategy=str(body.get("strategy") or "priority"),
            description=str(body.get("description") or ""),
        )
        if access_controller is not None:
            access_controller.upsert_routing_group(
                name,
                group["members"],
                strategy=group["strategy"],
                description=group["description"],
            )
    except ValueError as exc:
        handler._send_error(400, str(exc), "invalid_request_error", "invalid_routing_group")
        return
    handler._send_json(200, {"ok": True, "group": group})


def _upsert_warm_schedule(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    node_name: str,
    model_id: str,
    body: Dict[str, Any],
) -> None:
    if access_controller is None:
        handler._send_error(
            503,
            "Access controller is not configured",
            "server_error",
            "unavailable",
        )
        return
    try:
        saved = access_controller.upsert_warm_schedule(node_name, model_id, body)
    except AccessControlError as exc:
        handler._send_error(
            exc.http_status,
            str(exc),
            "invalid_request_error",
            exc.error_code,
        )
        return
    router.trigger_warm_schedule_reconcile(
        node_name=saved["node_name"],
        model_id=saved["model_id"],
        reset_phase=True,
    )
    enriched = next(
        (
            item
            for item in router.get_warm_schedules_status()
            if item["node_name"] == saved["node_name"]
            and item["model_id"] == saved["model_id"]
        ),
        saved,
    )
    handler._send_json(200, {"ok": True, "schedule": enriched})


def dispatch_put(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
) -> None:
    """Route all gateway `PUT` endpoints."""
    if path.startswith("/admin/api/cluster/schedules/"):
        rest = path[len("/admin/api/cluster/schedules/") :]
        if "/" in rest:
            raw_node, raw_model = rest.split("/", 1)
            if raw_node and raw_model:
                if handler._require_admin() is None:
                    return
                body = handler._read_json_object()
                if body is None:
                    return
                _upsert_warm_schedule(
                    handler,
                    router,
                    access_controller,
                    unquote(raw_node),
                    unquote(raw_model),
                    body,
                )
                return

    if path.startswith("/admin/api/routing/groups/"):
        raw_name = path[len("/admin/api/routing/groups/") :]
        if raw_name and "/" not in raw_name:
            if handler._require_admin() is None:
                return
            body = handler._read_json_object()
            if body is None:
                return
            _upsert_routing_group(handler, router, access_controller, unquote(raw_name), body)
            return

    if handle_cluster_node_update(handler, router, access_controller, path):
        return
    handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")


def dispatch_delete(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
) -> None:
    """Route all gateway `DELETE` endpoints."""
    if handle_management_delete(handler, access_controller, path):
        return

    if path.startswith("/admin/api/routing/groups/"):
        raw_name = path[len("/admin/api/routing/groups/") :]
        if raw_name and "/" not in raw_name:
            if handler._require_admin() is None:
                return
            name = unquote(raw_name)
            deleted_mem = router.routing_groups.delete_group(name)
            deleted_db = (
                access_controller.delete_routing_group(name)
                if access_controller is not None
                else False
            )
            if not (deleted_mem or deleted_db):
                handler._send_error(
                    404,
                    f"Routing group '{name}' not found",
                    "invalid_request_error",
                    "routing_group_not_found",
                )
                return
            handler._send_json(200, {"ok": True})
            return

    if path.startswith("/admin/api/cluster/schedules/"):
        rest = path[len("/admin/api/cluster/schedules/") :]
        if "/" in rest:
            raw_node, raw_model = rest.split("/", 1)
            if raw_node and raw_model:
                if handler._require_admin() is None:
                    return
                if access_controller is None:
                    handler._send_error(
                        503,
                        "Access controller is not configured",
                        "server_error",
                        "unavailable",
                    )
                    return
                node_name = unquote(raw_node)
                model_id = unquote(raw_model)
                if not access_controller.delete_warm_schedule(node_name, model_id):
                    handler._send_error(
                        404,
                        f"Warm schedule '{node_name}/{model_id}' not found",
                        "invalid_request_error",
                        "schedule_not_found",
                    )
                    return
                router.reset_warm_schedule_policy(node_name, model_id)
                handler._send_json(
                    200,
                    {"deleted": True, "node_name": node_name, "model_id": model_id},
                )
                return

    if path.startswith("/admin/api/cluster/nodes/"):
        raw_name = path[len("/admin/api/cluster/nodes/") :]
        if raw_name and "/" not in raw_name:
            if handler._require_admin() is None:
                return
            name = unquote(raw_name)
            if not router.remove_node(name):
                handler._send_error(
                    404,
                    f"Node '{name}' not found",
                    "invalid_request_error",
                    "node_not_found",
                )
                return
            handler._send_json(200, {"deleted": True, "name": name})
            return

    handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")


def _handle_post_admin_key(handler: Any, access_controller: Optional[AccessController]) -> None:
    if handler._require_admin() is None:
        return
    body = handler._read_json_object()
    if body is None:
        return
    assert access_controller is not None
    raw_uid = body.get("user_id")
    if not isinstance(raw_uid, str) or not raw_uid.strip():
        handler._send_error(
            400,
            "Field 'user_id' must be a non-empty string",
            "invalid_request_error",
            "invalid_request",
        )
        return
    expires_at = parse_expires_at(body.get("expires_at"))
    policy_raw = body.get("policy")
    if policy_raw is not None and not isinstance(policy_raw, dict):
        handler._send_error(
            400,
            "Field 'policy' must be a JSON object",
            "invalid_request_error",
            "invalid_policy",
        )
        return
    if policy_raw is not None:
        try:
            _key_policies.validate_key_policy(policy_raw)
        except ValueError as exc:
            handler._send_error(400, str(exc), "invalid_request_error", "invalid_policy")
            return
    created_key = access_controller.create_key(
        user_id=raw_uid.strip(),
        name=body.get("name", "default"),
        expires_at=expires_at,
        policy=policy_raw,
    )
    handler._send_json(201, created_key)


def _handle_post_admin_cluster(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
) -> bool:
    if path == "/admin/api/operations/node-policy":
        if handler._require_super_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        name = body.get("node")
        if not isinstance(name, str) or not name or len(name) > 128:
            raise AccessControlError(
                "Valid node name required",
                http_status=400,
                error_code="invalid_node_policy",
            )
        assert access_controller is not None
        if router.get_node(name) is None and name not in access_controller.list_node_policies():
            raise AccessControlError("Unknown node", http_status=404, error_code="node_not_found")
        policy = access_controller.set_node_policy(
            name, {k: v for k, v in body.items() if k != "node"}
        )
        node = router.set_node_policy(name, policy)
        handler._send_json(200, {"node": node, "policy": policy})
        return True

    if path == "/admin/api/cluster/schedules":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        node_name = str(body.get("node_name") or "").strip()
        model_id = str(body.get("model_id") or "").strip()
        _upsert_warm_schedule(handler, router, access_controller, node_name, model_id, body)
        return True

    if path == "/admin/api/cluster/nodes":
        if handler._require_admin() is None:
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        try:
            node = _node_from_json(body)
            added = router.add_node(node)
        except ValueError as exc:
            handler._send_error(400, str(exc), "invalid_request_error", "invalid_node")
            return True
        handler._send_json(201, added)
        return True

    if path.startswith("/admin/api/cluster/nodes/") and path.endswith("/drain"):
        raw_name = path[len("/admin/api/cluster/nodes/") : -len("/drain")]
        if raw_name and "/" not in raw_name:
            if handler._require_admin() is None:
                return True
            name = unquote(raw_name)
            body = (
                handler._read_json_object()
                if int(handler.headers.get("Content-Length") or "0") > 0
                else {}
            )
            if body is None:
                return True
            if "draining" in body:
                draining_flag = bool(body["draining"])
            else:
                existing_node = router.get_node(name)
                if existing_node is None:
                    handler._send_error(
                        404,
                        f"Node '{name}' not found",
                        "invalid_request_error",
                        "node_not_found",
                    )
                    return True
                draining_flag = not existing_node.draining
            updated_node = router.drain_node(name, draining=draining_flag)
            if updated_node is None:
                handler._send_error(
                    404,
                    f"Node '{name}' not found",
                    "invalid_request_error",
                    "node_not_found",
                )
                return True
            if access_controller is not None:
                existing_pol = access_controller.list_node_policies().get(name)
                if existing_pol is not None and existing_pol.get("draining") is not None:
                    access_controller.set_node_policy(
                        name,
                        {"draining": draining_flag},
                        strict_policy_bounds=False,
                    )
            worker_forwarded, worker_status = router.forward_drain_to_node(
                name, draining=draining_flag
            )
            handler._send_json(
                200,
                {
                    "draining": updated_node["draining"],
                    "active_requests": updated_node["active_requests"],
                    "worker_forwarded": worker_forwarded,
                    "worker_status": worker_status,
                    "node": updated_node,
                },
            )
            return True

    if path.startswith("/admin/api/cluster/nodes/") and (
        path.endswith("/unload") or path.endswith("/warm")
    ):
        action = "unload" if path.endswith("/unload") else "warm"
        suffix = "/" + action
        inner = path[len("/admin/api/cluster/nodes/") : -len(suffix)]
        marker = "/models/"
        if marker in inner:
            raw_name, raw_model = inner.split(marker, 1)
            if raw_name and "/" not in raw_name and raw_model:
                if handler._require_admin() is None:
                    return True
                name = unquote(raw_name)
                model_id = unquote(raw_model)
                if router.get_node(name) is None:
                    handler._send_error(
                        404,
                        f"Node '{name}' not found",
                        "invalid_request_error",
                        "node_not_found",
                    )
                    return True
                body = (
                    handler._read_json_object()
                    if int(handler.headers.get("Content-Length") or "0") > 0
                    else {}
                )
                if body is None:
                    return True
                force = bool(body.get("force", False)) if isinstance(body, dict) else False
                ok, worker_status, worker_resp = router.forward_model_lifecycle_to_node(
                    name,
                    model_id,
                    action,
                    force=force,
                )
                updated_node = router.get_node(name)
                node_dict = router._serialize_node(updated_node) if updated_node is not None else None
                if not ok:
                    http_status = (
                        worker_status
                        if worker_status in (400, 401, 403, 404, 409, 503)
                        else 502
                    )
                    err_obj = worker_resp.get("error") if isinstance(worker_resp, dict) else None
                    if isinstance(err_obj, dict):
                        err_msg = str(err_obj.get("message") or f"Worker {action} failed")
                        err_code = str(err_obj.get("code") or f"worker_{action}_failed")
                    elif isinstance(err_obj, str) and err_obj:
                        err_msg = err_obj
                        err_code = f"worker_{action}_failed"
                    else:
                        err_msg = f"Worker {action} failed"
                        err_code = f"worker_{action}_failed"
                    handler._send_json(
                        http_status,
                        {
                            "ok": False,
                            "action": action,
                            "node_name": name,
                            "model": model_id,
                            "worker_status": worker_status,
                            "worker_response": worker_resp,
                            "node": node_dict,
                            "error": {
                                "message": err_msg,
                                "type": "conflict_error" if http_status == 409 else "server_error",
                                "code": err_code,
                            },
                        },
                    )
                    return True
                handler._send_json(
                    200,
                    {
                        "ok": True,
                        "action": action,
                        "node_name": name,
                        "model": model_id,
                        "status": (
                            worker_resp.get("status")
                            if isinstance(worker_resp, dict) and worker_resp.get("status")
                            else ("unloaded" if action == "unload" else "loaded")
                        ),
                        "engine_state": (
                            worker_resp.get("engine_state")
                            if isinstance(worker_resp, dict)
                            else None
                        ),
                        "engine_loaded": (
                            worker_resp.get("engine_loaded")
                            if isinstance(worker_resp, dict)
                            else None
                        ),
                        "worker_status": worker_status,
                        "worker_response": worker_resp,
                        "node": node_dict,
                    },
                )
                return True

    if path == "/admin/api/cluster/probe":
        if handler._require_admin() is None:
            return True
        handler._send_json(200, {"nodes": router.probe_all()})
        return True

    return False


def _handle_post_internal_cluster(handler: Any, router: ClusterRouter, path: str) -> bool:
    if path == "/internal/cluster/register":
        if not handler._require_worker_secret():
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        try:
            node = _node_from_json(body)
            if isinstance(body.get("radix_kv"), dict):
                node.apply_radix_update(body["radix_kv"])
            registered_node = router.register_node(node)
        except ValueError as exc:
            handler._send_error(400, str(exc), "invalid_request_error", "invalid_node")
            return True
        handler._send_json(200, {"registered": True, "node": registered_node})
        return True

    if path == "/internal/cluster/heartbeat":
        if not handler._require_worker_secret():
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        name = str(body.get("name") or "").strip()
        if not name:
            handler._send_error(
                400, "Field 'name' is required", "invalid_request_error", "invalid_request"
            )
            return True
        hb_models = body.get("models")
        if hb_models is not None and not isinstance(hb_models, list):
            handler._send_error(
                400,
                "Field 'models' must be a list of strings",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        hb_sys_res = body.get("system_resources")
        if hb_sys_res is not None and not isinstance(hb_sys_res, dict):
            handler._send_error(
                400,
                "Field 'system_resources' must be an object",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        hb_model_slots = body.get("model_slots")
        if hb_model_slots is not None and not isinstance(hb_model_slots, dict):
            handler._send_error(
                400,
                "Field 'model_slots' must be an object",
                "invalid_request_error",
                "invalid_request",
            )
            return True
        updated_node = router.heartbeat_node(
            name,
            active_requests=body.get("active_requests"),
            queue_depth=body.get("queue_depth"),
            max_concurrent=body.get("max_concurrent"),
            execution_slots=body.get("execution_slots"),
            max_memory_gib=body.get("max_memory_gib"),
            max_queue=body.get("max_queue"),
            model_slots=hb_model_slots,
            vram_total_mib=body.get("vram_total_mib"),
            vram_free_mib=body.get("vram_free_mib"),
            ram_available_mib=body.get("ram_available_mib"),
            models=hb_models,
            draining=body.get("draining"),
            system_resources=hb_sys_res,
            radix_kv=body.get("radix_kv") if isinstance(body.get("radix_kv"), dict) else None,
        )
        if updated_node is None:
            handler._send_error(
                404, f"Node '{name}' not found", "invalid_request_error", "node_not_found"
            )
            return True
        handler._send_json(200, {"ok": True, "node": updated_node})
        return True

    if path == "/internal/cluster/radix_delta":
        if not handler._require_worker_secret():
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        name = str(body.get("name") or "").strip()
        if not name:
            handler._send_error(
                400, "Field 'name' is required", "invalid_request_error", "invalid_request"
            )
            return True
        radix_kv = body.get("radix_kv")
        if not isinstance(radix_kv, dict):
            handler._send_error(
                400, "Field 'radix_kv' must be an object", "invalid_request_error", "invalid_request"
            )
            return True
        if not router.update_node_radix_telemetry(name, radix_kv):
            handler._send_error(
                404, f"Node '{name}' not found", "invalid_request_error", "node_not_found"
            )
            return True
        handler._send_json(200, {"ok": True})
        return True

    if path == "/internal/cluster/drain":
        if not handler._require_worker_secret():
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        name = str(body.get("name") or "").strip()
        if not name:
            handler._send_error(
                400, "Field 'name' is required", "invalid_request_error", "invalid_request"
            )
            return True
        draining_flag = bool(body.get("draining", True))
        updated_node = router.drain_node(name, draining=draining_flag)
        if updated_node is None:
            handler._send_error(
                404, f"Node '{name}' not found", "invalid_request_error", "node_not_found"
            )
            return True
        handler._send_json(
            200,
            {
                "draining": updated_node["draining"],
                "active_requests": updated_node["active_requests"],
                "node": updated_node,
            },
        )
        return True

    if path == "/internal/cluster/deregister":
        if not handler._require_worker_secret():
            return True
        body = handler._read_json_object()
        if body is None:
            return True
        name = str(body.get("name") or "").strip()
        if not name:
            handler._send_error(
                400, "Field 'name' is required", "invalid_request_error", "invalid_request"
            )
            return True
        removed = router.remove_node(name)
        handler._send_json(200, {"deregistered": removed, "name": name})
        return True

    return False


def _handle_post_inference(
    path: str,
    query_str: str,
    proxy_fn: Callable[..., None],
) -> bool:
    if path in ("/v1/chat/completions", "/v1/completions"):
        proxy_fn(path, protocol="openai", query_str=query_str)
        return True
    if path == "/v1/messages":
        proxy_fn("/v1/chat/completions", protocol="anthropic", query_str=query_str)
        return True
    if path == "/v1/responses":
        proxy_fn("/v1/chat/completions", protocol="responses", query_str=query_str)
        return True
    if path.startswith("/v1beta/models/") and (
        path.endswith(":generateContent") or path.endswith(":streamGenerateContent")
    ):
        is_gem_stream = path.endswith(":streamGenerateContent")
        suffix = ":streamGenerateContent" if is_gem_stream else ":generateContent"
        raw_model_part = path[len("/v1beta/models/") : -len(suffix)]
        if raw_model_part and "/" not in raw_model_part:
            proxy_fn(
                "/v1/chat/completions",
                protocol="gemini",
                query_str=query_str,
                gemini_model=unquote(raw_model_part),
                gemini_stream=is_gem_stream,
            )
            return True
    return False


def dispatch_post(
    handler: Any,
    router: ClusterRouter,
    access_controller: Optional[AccessController],
    path: str,
    query_str: str,
    *,
    proxy_fn: Callable[..., None],
) -> None:
    """Route all gateway `POST` endpoints."""
    if path == "/admin/api/pi-setup/bundle":
        if handler._require_admin() is None:
            return
        body = handler._read_json_object()
        if body is None:
            return
        try:
            payload = build_pi_models_payload(body)
        except ValueError as exc:
            handler._send_error(400, str(exc), "invalid_request_error", "bad_request")
            return
        token, expires_at = create_pi_setup_bundle(payload)
        handler._send_json(
            200,
            {
                "token": token,
                "path": f"/v1/pi-setup/{token}",
                "expires_in_sec": int(PI_SETUP_TTL_SEC),
                "expires_at": expires_at,
            },
        )
        return

    if path == "/admin/api/keys":
        _handle_post_admin_key(handler, access_controller)
        return

    if path == "/admin/api/routing/groups":
        if handler._require_admin() is None:
            return
        body = handler._read_json_object()
        if body is None:
            return
        _upsert_routing_group(
            handler, router, access_controller, str(body.get("name") or "").strip(), body
        )
        return

    if path.startswith("/admin/api/cluster/nodes/") and path.endswith("/cooldown/clear"):
        raw_name = path[len("/admin/api/cluster/nodes/") : -len("/cooldown/clear")]
        if raw_name and "/" not in raw_name:
            if handler._require_admin() is None:
                return
            name = unquote(raw_name)
            if router.get_node(name) is None:
                handler._send_error(
                    404,
                    f"Node '{name}' not found",
                    "invalid_request_error",
                    "node_not_found",
                )
                return
            router.cooldowns.clear(name)
            handler._send_json(
                200,
                {"ok": True, "cooldown": router.cooldowns.status(name)},
            )
            return

    if handle_management_post(
        handler,
        access_controller,
        path,
        server_label="gateway",
        on_model_config_updated=router.set_model_policy,
    ):
        return

    if _handle_post_admin_cluster(handler, router, access_controller, path):
        return
    if _handle_post_internal_cluster(handler, router, path):
        return
    if path in ("/v1/audio/transcriptions", "/audio/transcriptions"):
        _gateway_proxy = importlib.import_module(".gateway_proxy", _SERVING_PKG)
        _gateway_proxy.handle_audio_transcription_proxy(
            handler,
            router,
            access_controller,
            query_str=query_str,
            upstream_timeout_s=float(getattr(handler, "_upstream_timeout_s", 120.0)),
            worker_secret=str(getattr(handler, "_effective_worker_secret", "") or ""),
        )
        return
    if _handle_post_inference(path, query_str, proxy_fn):
        return

    handler._send_error(404, f"Not found: {path}", "invalid_request_error", "not_found")
