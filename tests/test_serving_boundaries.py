"""Prevent serving domains from acquiring reverse transport/CLI dependencies."""
import ast
from pathlib import Path

from test_serve_zako import srv
from zako_serving import configuration, conversation, http_adapter, native, service, telemetry


def test_serving_dependency_direction():
    package = Path(conversation.__file__).parent
    allowed = {
        "http_transport": set(),
        "model_discovery": set(),
        "web_access": {"access_control"},
        "totp": set(),
        "model_configs": set(),
        "access_control": {"totp", "model_configs"},
        "configuration": set(),
        "conversation": set(),
        "telemetry": set(),
        "multimodal": set(),
        "native": {"multimodal", "telemetry"},
        "service": {"configuration", "conversation", "model_configs", "native", "telemetry"},
        "operator_api": {"access_control", "model_configs", "model_discovery", "web_access"},
        "http_adapter": {"web_access", "model_discovery", "operator_api", "access_control", "conversation", "http_transport", "service", "telemetry"},
        "gateway": {"web_access", "model_discovery", "operator_api", "access_control", "configuration", "http_transport", "telemetry", "gateway_cluster", "gateway_proxy", "gateway_routes", "routing_policy", "protocol_translation", "key_policies"},
    }
    for name, dependencies in allowed.items():
        tree = ast.parse((package / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "serve_zako", name
                if node.level:
                    assert node.module in dependencies, (name, node.module)
                elif node.module and node.module.startswith("zako_serving."):
                    assert node.module.split(".")[1] in dependencies, (name, node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "serve_zako", name
                    if alias.name.startswith("zako_serving."):
                        assert alias.name.split(".")[1] in dependencies, (name, alias.name)


def test_legacy_entrypoint_exports_canonical_implementations():
    assert srv.EngineWorker is native.EngineWorker
    assert srv.ServerContext is service.ServerContext
    assert srv.MultiModelRouter is service.MultiModelRouter
    assert srv.PrefixCacheTracker is telemetry.PrefixCacheTracker
    assert srv.build_default_engine_cmd is configuration.build_default_engine_cmd
    assert srv.load_qwen4_tokenizer is conversation.load_qwen4_tokenizer
    assert srv.make_handler is http_adapter.make_handler
    assert srv.ZakoHTTPServer is http_adapter.ZakoHTTPServer
