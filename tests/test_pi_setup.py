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
            "baseUrl": "https://zako.example.com/v1",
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
    assert prov["baseUrl"] == "https://zako.example.com/v1"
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
                "baseUrl": "https://zako.example.com/v1",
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
    for required_id in (
        "pi-generate-cmd-btn",
        "pi-provider-name",
        "pi-base-url",
        "pi-api-key",
        "pi-toggle-key-btn",
        "pi-mint-user",
        "pi-mint-label",
        "pi-mint-key-btn",
        "pi-cmd-ttl",
        "pi-install-cmd",
        "pi-copy-cmd-btn",
        "pi-copy-json-btn",
        "pi-download-json-btn",
        "pi-agent-quick-connect",
        "pi-agent-model",
        "pi-agent-copy-btn",
        "pi-agent-tabs",
        "pi-agent-hint",
        "pi-agent-snippet",
        "pi-models-list",
        "pi-models-summary",
        "pi-models-preview",
        "pi-preview-meta",
    ):
        assert f'id="{required_id}"' in html


def test_build_pi_models_payload_preserves_audio_input() -> None:
    payload = build_pi_models_payload(
        {
            "provider": "zako",
            "baseUrl": "https://zako.example.com/v1",
            "apiKey": "zako_abc123",
            "models": [
                {
                    "id": "gemma-4-12b-it",
                    "reasoning": True,
                    "input": ["text", "image", "audio"],
                    "contextWindow": 65536,
                    "maxTokens": 32768,
                },
                {
                    "id": "qwen4-35b-a3b",
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                },
            ],
        }
    )
    models = payload["providers"]["zako"]["models"]
    assert models[0]["input"] == ["text", "image", "audio"]
    assert models[1]["input"] == ["text"]


def test_pi_setup_js_capabilities_and_preview_logic() -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")

    js_path = REPO_ROOT / "engines/zako/tools/zako_serving/web/admin/pi_setup.js"
    css_text = (REPO_ROOT / "engines/zako/tools/zako_serving/web/admin_ui.css").read_text(encoding="utf-8")
    assert "align-items: stretch;" in css_text
    assert "var(--muted)" not in css_text
    assert "var(--err" not in css_text

    harness = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function makeNode(tag) {
  const attrs = new Map();
  const classes = new Set();
  const listeners = new Map();
  const node = {
    tagName: String(tag || "div").toUpperCase(),
    children: [],
    parentNode: null,
    textContent: "",
    value: "",
    type: "",
    checked: false,
    disabled: false,
    open: false,
    scrollTop: 99,
    scrollLeft: 42,
    className: "",
    style: {},
    dataset: {},
    classList: {
      add: (c) => classes.add(c),
      remove: (c) => classes.delete(c),
      toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => {
      attrs.set(k, String(v));
      if (k === "checked") node.checked = true;
      if (k === "open") node.open = true;
      if (k === "value") node.value = String(v);
      if (k === "type") node.type = String(v);
    },
    getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
    removeAttribute: (k) => {
      attrs.delete(k);
      if (k === "checked") node.checked = false;
      if (k === "open") node.open = false;
    },
    addEventListener: (ev, fn) => {
      if (!listeners.has(ev)) listeners.set(ev, []);
      listeners.get(ev).push(fn);
    },
    appendChild: (child) => {
      child.parentNode = node;
      node.children.push(child);
      return child;
    },
    removeChild: (child) => {
      const idx = node.children.indexOf(child);
      if (idx >= 0) node.children.splice(idx, 1);
      child.parentNode = null;
      return child;
    },
    replaceChild: (next, prev) => {
      const idx = node.children.indexOf(prev);
      if (idx >= 0) {
        next.parentNode = node;
        prev.parentNode = null;
        node.children[idx] = next;
      }
      return prev;
    },
    querySelectorAll: () => [],
    focus: () => {},
    get firstChild() { return node.children[0] || null; },
  };
  return node;
}

const byId = new Map();
for (const id of [
  "pi-provider-name", "pi-base-url", "pi-api-key", "pi-mint-user", "pi-mint-label",
  "pi-mint-key-btn", "pi-toggle-key-btn", "pi-generate-cmd-btn", "pi-copy-cmd-btn",
  "pi-copy-json-btn", "pi-download-json-btn", "pi-preview-copy-btn", "pi-preview-download-btn",
  "pi-agent-tabs", "pi-agent-model", "pi-agent-copy-btn", "pi-agent-snippet", "pi-agent-hint",
  "pi-models-list", "pi-models-summary", "pi-models-preview", "pi-preview-meta",
  "pi-install-cmd", "pi-cmd-ttl",
]) {
  byId.set(id, makeNode("div"));
}

const document = {
  getElementById: (id) => byId.get(id) || null,
  createElement: (tag) => makeNode(tag),
  createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
  body: makeNode("body"),
};

const state = {
  models: [
    { model_id: "gemma-4-12b-it", enabled: true, tier: "fast", quant: "nvfp4", max_ctx: 65536, max_tokens: 32768, supports_vision: true, supports_audio: true },
    { model_id: "gemma-4-26b-a4b-it", enabled: true, tier: "fast", quant: "G4FP4", max_ctx: 65536, max_tokens: 8192, supports_vision: true, supports_audio: false },
    { model_id: "qwen4-35b-a3b", enabled: true, tier: "capacity", quant: "Q4_K_M", max_ctx: 131072, max_tokens: 32768, supports_vision: false, supports_audio: false },
  ],
  summary: {
    users: [{ id: "u1", username: "admin", role: "super_admin" }],
    models: [
      { model_id: "gemma-4-12b-it", enabled: true, tier: "fast", quant: "nvfp4", max_ctx: 65536, max_tokens: 32768 },
      { model_id: "gemma-4-26b-a4b-it", enabled: true, tier: "fast", quant: "G4FP4", max_ctx: 65536, max_tokens: 8192 },
      { model_id: "qwen4-35b-a3b", enabled: true, tier: "capacity", quant: "Q4_K_M", max_ctx: 131072, max_tokens: 32768 },
    ],
  },
  cluster: { observed_models: [], nodes: [] },
};

function el(tag, props, children) {
  const n = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v === undefined || v === null) continue;
      if (k === "className") n.className = v;
      else if (k === "textContent") n.textContent = String(v);
      else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2).toLowerCase(), v);
      else if (typeof v === "boolean") { if (v) n.setAttribute(k, ""); else n.removeAttribute(k); }
      else n.setAttribute(k, String(v));
    }
  }
  if (children !== undefined && children !== null) {
    for (const c of Array.isArray(children) ? children : [children]) {
      if (c === undefined || c === null) continue;
      n.appendChild(typeof c === "string" || typeof c === "number" ? document.createTextNode(String(c)) : c);
    }
  }
  return n;
}

const windowObj = {
  location: { origin: "https://zako.example.test:8990" },
  setTimeout,
  ZakoAdmin: {
    _loaded: {},
    state,
    el,
    clearNode: (n) => { n.children.length = 0; },
    fmtInt: (n) => String(n),
    normalizeUserId: (u) => u.id,
    copyText: async () => true,
    showToast: () => {},
    apiRequest: async () => ({}),
  },
};

const ctx = vm.createContext({
  window: windowObj,
  document,
  URL,
  Blob: class {},
  setInterval,
  clearInterval,
  setTimeout,
});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
windowObj.ZakoAdmin.renderPiSetup();

const previewEl = byId.get("pi-models-preview");
assert.equal(previewEl.scrollTop, 0, "preview must start at line 1 (scrollTop=0)");
assert.equal(previewEl.scrollLeft, 0);
const parsed = JSON.parse(previewEl.textContent);
const models = parsed.providers.zako.models;
assert.equal(models.length, 3);
const byModel = Object.fromEntries(models.map((m) => [m.id, m]));
assert.deepEqual(byModel["gemma-4-12b-it"].input, ["text", "image", "audio"]);
assert.deepEqual(byModel["gemma-4-26b-a4b-it"].input, ["text", "image"]);
assert.deepEqual(byModel["qwen4-35b-a3b"].input, ["text"]);
assert.equal(byId.get("pi-models-summary").textContent, "3 of 3 selected");
assert.ok(byId.get("pi-preview-meta").textContent.startsWith("3 models"));

// Also verify fallback inference when backend omits supports_vision/supports_audio
const windowObj2 = {
  ...windowObj,
  ZakoAdmin: {
    ...windowObj.ZakoAdmin,
    _loaded: {},
    state: {
      models: [
        { model_id: "gemma-4-12b-it", enabled: true, max_ctx: 65536, max_tokens: 32768 },
        { model_id: "gemma-4-26b-a4b-it", enabled: true, max_ctx: 65536, max_tokens: 8192 },
        { model_id: "qwen4-35b-a3b", enabled: true, max_ctx: 131072, max_tokens: 32768 },
      ],
      summary: { users: [], models: [] },
      cluster: { observed_models: [], nodes: [] },
    },
  },
};
const ctx2 = vm.createContext({ window: windowObj2, document, URL, Blob: class {}, setInterval, clearInterval, setTimeout });
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx2);
windowObj2.ZakoAdmin.renderPiSetup();
const parsed2 = JSON.parse(byId.get("pi-models-preview").textContent);
const byModel2 = Object.fromEntries(parsed2.providers.zako.models.map((m) => [m.id, m]));
assert.deepEqual(byModel2["gemma-4-12b-it"].input, ["text", "image", "audio"]);
assert.deepEqual(byModel2["gemma-4-26b-a4b-it"].input, ["text", "image"]);
assert.deepEqual(byModel2["qwen4-35b-a3b"].input, ["text"]);
"""
    subprocess.run([node, "-e", harness, str(js_path)], check=True, timeout=15)

