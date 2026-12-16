#!/usr/bin/env python3
"""Generate static, local serving docs from the repository's documentation."""
from __future__ import annotations
import argparse
import ast
import html
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SERVING = ROOT / "engines/zako/tools/zako_serving"
OUT = SERVING / "web/docs"
PAGES = [
    ("operations", "Administrator handbook", "docs/07-administrator.md", "Operate"),
    ("serving", "Serving and deployment", "docs/06-serving-and-clients.md", "Operate"),
    ("api", "HTTP API reference", None, "Reference"),
    ("cli", "CLI and environment", None, "Reference"),
    ("architecture", "Architecture and kernels", "docs/01-architecture.md", "Reference"),
    ("models", "Models and formats", "docs/05-models-and-formats.md", "Reference"),
    ("benchmarks", "Benchmarks and certification", "docs/04-benchmarks.md", "Evidence"),
    ("research", "Inference under constraint", "docs/09-inference-under-constraint.md", "Evidence"),
    ("provenance", "Provenance and license audit", "docs/provenance_audit.md", "Evidence"),
]
LINKS = {Path(source).name: "/docs/" + slug for slug, _, source, _ in PAGES if source}
FENCE = chr(96) * 3
DOC_ROLES = {"operations":"super_admin","serving":"admin","api":"admin","cli":"admin"}



def inline(value):
    tokens = []
    def reserve(content):
        tokens.append(content)
        return f"\x00{len(tokens)-1}\x00"
    def link(m):
        label, target = m.groups()
        parts = urlsplit(target)
        if parts.scheme and parts.scheme not in ("https", "http", "mailto"):
            return html.escape(label)
        if not parts.scheme and not target.startswith(("/", "#")):
            target = LINKS.get(Path(parts.path).name, "https://github.com/LazyGreed/zako/blob/main/docs/" + parts.path)
            if parts.fragment:
                target += "#" + parts.fragment
        return reserve('<a href="' + html.escape(target, quote=True) + '">' + html.escape(label) + "</a>")
    value = re.sub(r"\[([^\]\n]+)\]\(([^)\s]+)\)", link, value)
    value = re.sub(r"\x60([^\x60\n]+)\x60", lambda m: reserve("<code>"+html.escape(m[1])+"</code>"), value)
    value = html.escape(value)
    value = re.sub(r"\*\*([^*\n]+)\*\*", r"<strong>\1</strong>", value)
    value = re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", value)
    return re.sub(r"\x00(\d+)\x00", lambda m: tokens[int(m[1])], value)


def render_markdown(text):
    lines = text.splitlines()
    out, toc, ids = [], [], set()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith((FENCE, "~~~")):
            fence = line[:3]
            lang = line[3:].strip()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(fence):
                body.append(lines[i]); i += 1
            out.append('<div class="code-block"><div class="code-head"><span>'+html.escape(lang or "text")+'</span><button type="button" class="copy-code">Copy</button></div><pre><code>'+html.escape("\n".join(body))+"</code></pre></div>")
            i += 1
            continue
        match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if match:
            depth = len(match[1]); value = match[2]
            if depth == 1:
                i += 1
                continue
            base = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "section"
            ident = base; count = 2
            while ident in ids:
                ident = f"{base}-{count}"; count += 1
            ids.add(ident)
            toc.append((ident, re.sub(r"[*\x60]", "", value), depth))
            out.append(f'<h{depth} id="{ident}">{inline(value)} <a class="heading-link" href="#{ident}" aria-label="Link to section">#</a></h{depth}>')
            i += 1
            continue
        if line.startswith("|") and i+1<len(lines) and re.match(r"^\s*\|?\s*:?-{2,}", lines[i+1]):
            split = lambda t: [inline(x.strip()) for x in t.strip().strip("|").split("|")]
            header = split(line); i += 2; rows=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                rows.append(split(lines[i])); i+=1
            out.append('<div class="table-scroll"><table><thead><tr>'+"".join("<th>"+x+"</th>" for x in header)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+x+"</td>" for x in row)+"</tr>" for row in rows)+"</tbody></table></div>")
            continue
        if re.match(r"^(?:[-*]|\d+\.)\s+", line):
            ordered=bool(re.match(r"^\d+\.",line)); tag="ol" if ordered else "ul"; items=[]
            while i<len(lines):
                m=re.match(r"^(?:\d+\.)\s+(.+)$" if ordered else r"^[-*]\s+(.+)$", lines[i].strip())
                if not m: break
                items.append("<li>"+inline(m[1])+"</li>");i+=1
            out.append("<"+tag+">"+"".join(items)+"</"+tag+">"); continue
        if line.startswith(">"):
            out.append("<blockquote>"+inline(line.lstrip("> ").strip())+"</blockquote>");i+=1;continue
        if line in ("---","***"):
            out.append("<hr>");i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines):
            nxt=lines[i].strip()
            if not nxt or re.match(r"^(?:#{1,6}\s|[-*]\s|\d+\.\s|\||>|" + FENCE + r"|~~~|---$)",nxt):
                break
            paragraph.append(nxt);i+=1
        out.append("<p>"+inline(" ".join(paragraph))+"</p>")
    return "\n".join(out), toc


def routes_from(path):
    tree=ast.parse(path.read_text())
    result=set()
    for function in ast.walk(tree):
        if not isinstance(function,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
        name=function.name
        if name.startswith("do_"):method=name[3:]
        elif name=="_do_post_inner":method="POST"
        else:continue
        for node in ast.walk(function):
            if isinstance(node,ast.Compare) and isinstance(node.left,ast.Name) and node.left.id=="path":
                for comp in node.comparators:
                    values=comp.elts if isinstance(comp,(ast.Tuple,ast.List,ast.Set)) else [comp]
                    for val in values:
                        if isinstance(val,ast.Constant) and isinstance(val.value,str) and val.value.startswith("/"):
                            result.add((method,val.value))
            if isinstance(node,ast.If):
                calls=[c for c in ast.walk(node.test) if isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and isinstance(c.func.value,ast.Name) and c.func.value.id=="path"]
                prefix=[c.args[0].value for c in calls if c.func.attr=="startswith" and c.args and isinstance(c.args[0],ast.Constant)]
                suffix=[c.args[0].value for c in calls if c.func.attr=="endswith" and c.args and isinstance(c.args[0],ast.Constant)]
                for p in prefix:
                    result.add((method,p+"{id}"+(suffix[0] if suffix else "")))
    return result


def api_reference():
    gateway=routes_from(SERVING/"gateway.py")
    standalone=routes_from(SERVING/"http_adapter.py")
    for suffix in ("overview","sessions","audit","export"):
        gateway.add(("GET","/admin/api/operations/"+suffix));standalone.add(("GET","/admin/api/operations/"+suffix))
    for suffix in ("sessions/revoke","sessions/revoke-user"):
        gateway.add(("POST","/admin/api/operations/"+suffix));standalone.add(("POST","/admin/api/operations/"+suffix))
    intro="""# HTTP API reference

## Scope and authentication

This inventory is generated from gateway and standalone HTTP handler branches, plus the shared Operations API. Static assets are omitted. Dynamic identifiers use {id}. Worker mode narrows the standalone surface to its allowlist; do not use standalone columns as a worker exposure list.

Protected account/admin calls use the session cookie or authorized bearer key. Cluster internal routes use the worker secret header. See [administrator handbook](/docs/operations) for operator payloads and recovery.

## Route inventory

| Method | Path | Gateway | Standalone |
| --- | --- | --- | --- |
"""
    rows=[f"| {method} | {path} | {'Yes' if (method,path) in gateway else '—'} | {'Yes' if (method,path) in standalone else '—'} |" for method,path in sorted(gateway|standalone)]
    return (ROOT / "docs/08-api-reference.md").read_text() + "\n\n" + intro+"\n".join(rows)+"""

## Response handling

JSON errors normally contain error.message, error.type and error.code. 401 authentication; 403 permission; 400 malformed input; 404 unknown target; 409 conflict; 429 rate/concurrency limit; 503 unavailable; 502 upstream failure. Respect Retry-After. Streaming responses use SSE rather than a single JSON object.

## Inference requests

Use model, messages (role/content), max_tokens, stream, temperature, top_p, top_k and optional reasoning_effort. Support varies by backend. For streaming usage opt into stream_options.include_usage; include_zako_metrics requests optional Zako telemetry. Preserve tool-call IDs and tool responses. Do not blindly retry a partially delivered stream.

## Source references

This is an inventory, not an OpenAPI schema. For exact request fields and validation see [gateway.py](https://github.com/LazyGreed/zako/blob/main/engines/zako/tools/zako_serving/gateway.py), [http_adapter.py](https://github.com/LazyGreed/zako/blob/main/engines/zako/tools/zako_serving/http_adapter.py), [access_control.py](https://github.com/LazyGreed/zako/blob/main/engines/zako/tools/zako_serving/access_control.py) and [operator_api.py](https://github.com/LazyGreed/zako/blob/main/engines/zako/tools/zako_serving/operator_api.py).
"""


def cli_reference():
    result=["# CLI and environment reference","", "Defaults below are source expressions, not necessarily live values. Environment, profiles and model resolution may override them. Run the installed entry point with --help before changing production. Never put real secrets in shell history.",""]
    for filename in ("serve_gateway.py","serve_zako.py"):
        tree=ast.parse((SERVING.parent/filename).read_text())
        result += [f"## {filename}","","| Option | Default expression | Help |","| --- | --- | --- |"]
        for c in sorted((n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="add_argument"),key=lambda x:x.lineno):
            flags=[a.value for a in c.args if isinstance(a,ast.Constant) and isinstance(a.value,str)]
            if not flags:continue
            kw={k.arg:k.value for k in c.keywords if k.arg}
            default=ast.unparse(kw["default"]) if "default" in kw else "argparse default"
            if any("secret" in f or "password" in f or "admin-key" in f for f in flags):default="Environment / explicit credential"
            desc=kw.get("help");helptext=desc.value if isinstance(desc,ast.Constant) and isinstance(desc.value,str) else (ast.unparse(desc) if desc is not None else "")
            clean=lambda x:str(x).replace("|"," / ").replace("\n"," ")
            result.append("| "+clean(", ".join(flags))+" | "+clean(default)+" | "+clean(helptext)+" |")
        result.append("")
    result += ["## Deployment units","","Service files define executable, working directory, host/port, environment file and restart behavior. Override with user service drop-ins; keep credentials out of tracked templates.",""]
    for file in sorted((ROOT/"deploy").glob("*.service")):
        env=[line[len("Environment="):].split("=",1)[0] for line in file.read_text().splitlines() if line.startswith("Environment=")]
        result += [f"### {file.name}","","Documented environment names: "+", ".join(env)+". Inspect the actual local environment file without printing credentials.",""]
    return "\n".join(result)


def page_html(slug,title,body,toc):
    role_nav = [
        ("user", "user", "User guide"),
        ("admin", "admin", "Administrator guide"),
        ("super-admin", "super_admin", "Super-admin guide"),
    ]
    nav="".join(
        f'<a data-doc-role="{role}" href="/docs/{s}"{" aria-current=\"page\"" if s==slug else ""}>{label}</a>'
        for s,role,label in role_nav
    )
    for group in ("Operate","Reference","Evidence"):
        nav+=f'<h3>{group}</h3>'
        for s,t,_,g in PAGES:
            if g==group:
                current=' aria-current="page"' if s==slug else ""
                nav+=f'<a data-doc-role="{DOC_ROLES.get(s,"user")}" href="/docs/{s}"{current}>{html.escape(t)}</a>'
    toc_html="".join(f'<a class="depth-{depth}" href="#{ident}">{html.escape(label)}</a>' for ident,label,depth in toc if depth<=3)
    return f'''<!doctype html>
<html lang="en" data-theme="system"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark"><title>{html.escape(title)} · Zako Docs</title><link rel="icon" href="/favicon.svg"><script src="/theme_init.js"></script><link rel="stylesheet" href="/docs/docs.css"></head>
<body><a class="skip" href="#main">Skip to content</a><header class="docs-top"><a href="/docs" class="brand">zako<span>.</span> <small>docs</small></a><button id="docs-menu" type="button" aria-expanded="false" aria-controls="docs-nav">Contents</button><div class="docs-actions"><div id="user-menu" class="user-menu"><button id="user-menu-trigger" class="user-menu-trigger" type="button" aria-haspopup="menu" aria-expanded="false" aria-controls="user-menu-panel" title="Account &amp; appearance"><span id="user-menu-label" class="user-menu-name">Account</span><svg class="user-menu-caret" width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 4.5L6 7.5L9 4.5"/></svg></button><div id="user-menu-panel" class="user-menu-dropdown" role="menu" aria-label="Account menu" hidden><a id="user-menu-account" class="user-menu-item" href="/account" role="menuitem"><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="8" cy="5.2" r="2.7"/><path d="M2.5 13.8c.5-2.6 2.7-4.3 5.5-4.3s5 1.7 5.5 4.3"/></svg><span>My Account</span></a><a data-doc-role="admin" id="user-menu-admin" class="user-menu-item" href="/admin" role="menuitem" hidden><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M8 1.75L13 3.75v4c0 3.2-2.1 5.4-5 6.5-2.9-1.1-5-3.3-5-6.5v-4L8 1.75z"/></svg><span>Admin</span></a><a id="user-menu-playground" class="user-menu-item" href="/chat" role="menuitem"><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M2.5 3.5h11v7.5H6.5L3.5 13.5V11h-1V3.5z"/></svg><span>Playground</span></a><a id="user-menu-docs" class="user-menu-item" href="/docs" role="menuitem"><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M3 2.5h7l3 3v8H3v-11z"/><path d="M10 2.5v3h3"/><path d="M5.5 8.5h5M5.5 11h3.5"/></svg><span>Docs</span></a><div class="user-menu-appearance" role="group" aria-label="Appearance"><span class="user-menu-section-label">Appearance</span><div id="docs-theme" class="docs-theme-switch" role="group" aria-label="Appearance"><button type="button" data-theme-choice="system" aria-label="System appearance" title="System" aria-pressed="false"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/></svg></button><button type="button" data-theme-choice="light" aria-label="Light appearance" title="Light" aria-pressed="false"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg></button><button type="button" data-theme-choice="dark" aria-label="Dark appearance" title="Dark" aria-pressed="false"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg></button></div></div><div class="user-menu-divider" role="separator"></div><button id="user-menu-logout" class="user-menu-item user-menu-signout" type="button" role="menuitem" hidden><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M6 2.5H3v11h3M10.5 5l3 3-3 3M13.5 8H6"/></svg><span>Sign Out</span></button><a id="user-menu-signin" class="user-menu-item" href="/account" role="menuitem"><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><path d="M10 2.5h3v11h-3M6.5 5l3 3-3 3M9.5 8H2.5"/></svg><span>Sign In</span></a></div></div></div></header>
<div class="docs-layout"><nav id="docs-nav" aria-label="Documentation"><a class="doc-home" href="/docs">Documentation home</a>{nav}</nav>
<main id="main"><div class="doc-kicker">ZAKO / DOCUMENTATION</div><h1>{html.escape(title)}</h1>{body}<footer>Generated from repository documentation and serving interfaces. <a href="/docs">All documentation</a></footer></main>
<aside aria-label="On this page"><strong>On this page</strong>{toc_html}</aside></div><script src="/docs/docs.js"></script></body></html>
'''


ROLE_GUIDES = {
    "user": (
        "User guide",
        """# User guide

## Quickstart and API keys

Sign in to [Account](/account) to change your initial password (required on first login before API keys or inference work), enable TOTP two-factor authentication, and create one API key per tool or harness. Raw API keys are shown once on creation; store them in a secret manager or local env file rather than source control. [Playground](/chat) authenticates with your browser session rather than an API key.

## Connecting the OpenAI SDK and Pi

Point OpenAI-compatible clients at your gateway's `/v1` base URL using your personal bearer key and an exact model ID returned by `/v1/models`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://GATEWAY:8990/v1", api_key="zako-...")
resp = client.chat.completions.create(
    model="swift-qwen4-35b-a3b-q4_k_xl",
    messages=[{"role": "user", "content": "Summarize this diff."}],
    max_tokens=1024,
    stream=True,
    stream_options={"include_usage": True},
)
```

For `pi` (`~/.pi/agent/models.json`), set `thinkingLevelMap` explicitly so `xhigh` is not clamped down to `high`:

```json
{
  "providers": {
    "zako": {
      "baseUrl": "http://GATEWAY:8990/v1",
      "apiKey": "zako-...",
      "api": "openai-completions",
      "models": [
        {
          "id": "swift-qwen4-35b-a3b-q4_k_xl",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 32768,
          "thinkingLevelMap": {"off": "off", "low": "low", "high": "high", "xhigh": "xhigh"}
        }
      ]
    }
  }
}
```

## Effective quotas and context-aware routing

Query `GET /v1/models` with your bearer key before hardcoding limits. The call is non-waking (it does not load idle models) and returns only models allowed for your account, along with effective `context_window`, `max_output_tokens`, `max_concurrent`, `available_slots`, `engine_state`, and your account's `limits` object.

- **Context-aware routing:** Short-context requests (`prompt_tokens + max_tokens` within the gateway's fast threshold, `32768` by default) route to fast-tier workers (FTC default `1` slot) when available and automatically spill to high-capacity DGX workers (Qwen 4 default `131072` ctx / `32768` `max_tokens`, Gemma 4 default `65536` ctx / `8192` `max_tokens`) on larger prompts or fast-tier saturation.
- **Avoid unnecessary 503s:** Because `required_ctx` includes `max_tokens`, passing an oversized `max_tokens` can push a short prompt past a worker's `context_window`. Set `max_tokens` to what the turn actually needs.

## Stateless inference and lazy cold starts

- **Stateless serving:** Zako does not store conversation transcripts server-side. SDKs and agent harnesses must send the full `messages[]` array and preserve `tool_call_id` plus `tool` role messages across turns. After a worker restart or failover, KV state is reconstructed transparently from `messages[]`.
- **Cold-start latency:** On-demand models (for example Gemma 4 configured with `lazy_load: true` and `idle_timeout_sec: 300`) unload after 5 idle minutes. The first request after idle unload incurs a single-flight cold start (typically tens of seconds) before the first token streams; do not cancel and retry immediately during cold start, and never blindly retry a partially delivered SSE stream.

## Self-service security and key rotation

- **TOTP 2FA:** In [Account](/account), click Setup 2FA, scan the QR code, and confirm with the current 6-digit code. Wait for the next 30-second code before logging in or disabling 2FA because each accepted step is single-use.
- **Zero-downtime key rotation:** Create a replacement key in [Account](/account), update your SDK or `pi` config, verify `GET /v1/models` and a test request, then revoke the old key. Revoking an API key does not sign out your browser session.

## Client troubleshooting

| HTTP status | Likely cause | What to do |
| --- | --- | --- |
| `401` | Missing/invalid API key, expired session, or `totp_required` / `invalid_totp` | Refresh your key or sign in again; wait for the next 30s TOTP step if just used |
| `403` | `password_change_required`, disabled account, or model not in your allowlist | Complete first-login password change in [Account](/account) or check `/v1/models` |
| `404` | Unknown model ID or wrong base URL | Confirm the exact model `id` in `GET /v1/models` and include `/v1` in `base_url` |
| `429` | Account RPM/concurrency limit, login rate window, or worker queue full | Honor `Retry-After`, reduce parallel agent calls, and back off |
| `502` / `503` | Worker cold-start failure, maintenance hold, or context exceeds worker capacity | Lower `max_tokens`, retry once if no tokens streamed, or contact an administrator |

## Concurrency and context isolation

Every active execution slot allocates its own full **128K (`131,072` token)** paged KV cache — context is **never** divided across concurrent users or subagents (`128K` per slot, not `128K / slots`).

| Parameter | Behavior |
| --- | --- |
| **Per-slot context** | Full `131,072` tokens for `qwen4-35b-a3b` (`65,536` for `gemma-4-26b-a4b-it`) |
| **Parallel execution** | Scales automatically with `--max-memory-gib` (`8` slots on DGX @ `80 GiB` + `1` slot on FTC @ `14 GiB` VRAM) |
| **Subagent bursts (>10)** | Excess turns queue cleanly (`max_queue=16` per worker) while tool-calling agents interleave across active slots |
""",
    ),
    "admin": (
        "Administrator guide",
        """# Administrator guide

## Accounts, TOTP and API key lifecycle

Manage users, allowed models, quotas, keys, and live worker health in [Admin](/admin). Public self-registration is disabled; provisioned accounts start with `must_change_password = 1` and cannot mint keys or call `/v1/*` until onboarding completes.

- **TOTP enrollment and auth troubleshooting:** Users enroll via `/account` (`POST /api/me/2fa/setup` then `enable`). Each accepted 30-second step is stored in SQLite (`totp_last_step`), so repeated use of the same code returns `401 invalid_totp`. Auth brute-force limits are process-local (source-IP LRU plus existing user buckets); honor `Retry-After` rather than restarting the gateway. If a user loses their authenticator, coordinate password reset (`POST /admin/api/users/{id}/reset-password`, which revokes prior sessions) and authorized 2FA recovery.
- **Zero-downtime API key rotation:** Create a replacement key (`POST /admin/api/keys`), confirm the client succeeds against `GET /v1/models`, then revoke the superseded key (`DELETE /admin/api/keys/{id}`). API keys and browser sessions are revoked independently.

## Worker pool configuration and lazy loading

Multi-model workers load `~/.config/zako/worker-pool.json` via `--pool-config` in `~/.config/zako/worker.env` (`ZAKO_WORKER_EXTRA_ARGS`). Always snapshot `worker.env` before switching to a pool (`cp -p ~/.config/zako/worker.env ~/.config/zako/worker.env.pre-pool-$(date +%Y%m%d-%H%M%S)`).

- **Lazy load and idle unload:** A pool entry with `pin: false`, `lazy_load: true`, and `idle_timeout_sec: 300` (e.g., Gemma 4 alongside a pinned Qwen4 primary) starts with `0 MiB` allocated, loads single-flight on first request (expect tens of seconds of cold-start TTFT), and auto-unloads after 300 idle seconds with OS page-cache eviction.
- **Verify `engine_state` without waking:** Poll worker `GET /health` to inspect `models[id].engine_state` (`"unloaded"`, `"loading"`, `"loaded"`), `idle_seconds`, `load_count`, `unload_count`, and `page_cache_evictions`. HTTP `200` with `engine_state: "unloaded"` is healthy in dynamic mode.

## Concurrency slots, queue capacity and drift

| Layer | Where configured | Live check | Overload behavior |
| --- | --- | --- | --- |
| Physical slots | `--max-slots` / `worker-pool.json` `max_slots` (FTC default `1` slot; DGX scales within `max_memory_gib`) | Worker `/health` (`active_requests` / `max_concurrent`) | Extra requests queue on worker |
| Worker queue | `--max-queue` / `worker-pool.json` `max_queue` (default `16`) | Worker `/health` (`queued_requests` / `max_queue`) | Worker returns `429` (`Server overloaded`) |
| Gateway ceilings | Global `global_max_concurrent`, user `max_concurrent`, node `concurrency_cap` | `/admin` Overview, `GET /v1/models` (`available_slots`) | Spills to another node or returns `429` / `503` |

Default model budgets are `131072` ctx / `32768` `max_tokens` for Qwen 4 and `65536` ctx / `8192` `max_tokens` for Gemma 4, with DGX concurrency scaled to `max_memory_gib` and FTC defaulting to `1` slot. Model catalog entries (`/admin/api/models`) are planning estimates, not deployment controllers. If live worker `GET /health` or gateway `GET /v1/models` disagrees with the catalog or `worker-pool.json`, check whether `zako-worker.service` was restarted after editing `worker.env` or whether a saved node policy cap is active.

## Systemd checks and client integration triage

- **Systemd logs and standalone conflict:** Inspect failures with `journalctl --user -u zako-gateway.service -n 100 --no-pager` and `journalctl --user -u zako-worker.service -n 100 --no-pager`. On any cluster worker or gateway host, ensure standalone `zako-serve.service` is disabled (`systemctl --user disable --now zako-serve.service`) so it does not collide with `zako-worker.service` on port `8989`.
- **SDK and Pi triage:** Verify the user's bearer key returns the expected model ID and `context_window` on `GET /v1/models`, confirm `allowed_models` includes the exact served ID, and check whether `prompt_tokens + max_tokens` exceeds `--fast-ctx-threshold` (`32768`) or every healthy worker's `max_ctx`. See [Serving and deployment](/docs/serving), [HTTP API reference](/docs/api), and [CLI and environment](/docs/cli) for full details.
""",
    ),
    "super-admin": (
        "Super-admin guide",
        """# Super-admin guide

## Persistent routing holds and node caps

Use Operations in [Admin](/admin) or `POST /admin/api/operations/node-policy` to control durable routing state per node name. Policies persist in SQLite across gateway restarts and worker re-registrations.

```bash
# Hold a node before maintenance or rollback
curl -X POST http://127.0.0.1:8990/admin/api/operations/node-policy \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"node":"dgx-worker","hold":true}'

# Set explicit weight/slot cap, or pass null to inherit worker values
curl -X POST http://127.0.0.1:8990/admin/api/operations/node-policy \
  -H "Authorization: Bearer $ADMIN_KEY" -H "Content-Type: application/json" \
  -d '{"node":"dgx-worker","weight":2,"concurrency_cap":2}'
```

Remember `effective_concurrency = min(concurrency_cap, physical max_concurrent)` — raising `concurrency_cap` cannot allocate additional GPU slots. Reusing an old node name inherits its saved policy.

## Worker pool rollback (`worker.env.pre-pool-*`)

If a `worker-pool.json` rollout fails cold start, triggers OOM, or shows config drift:

1. Hold the node (`{"node":"<worker>","hold":true}`) and wait for `active_requests == 0` and `queued_requests == 0` on worker `GET /health`.
2. Restore the timestamped pre-pool backup while keeping `0600` permissions and restart:

```bash
cp -p ~/.config/zako/worker.env.pre-pool-<timestamp> ~/.config/zako/worker.env
systemctl --user restart zako-worker.service
journalctl --user -u zako-worker.service -n 80 --no-pager
```

3. Verify `GET /health` (`ready: true`, expected `engine_state`, `max_concurrent`, `max_queue`) and cluster registration before releasing the hold (`hold: false`).

## Systemd recovery, `UMask=0077` and host isolation

- **Disable standalone on gateway hosts:** Run `systemctl --user disable --now zako-serve.service` on every gateway/worker host so port `8989` belongs exclusively to `zako-worker.service`.
- **Permissions and `UMask=0077`:** All `deploy/zako-*.service` units run with `UMask=0077`. Keep `~/.config/zako` at `0700` and `gateway.env`, `worker.env`, `worker-pool.json`, and `access.db*` at `0600`.
- **Crash-loop recovery:** After `StartLimitBurst=5` in `120s`, inspect `journalctl --user -u zako-gateway.service -n 100 --no-pager` (or `zako-worker.service`), fix the root cause, then run `systemctl --user reset-failed <unit>` and `systemctl --user restart <unit>`.
- **SQLite WAL backups:** Back up `access.db` using SQLite's online backup API or a clean gateway stop so committed WAL pages are included. Never copy only the main DB file while active, and never confuse `/admin/api/operations/export` (sanitized JSON metadata) with a restorable backup.

## Sessions, audit and lifecycle boundaries

- **Session revocation:** Revoke individual sessions (`POST /admin/api/operations/sessions/revoke`) or all sessions for a compromised user (`sessions/revoke-user`) independently from API keys.
- **Audit trail:** Page `/admin/api/operations/audit?limit=100` backward with `before=<id>` (bounded to the latest 10,000 events; excludes secrets and request bodies).
- **Multi-model lifecycle:** Native load/unload (`/v1/engine/load`, `/v1/engine/unload`) are local worker/standalone operations, not proxied by the gateway. Busy or pinned engines return `409`; cold-start failures return `503`. Read the full [Administrator handbook](/docs/operations) before maintenance.
""",
    ),
}


def build():
    docs={}
    for slug,title,source,group in PAGES:
        raw=(ROOT/source).read_text() if source else api_reference() if slug=="api" else cli_reference()
        body,toc=render_markdown(raw)
        docs[slug+".html"]=page_html(slug,title,body,toc)
    summaries = {
        "operations": "Cluster lifecycle, systemd units, rollback, quotas, and audit procedures.",
        "serving": "Gateway + worker topology, client configs (OpenAI SDK, Pi), and sampling defaults.",
        "api": "OpenAI-compatible /v1 inference endpoints, streaming, tool calls, and health probes.",
        "cli": "Every serve_zako.py flag, worker pool schema, and environment variable.",
        "architecture": "Native CUDA MoE kernels, paged INT8/FP8 KV cache, and DFlash2 speculative decoding.",
        "models": "Supported Qwen 4 & Gemma 4 quantizations, context caps, and memory footprints.",
        "benchmarks": "Throughput, TTFT, and 0-DIFF certification results across DGX GB10 and RTX 5070 Ti.",
        "research": "Memory-constrained hybrid VRAM/RAM expert streaming and quantization notes.",
        "provenance": "Model weights, upstream licenses, and attribution audit.",
    }
    cards="".join(f'<a data-doc-role="{DOC_ROLES.get(slug,"user")}" class="doc-card" href="/docs/{slug}"><small>{group}</small><strong>{html.escape(title)}</strong><p>{html.escape(summaries.get(slug, "Read reference"))}</p><span>Open guide →</span></a>' for slug,title,_,group in PAGES)
    home='<p class="lead">Operate, troubleshoot and understand Zako from the running gateway. Choose the guide for your role; reference pages describe the implementation.</p><label class="doc-search">Find a page<input id="doc-search" type="search" placeholder="Search topics"></label><div class="doc-cards">'+cards+'</div><p>For sensitive operations, sign in to the gateway. Documentation contains no host credentials or live user data.</p>'
    docs["index.html"]=page_html("index","Infrastructure documentation",home,[])
    for slug,(title,markdown) in ROLE_GUIDES.items():
        body,toc=render_markdown(markdown)
        toc.append(("reference-directory","Reference directory",2))
        directory='<h2 id="reference-directory">Reference directory <a class="heading-link" href="#reference-directory" aria-label="Link to section">#</a></h2>'+home
        docs[slug+".html"] = page_html(slug,title,body+directory,toc)

    return docs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    documents=build()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.check:
        stale=[name for name,data in documents.items() if not (OUT/name).exists() or (OUT/name).read_text()!=data]
        if stale:raise SystemExit("Stale docs: "+", ".join(stale))
    else:
        for name,data in documents.items():(OUT/name).write_text(data)
    print(f"{len(documents)} documentation pages {'verified' if args.check else 'generated'}")

if __name__=="__main__":
    main()

