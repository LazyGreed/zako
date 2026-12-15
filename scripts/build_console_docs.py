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
    nav='<a data-doc-role="user" href="/docs/user">User guide</a><a data-doc-role="admin" href="/docs/admin">Administrator guide</a><a data-doc-role="super_admin" href="/docs/super-admin">Super-admin guide</a>'
    for group in ("Operate","Reference","Evidence"):
        nav+=f'<h3>{group}</h3>'
        for s,t,_,g in PAGES:
            if g==group:
                current=' aria-current="page"' if s==slug else ""
                nav+=f'<a data-doc-role="{DOC_ROLES.get(s,"user")}" href="/docs/{s}"{current}>{html.escape(t)}</a>'
    toc_html="".join(f'<a class="depth-{depth}" href="#{ident}">{html.escape(label)}</a>' for ident,label,depth in toc if depth<=3)
    return f'''<!doctype html>
<html lang="en" data-theme="system"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light dark"><title>{html.escape(title)} · Zako Docs</title><link rel="icon" href="/favicon.svg"><script src="/theme_init.js"></script><link rel="stylesheet" href="/docs/docs.css"></head>
<body><a class="skip" href="#main">Skip to content</a><header class="docs-top"><a href="/docs" class="brand">zako<span>.</span> <small>docs</small></a><button id="docs-menu" type="button" aria-expanded="false" aria-controls="docs-nav">Contents</button><div class="docs-actions"><a data-doc-role="admin" href="/admin">Admin</a><a href="/account">Account</a><a href="/chat">Playground</a><select id="docs-theme" aria-label="Theme"><option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option></select></div></header>
<div class="docs-layout"><nav id="docs-nav" aria-label="Documentation"><a class="doc-home" href="/docs">Documentation home</a>{nav}</nav>
<main id="main"><div class="doc-kicker">ZAKO / DOCUMENTATION</div><h1>{html.escape(title)}</h1>{body}<footer>Generated from repository documentation and serving interfaces. <a href="/docs">All documentation</a></footer></main>
<aside aria-label="On this page"><strong>On this page</strong>{toc_html}</aside></div><script src="/docs/docs.js"></script></body></html>
'''


def build():
    docs={}
    for slug,title,source,group in PAGES:
        raw=(ROOT/source).read_text() if source else api_reference() if slug=="api" else cli_reference()
        body,toc=render_markdown(raw)
        docs[slug+".html"]=page_html(slug,title,body,toc)
    cards="".join(f'<a data-doc-role="{DOC_ROLES.get(slug,"user")}" class="doc-card" href="/docs/{slug}"><small>{group}</small><strong>{html.escape(title)}</strong><span>Read reference</span></a>' for slug,title,_,group in PAGES)
    home='<p class="lead">Operate, troubleshoot and understand Zako from the running gateway. Choose the guide for your role; reference pages describe the implementation.</p><label class="doc-search">Find a page<input id="doc-search" type="search" placeholder="Search topics"></label><div class="doc-cards">'+cards+'</div><p>For sensitive operations, sign in to the gateway. Documentation contains no host credentials or live user data.</p>'
    docs["index.html"]=page_html("index","Infrastructure documentation",home,[])
    guides = {
        "user": ("User guide", "<p>Connect Pi or the OpenAI Python package to your gateway's /v1 endpoint. Sign in to Account, create an API key, and select a model permitted by your account. Playground uses your browser session. Inspect /v1/models for your actual context, output and request limits. Keep API keys private; revoke and rotate them from Account. HTTP 401 means authenticate, 403 means check onboarding or policy, 429 means wait or reduce concurrency. Contact an administrator for unavailable models or larger quotas.</p>"),
        "admin": ("Administrator guide", "<p>Manage accounts, keys, allowed models, quotas, usage and worker health in Admin. Use the serving, CLI and API references for deployment and integration. Model catalog values are estimates; worker runtime metadata is authoritative. Super-admin controls are intentionally separate.</p>"),
        "super-admin": ("Super-admin guide", "<p>Manage privileged routing holds, node limits, sessions, operator audit, backups and recovery. Read the administrator handbook before maintenance. Use the account security page for your own password and TOTP; revoke account sessions separately from API keys.</p>"),
    }
    for slug,(title,intro) in guides.items():
        docs[slug+".html"] = page_html(slug,title,intro+home,[])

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

