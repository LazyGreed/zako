"""Regression checks for the administrator's host/worker information architecture."""
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "engines/zako/tools/zako_serving/web"


def test_host_telemetry_groups_only_matching_reports():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    source = (WEB / "admin" / "workers.js").read_text()
    helpers = source[source.index("  function hostReportsMatch("):
                     source.index("  function renderSystemResources(")]
    checks = """
const assert = require("node:assert/strict");
const host = {
  hostname: "worker-a", timestamp: 10000.5, uptime_s: 500.5,
  cpu: {cores:20}, memory:{total_gib:121.69},
  gpus:[{index:0,name:"GB10",unified_memory:true}]
};
const worker = {...host,timestamp:10002,uptime_s:502};
const other = {...host,hostname:"worker-b",cpu:{cores:28}};
const groups = groupTelemetryHosts({host,nodes:[
  {name:"worker-a",status:"healthy",system_resources:worker},
  {name:"worker-b",status:"healthy",system_resources:other},
  {name:"unknown",status:"unhealthy",system_resources:null}
]});
assert.equal(groups.length,3);
assert.deepEqual(groups[0].services.map(s=>s.name),["Gateway","worker-a"]);
assert.equal(groups[0].sample,worker);
assert.equal(groups[1].sample,other);
assert.equal(groups[2].sample,null);
assert.equal(hostReportsMatch(host,{...worker,uptime_s:400}),false);
assert.equal(hostReportsMatch(host,{...worker,memory:{total_gib:47}}),false);
assert.equal(hostReportsMatch(host,{...worker,gpus:undefined}),false);
assert.equal(hostReportsMatch(host,{...worker,timestamp:null}),false);
assert.equal(hostReportsMatch({...host,host_instance_id:"one"},
                              {...worker,host_instance_id:"two"}),false);
assert.equal(hostReportsMatch({...host,host_instance_id:"one"},
                              {...worker,host_instance_id:"one"}),true);
assert.equal(groupTelemetryHosts({nodes:[]}).length,0);
assert.equal(groupTelemetryHosts({host}).length,1);
"""
    subprocess.run([node, "-e", helpers + checks], check=True, timeout=10)


def test_system_resources_routing_hold_and_shared_gpu_memory():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    checks = """
const assert = require("node:assert/strict");
const rendered = [];
const grid = {appendChild(card){ this.card = card; }};
global.document = {getElementById: id => id === "overview-sysres-grid" ? grid : null};
const Z = {
  _loaded:{}, state:{}, clearNode(){ rendered.length = 0; },
  el(tag, props) {
    const item = {dataset:{}, ...props, appendChild(){}};
    rendered.push(item);
    return item;
  }
};
global.window = {ZakoAdmin:Z};
require(process.argv[1]);
function render(status, healthy, system_resources) {
  Z.state.sysRes = {nodes:[{name:"dgx", status, healthy, system_resources}]};
  Z.renderSystemResources();
  return rendered.map(item => item.textContent).filter(Boolean).join("|");
}
const shared = {unified_memory:true, utilization_pct:35};
const text = render("degraded", true, {gpus:[shared]});
assert.match(text, /dgx · Routing held/);
assert.doesNotMatch(grid.card.className, /is-offline/);
assert.match(text, /shared system RAM/);
assert.doesNotMatch(text, /VRAM|GiB/);
assert.equal(rendered.filter(e => e.className === "sysres-bar").length, 1);
const unhealthy = render("degraded", false, {gpus:[{...shared, memory_used_mib:1536}]});
assert.match(unhealthy, /dgx · Routing held · unhealthy/);
assert.match(unhealthy, /1[.]5 GiB in use by GPU/);
assert.match(grid.card.className, /is-offline/);
assert.match(render("degraded", true, null), /Telemetry not reported/);
assert.match(grid.card.className, /is-offline/);
assert.match(render("draining", true, {}), /dgx · draining/);
const dedicated = {utilization_pct:35, memory_used_mib:1024, memory_total_mib:4096, memory_pct:25};
assert.match(render("healthy", true, {gpus:[dedicated]}), /dgx · healthy.*VRAM/);
assert.deepEqual(rendered.filter(e => e.role === "meter").map(e => e["aria-valuenow"]), ["35", "25"]);
"""
    subprocess.run([node, "-e", checks, str(WEB / "admin" / "workers.js")], check=True, timeout=10)


def test_cluster_model_states_actions_and_hash_aliases():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    core = (WEB / "admin" / "core.js").read_text()
    aliases = core[core.index("  const VIEW_ALIASES ="):core.index("  function readStorage(")]
    bootstrap = (WEB / "admin_ui.js").read_text()
    resolver = bootstrap[bootstrap.index("  function resolveViewFromHash("):
                         bootstrap.index("  function setActiveView(")]
    checks = """
const assert = require("node:assert/strict");
for (const hash of ["#cluster", "#clusters", "#clusteres"]) {
  assert.equal(resolveViewFromHash(hash), "cluster");
}
const rendered = [], requests = [], notifications = [];
const tbody = {appendChild() {}};
global.document = {
  getElementById: id => ["panel-cluster", "cluster-tbody"].includes(id) ? tbody : null,
  contains: () => false,
};
const worker = {name:"node a", healthy:true, models:["org/m+%"]};
let result = "ready", fail = false, delayRefresh, failRefresh = false;
const cluster = {nodes:[worker]};
const Z = {
  _loaded:{}, state:{cluster}, fmtInt:String, fmtCompact:String,
  clearNode() { rendered.length = 0; }, renderKeyPolicyModelsPicker() {},
  el(tag, props) { const item = {tag, ...props}; rendered.push(item); return item; },
  showToast(message) { notifications.push(message); },
  async apiRequest(method, path) {
    requests.push([method, path]);
    if (method === "POST" && fail) throw {status:409, message:"private"};
    if (path === "/admin/api/cluster") {
      if (delayRefresh) return delayRefresh;
      if (failRefresh) throw {status:503};
      worker.model_details = [{id:worker.models[0], engine_state:result}];
      return cluster;
    }
    return {};
  },
};
global.window = {ZakoAdmin:Z};
require(process.argv[1]);
const buttons = () => rendered.filter(e => e.dataset?.workerModelAction);
const label = () => rendered.find(e => e.className?.includes("worker-model-state")).textContent;
for (const [meta, expected, warm, unload] of [
  [{engine_state:"ready"}, "Loaded", false, true],
  [{engine_state:"loaded", pin:true}, "Loaded", false, false],
  [{engine_state:"ready", active_requests:1}, "Loaded", false, false],
  [{engine_state:"ready", engine_loaded:false}, "Failed", true, false],
  [{engine_state:"loading", engine_loaded:false}, "Loading", false, false],
  [{engine_state:"evicting", engine_loaded:false}, "Unloading", false, false],
  [{engine_state:"failed", engine_loaded:false}, "Failed", true, false],
  [{engine_state:"parked", engine_loaded:false}, "Parked", false, true],
  [{engine_state:"unloaded", controls_enabled:false}, "Unloaded", false, false],
  [{ready:true}, "Unknown", false, false],
  [{engine_state:"unloaded", ready:true, lazy_load:true}, "Unloaded", true, false],
]) {
  worker.model_details = [{id:worker.models[0], ...meta}];
  Z.renderClusterPanel();
  assert.equal(label(), expected);
  assert.deepEqual(buttons().map(b => !b.disabled), [warm, unload]);
}
(async () => {
  const warm = buttons()[0];
  const pending = warm.onClick({currentTarget:warm});
  Z.renderClusterPanel();
  assert.deepEqual(buttons().map(b => b.disabled), [true, true]);
  assert.equal(buttons()[0].textContent, "Warming…");
  await buttons()[0].onClick({currentTarget:buttons()[0]});
  await pending;
  assert.equal(requests.filter(([method]) => method === "POST").length, 1);
  assert.deepEqual(requests[0], ["POST", "/admin/api/cluster/nodes/node%20a/models/org%2Fm%2B%25/warm"]);
  assert.equal(label(), "Loaded");
  fail = true;
  result = "loading";
  const unload = buttons()[1];
  await unload.onClick({currentTarget:unload});
  assert.equal(label(), "Loading");
  assert.ok(notifications.some(m => m.includes("pinned or busy")));
  assert.ok(!notifications.some(m => m.includes("private")));
  let finish;
  delayRefresh = new Promise(resolve => { finish = resolve; });
  const old = Z.fetchCluster();
  delayRefresh = null;
  assert.equal(await Z.fetchCluster(), true);
  finish({nodes:[]});
  assert.equal(await old, false);
  assert.equal(Z.state.cluster.nodes[0], worker);
  failRefresh = true;
  assert.equal(await Z.fetchCluster(undefined, true), false);
  assert.equal(Z.state.cluster, null);
  assert.deepEqual(buttons(), []);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", aliases + resolver + checks, str(WEB / "admin" / "workers.js")],
                   check=True, timeout=10)


def test_worker_drain_controls_and_gateway_capabilities():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    checks = """
const assert = require("node:assert/strict");
const worker = {name:"node a+%20", healthy:true, cooldown:{cooling_down:true}};
const cluster = {nodes:[worker]};
const requests = [], messages = [], rendered = [];
const fields = {
  "panel-cluster":{}, "cluster-tbody":{appendChild(){}},
  "ops-nodes":{replaceChildren(){}, append(){}},
  "node-registration-hint":{}, "add-node-btn":{}, "probe-cluster-btn":{},
};
global.document = {getElementById: id => fields[id] || null};
let modal, failed = false;
const Z = {
  _loaded:{}, state:{cluster, authenticated:true}, fmtInt:String, fmtCompact:String,
  clearNode(){ rendered.length = 0; }, renderKeyPolicyModelsPicker(){},
  el(tag, props) {
    const item = {tag, ...props, addEventListener(type, fn){ this[type] = fn; }};
    rendered.push(item);
    return item;
  },
  openConfirmModal(options){ modal = options; },
  showToast(message, kind){ messages.push([message, kind]); },
  async apiRequest(method, path, body) {
    requests.push([method, path, body]);
    if (method === "PATCH") worker.draining = body.draining;
    if (path === "/admin/api/cluster") {
      if (failed) throw {status:503};
      return cluster;
    }
    if (path === "/admin/api/operations/overview") return {cluster_supported:true, cluster};
    return {node:worker};
  },
};
global.window = {ZakoAdmin:Z};
require(process.argv[1]);
const button = label => rendered.find(e => e.tag === "button" && e.textContent === label);
(async () => {
  Z.renderClusterPanel();
  assert.equal(fields["add-node-btn"].disabled, false);
  assert.equal(button("Reset Cooldown").disabled, false);
  cluster.node_registration_supported = cluster.cooldown_reset_supported = false;
  Z.renderClusterPanel();
  assert.equal(fields["add-node-btn"].disabled, true);
  assert.match(fields["node-registration-hint"].textContent, /heartbeat/);
  assert.equal(button("Cooldown reset unavailable").disabled, true);
  await Z.handleAddNode({preventDefault(){}});
  assert.equal(requests.length, 0);
  for (const operations of [false, true]) {
    for (const draining of [true, false]) {
      requests.length = 0;
      const label = draining ? "Drain" : "Undrain";
      if (operations) {
        const control = rendered.find(e => e.className?.includes("ops-drain-btn"));
        assert.equal(control.textContent, label);
        control.click();
        assert.equal(requests.length, 0);
        assert.equal(modal.confirmLabel, label);
        await modal.onConfirm();
      } else {
        const control = button(label);
        await control.onClick({currentTarget:control});
      }
      assert.deepEqual(requests[0], ["PATCH", "/admin/api/cluster/nodes/node%20a%2B%2520", {draining}]);
      assert.ok(requests.some(([m,p]) => m === "GET" && p === "/admin/api/cluster"));
      assert.ok(requests.some(([m,p]) => m === "GET" && p === "/admin/api/operations/overview"));
    }
  }
  await Z.handleProbeCluster();
  assert.equal(fields["probe-cluster-btn"].textContent, "Refresh status");
  assert.deepEqual(messages.at(-1), ["Worker status refreshed.", "ok"]);
  failed = true;
  await Z.handleProbeCluster();
  assert.equal(messages.at(-1)[1], "error");
  assert.equal(fields["probe-cluster-btn"].disabled, false);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", checks, str(WEB / "admin" / "workers.js")], check=True, timeout=10)


def test_account_model_badges_and_logout_during_refresh():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    source = (WEB / "account_ui.js").read_text()
    render = source[source.index("  function renderAvailableModels("):source.index("  function initClientGuide(")]
    load = source[source.index("  async function loadMe("):source.index('  const keysSearch =')]
    logout = source[source.index('  $("btn-logout").addEventListener'):source.index('  $("btn-refresh").addEventListener')]
    setup = """
const assert = require("node:assert/strict");
let accountRequest = 0, loggingOut = false, finish, logout, rendered;
const location = {search:""};
const passwords = [{value:"secret"}, {value:"password"}];
const fields = {};
const $ = id => fields[id] ||= {addEventListener(_, fn) {logout = fn;}, classList:{remove(){}},
  appendChild(row) {this.row = row;}};
const document = {
  querySelectorAll: () => passwords,
  createElement: () => ({children:[], appendChild(c){this.children.push(c);},
    append(...c){this.children.push(...c);}, addEventListener(){}}),
};
function updatePiQuickstart(models) { rendered = models; }
function renderPortal() {}
function setView() {}
function closeUserMenu() {}
function closeTotpModal() {}
function api(path) {
  if (path === "/v1/models") return new Promise(resolve => {finish = resolve;});
  return Promise.resolve({user:{}});
}
"""
    checks = """
(async () => {
  for (const [model, label] of [[{pin:true,engine_loaded:false}, "Unloaded"],
    [{pin:false,engine_state:"ready"}, "Loaded"], [{pin:true}, "Unknown"],
    [{engine_state:"loading",engine_loaded:false}, "Loading"]]) {
    renderAvailableModels([model]);
    const badge = $("available-models-tbody").row.children[3].children;
    assert.equal(badge[0].textContent, label);
    assert.equal(Boolean(badge[1]), Boolean(model.pin));
  }
  await loadMe();
  await logout();
  finish({data:[{id:"prior-account"}]});
  await Promise.resolve();
  assert.deepEqual(rendered, []);
  assert.ok(passwords.every(p => p.value === ""));
})().catch(err => {console.error(err); process.exitCode = 1;});
"""
    subprocess.run([node, "-e", setup + render + load + logout + checks], check=True, timeout=10)


def test_escape_closes_worker_modal_and_session_failure_reopens_sign_in():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    core = (WEB / "admin" / "core.js").read_text()
    escape = core[core.index("    // Escape closes modals"):core.index("    enhanceAllSelects(document);")]
    setup = """
const assert = require("node:assert/strict");
const fields = {};
let keydown;
const document = global.document = {
  readyState:"loading",
  addEventListener(type, fn) { if (type === "keydown") keydown = fn; },
  getElementById(id) { return fields[id] ||= {hidden:true, focus(){}}; },
};
const Z = { _loaded:{}, state:{refreshTimer:null},
  closeNodeModal() { fields["node-modal-overlay"].hidden = true; },
  async apiRequest() { throw {status:401, message:"Sign in again"}; },
};
global.window = {ZakoAdmin:Z};
"""
    checks = """
require(process.argv[1]);
document.getElementById("node-modal-overlay").hidden = false;
keydown({key:"Escape"});
assert.equal(fields["node-modal-overlay"].hidden, true);
Z.verifySessionAndEnter(false).then(ok => {
  assert.equal(ok, false);
  assert.equal(fields["auth-gate"].hidden, false);
  assert.equal(fields["admin-login-error"].hidden, false);
  assert.equal(fields["admin-login-error"].textContent, "Sign in again");
}).catch(err => {console.error(err); process.exitCode = 1;});
"""
    subprocess.run([node, "-e", setup + escape + checks, str(WEB / "admin_ui.js")],
                   check=True, timeout=10)


def test_password_forms_match_gateway_minimum():
    for page, count in [("account_ui", 3), ("admin_ui", 2)]:
        html = (WEB / (page + ".html")).read_text()
        assert html.count('autocomplete="new-password" minlength="8"') == count
        assert "min 6 characters" not in html
        assert "min 8 characters" in html
        script = (WEB / (page + ".js")).read_text()
        assert "at least 8 characters" in script


def test_worker_registry_precedes_diagnostics_and_registration():
    html = (WEB / "admin_ui.html").read_text()
    assert 'id="overview-sysres-grid"' not in html
    assert html.index('id="cluster-tbody"') < html.index('id="ops-nodes"')
    assert html.index('id="cluster-tbody"') < html.index('id="cluster-sysres-grid"')
    assert html.index('id="cluster-sysres-grid"') < html.index('id="add-node-form"')
    assert '<details class="editor-disclosure worker-registration">' in html

def test_operator_table_header_counts():
    import re
    text=(WEB/"admin_ui.html").read_text()
    for ident,count in (("cluster-table",8),("users-table",10),("keys-table",8)):
        header=text.split('id="'+ident+'"',1)[1].split("</thead>",1)[0]
        assert len(re.findall(r"<th(?:\s|>)",header))==count
    account=(WEB/"account_ui.html").read_text()
    assert 'data-view="password"' not in account
    assert 'id="admin-totp-enable-form"' not in text
    assert 'id="desktop-sidebar-toggle"' in text and 'id="desktop-sidebar-toggle"' in account


@pytest.mark.parametrize("field", ["mc-max-ctx", "mc-max-tokens", "mc-tpm-limit", "m-idle-timeout"])
def test_model_catalog_accepts_integer_steps(field):
    import re
    html = (WEB / "admin_ui.html").read_text()
    control = re.search(rf'<input\b[^>]*id="{field}"[^>]*>', html)
    assert control and 'step="1"' in control.group()


def test_model_catalog_refresh_edit_and_new():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    source = (WEB / "admin" / "models.js").read_text()
    harness = """
const assert = require("node:assert/strict");
const elements = {};
const get = id => elements[id] ??= {
  dataset:{}, children:[], addEventListener(name, fn){this[name] = fn;},
  appendChild(child){this.children.push(child);}, focus(){document.activeElement = this;},
  set value(v){this.text = String(v);}, get value(){return this.text || "";}
};
global.document = {getElementById:get};
let response, confirm;
const calls = [];
const state = {authenticated:true, summary:{observed_models:[{model_id:"org/q",worker_count:99}],
  unplanned_models:["obsolete"],config_drift:{unserved_count:5}}};
const Z = {state, _loaded:{}, apiRequest:async (...args)=>{calls.push(args);return response;},
  el:(tag,props,children)=>({tag,...props,children:[children].flat().filter(Boolean)}),
  clearNode:node=>{node.children=[];},fmtInt:String,fmtCompact:String,showToast:()=>{},
  openConfirmModal:options=>{confirm=options.onConfirm;}};
global.window = {ZakoAdmin:Z};
"""
    checks = """
(async()=>{
  Z.initModels();
  const tbody=get("models-tbody"), editor=get("model-editor");
  const form={model_id:"org/q",display_name:"Q",max_ctx:65537,max_tokens:8193,rpm_limit:4,
    tpm_limit:1500,enabled:false,keep_hot:true,idle_timeout_sec:45};
  const snapshot={models:[{...form,drift:{diffs:[{field:"idle_timeout_sec",planned:45,observed:1800}]}}],
    observed_models:[{model_id:"org/q",worker_count:2,loaded_count:0,max_concurrent:88},
      {model_id:"extra",worker_count:1,max_seq:65536,max_output:8192}],
    unplanned_models:["extra","extra"],config_drift:{drifted_models:1,unplanned_count:1}};
  let resolveOld;
  response=new Promise(resolve=>{resolveOld=resolve;});
  const old=Z.fetchModels();
  response=snapshot;
  await Z.fetchModels();
  resolveOld({models:[]});
  await old;
  Z.renderModelsTable();
  const rows=tbody.children;
  assert.equal(rows.length,2);
  assert.match(JSON.stringify(rows[0]),/2 workers · 0 loaded/);
  assert.match(JSON.stringify(rows[0]),/saved 45 · reported 1800/);
  assert.doesNotMatch(JSON.stringify(rows[0]),/88 slots|No worker/);
  assert.match(JSON.stringify(rows[1]),/1 worker/);
  const buttons=row=>row.children[5].children[0].children;
  buttons(rows[1])[0].onClick();
  assert.equal(Z.readModelFormPayload().max_tokens,8192);
  editor.open=false;
  buttons(rows[0])[0].onClick();
  assert.equal(editor.open,true);
  assert.deepEqual(Z.readModelFormPayload(),form);
  await get("model-config-form").submit({preventDefault(){}});
  assert.deepEqual(calls.at(-2),["POST","/admin/api/models",form]);
  editor.open=false;
  get("mc-reset-btn").click();
  assert.equal(editor.open,true);
  assert.equal(document.activeElement,get("mc-model-id"));
  assert.deepEqual(Z.readModelFormPayload(),{model_id:"",display_name:"",max_ctx:131072,max_tokens:32768,
    rpm_limit:null,tpm_limit:null,enabled:true,keep_hot:false,idle_timeout_sec:300});
  buttons(tbody.children[0])[1].onClick();
  response={models:[form],observed_models:[],unplanned_models:[]};
  await confirm();
  assert.deepEqual(calls.at(-2),["DELETE","/admin/api/models/org%2Fq"]);
  assert.equal(tbody.children.length,1);
  assert.doesNotMatch(JSON.stringify(tbody.children),/obsolete|99 workers|No worker/);
  assert.equal(get("models-drift-callout").hidden,true);
  response=[{...form, observed:{worker_count:0}}];
  await Z.fetchModels(); Z.renderModelsTable();
  assert.match(JSON.stringify(tbody.children),/No worker/);
  response=null;
  await Z.fetchModels(); Z.renderModelsTable();
  assert.match(JSON.stringify(tbody.children),/Could not load/);
})().catch(err=>{console.error(err);process.exitCode=1;});
"""
    subprocess.run([node, "-e", harness + source + checks], check=True, timeout=10)


def test_models_panel_hides_non_enforced_worker_fields():
    import re
    html = (WEB / "admin_ui.html").read_text()
    header = html.split('id="models-table"', 1)[1].split("</thead>", 1)[0]
    assert len(re.findall(r"<th(?:\s|>)", header)) == 6
    for removed_id in (
        "mc-track",
        "mc-quant",
        "mc-kv-mode",
        "mc-max-slots",
        "mc-weights-gib",
        "mc-num-layers",
        "mc-num-kv-heads",
        "mc-head-dim",
        "mc-dflash-gib",
        "mc-host-vram-gib",
        "mc-calc-preview",
        "mc-preset-qwen4",
        "mc-preset-gemma4",
    ):
        assert f'id="{removed_id}"' not in html
    for kept_id in (
        "mc-model-id",
        "mc-display-name",
        "mc-max-ctx",
        "mc-max-tokens",
        "mc-rpm-limit",
        "mc-tpm-limit",
        "m-idle-timeout",
        "m-keep-hot",
        "mc-enabled",
    ):
        assert f'id="{kept_id}"' in html


def test_overview_worker_load_meter_replaces_native_meter():
    overview = (WEB / "admin" / "overview.js").read_text()
    css = (WEB / "admin_ui.css").read_text()
    assert 'el("meter"' not in overview
    assert "worker-load-meter" in overview
    assert "worker-load-meter-fill" in overview
    assert "worker-active-cell" in overview
    assert '.worker-load-meter {' in css
    assert ':root[data-theme="dark"] .worker-load-meter {' in css
    assert '.worker-load-meter-fill {' in css
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    fn = overview[overview.index("  function workerLoadMeter("):
                  overview.index("  function renderOverviewQuickTables(")]
    checks = """
const assert = require("node:assert/strict");
function el(tag, props = {}, children = []) {
  return {tag, style: {}, ...props, children};
}
const idle = workerLoadMeter("dgx", 0, 8);
assert.equal(idle.tag, "span");
assert.equal(idle.className, "worker-load-meter");
assert.equal(idle.role, "meter");
assert.equal(idle.dataset.loadState, "idle");
assert.equal(idle.children[0].className, "worker-load-meter-fill");
assert.equal(idle.children[0].style.width, "0%");
assert.equal(workerLoadMeter("dgx", 4, 8).dataset.loadState, "normal");
assert.equal(workerLoadMeter("dgx", 7, 8).dataset.loadState, "high");
const full = workerLoadMeter("dgx", 10, 8);
assert.equal(full.dataset.loadState, "full");
assert.equal(full["aria-valuenow"], "8");
assert.equal(full.children[0].style.width, "100%");
assert.equal(workerLoadMeter("dgx", 1, 0), null);
"""
    subprocess.run([node, "-e", fn + checks], check=True, timeout=10)


def test_access_policy_divider_and_save_button_alignment():
    html = (WEB / "admin_ui.html").read_text()
    ops_js = (WEB / "admin" / "operations.js").read_text()
    css = (WEB / "admin_ui.css").read_text()
    assert 'class="panel-head policy-panel-head"' in html
    assert 'id="save-settings-btn" class="btn-primary btn-sm" type="submit" form="settings-form">Save Policy</button>' in html
    assert 'saveBtn.textContent = "Save Policy";' in ops_js
    assert 'saveBtn.textContent = "Save settings";' not in ops_js
    assert "#panel-settings .panel-head,\n.policy-panel-head {\n  align-items: center;\n}" in css
    toggle_rule = css.split(".policy-toggle-row {", 1)[1].split("}", 1)[0]
    assert "width: 100%;" in toggle_rule
    assert "align-items: center;" in toggle_rule
    assert "border-bottom: 1px solid var(--rules);" in toggle_rule


def test_pi_setup_labels_and_mint_user_select_width():
    pi_js = (WEB / "admin" / "pi_setup.js").read_text()
    css = (WEB / "admin_ui.css").read_text()
    assert 'textContent: "Context window"' in pi_js
    assert 'textContent: "Max tokens"' in pi_js
    assert 'textContent: "contextWindow"' not in pi_js
    assert 'textContent: "maxTokens"' not in pi_js
    mint_box = css.split(".pi-mint-box {", 1)[1].split("}", 1)[0]
    assert "minmax(180px, 1.4fr)" in mint_box
    mint_select = css.split(".pi-mint-user-field select,\n.pi-mint-user-field .ln-select {", 1)[1].split("}", 1)[0]
    assert "min-width: 180px;" in mint_select


def test_sticky_shell_and_scrollable_operations_tables():
    html = (WEB / "admin_ui.html").read_text()
    admin_css = (WEB / "admin_ui.css").read_text()
    console_css = (WEB / "console.css").read_text()
    for sheet in (admin_css, console_css):
        sidebar = sheet.split(".dash-sidebar {", 1)[1].split("}", 1)[0]
        assert "position: sticky" in sidebar or "position:sticky" in sidebar
        assert "height: 100vh" in sidebar or "height:100vh" in sidebar
        assert "height: 100dvh" in sidebar or "height:100dvh" in sidebar
        assert "align-self: start" in sidebar or "align-self:start" in sidebar
        topbar = sheet.split(".topbar {", 1)[1].split("}", 1)[0]
        assert "position: sticky" in topbar or "position:sticky" in topbar
        assert "top: 0" in topbar or "top:0" in topbar
        assert "z-index: 30" in topbar or "z-index:30" in topbar
        assert "background: var(" in topbar or "background:var(" in topbar
    scroll = admin_css.split(".ops-table-scroll {", 1)[1].split("}", 1)[0]
    assert "max-height: 420px;" in scroll
    assert "overflow-y: auto;" in scroll
    thead = admin_css.split(".ops-table-scroll .data-table thead th {", 1)[1].split("}", 1)[0]
    assert "position: sticky;" in thead
    assert "top: 0;" in thead
    assert "background: var(--paper-alt);" in thead
    assert html.count('class="table-wrap ops-table-scroll"') == 4

def test_allowed_models_json_string_parses_without_bogus_wildcard_entry():
    """JSON-encoded allowed_models from /admin/api/users must not render ["*"] as a model checkbox."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for browser JavaScript regression")
    core_js = (WEB / "admin" / "core.js").read_text(encoding="utf-8")
    helpers = core_js[
        core_js.index("  function parseAllowedModelsInput(") :
        core_js.index("  function parseOptionalPositiveInt(")
    ]
    checks = """
const assert = require("node:assert/strict");
assert.deepEqual(parseAllowedModelsInput('["*"]'), ["*"]);
assert.equal(normalizeAllowedModels('["*"]'), "*");
assert.deepEqual(parseAllowedModelsInput('["gemma-4-12b-it","qwen4-35b-a3b"]'), ["gemma-4-12b-it", "qwen4-35b-a3b"]);
assert.equal(normalizeAllowedModels('["gemma-4-12b-it","qwen4-35b-a3b"]'), "gemma-4-12b-it, qwen4-35b-a3b");
assert.deepEqual(parseAllowedModelsInput("gemma-4-12b-it, qwen4-35b-a3b"), ["gemma-4-12b-it", "qwen4-35b-a3b"]);
assert.deepEqual(parseAllowedModelsInput(["*"]), ["*"]);
"""
    subprocess.run([node, "-e", helpers + checks], check=True)
