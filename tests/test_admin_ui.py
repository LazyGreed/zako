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
