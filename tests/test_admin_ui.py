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
  hostname: "dgx", timestamp: 10000.5, uptime_s: 500.5,
  cpu: {cores:20}, memory:{total_gib:121.69},
  gpus:[{index:0,name:"GB10",unified_memory:true}]
};
const worker = {...host,timestamp:10002,uptime_s:502};
const other = {...host,hostname:"ftc",cpu:{cores:28}};
const groups = groupTelemetryHosts({host,nodes:[
  {name:"dgx",status:"healthy",system_resources:worker},
  {name:"ftc",status:"healthy",system_resources:other},
  {name:"unknown",status:"unhealthy",system_resources:null}
]});
assert.equal(groups.length,3);
assert.deepEqual(groups[0].services.map(s=>s.name),["Gateway","dgx"]);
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
let result = "ready", fail = false;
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
  await warm.onClick({currentTarget:warm});
  assert.deepEqual(requests[0], ["POST", "/admin/api/cluster/nodes/node%20a/models/org%2Fm%2B%25/warm"]);
  assert.equal(label(), "Loaded");
  fail = true;
  result = "loading";
  const unload = buttons()[1];
  await unload.onClick({currentTarget:unload});
  assert.equal(label(), "Loading");
  assert.ok(notifications.some(m => m.includes("pinned or busy")));
  assert.ok(!notifications.some(m => m.includes("private")));
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
    subprocess.run([node, "-e", aliases + resolver + checks, str(WEB / "admin" / "workers.js")],
                   check=True, timeout=10)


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
