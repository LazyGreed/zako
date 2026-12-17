use std::collections::{BTreeMap, BTreeSet};

use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{bad_req, err_500, ok_json, AccessStore, RespBody, Response};
use crate::cluster::{unix_now_f64, ClusterNode};
use crate::storage::schema::ModelConfigRecord;

// Keep mixed reports distinct. A single worker's limits must not stand in for the whole pool.
fn field<T: Ord + Serialize>(obs: &mut Value, name: &str, reports: impl Iterator<Item = Option<T>>) {
    let mut values = BTreeSet::new();
    for report in reports {
        if let Some(value) = report {
            values.insert(value);
        } else {
            obs["policy_complete"] = Value::Bool(false);
        }
    }
    if values.len() > 1 {
        obs["mixed"][name] = json!(values);
    } else if let Some(value) = values.first() {
        obs[name] = json!(value);
    }
}

fn summarize(id: &str, workers: &[(&str, &Value)]) -> Value {
    let metadata = || workers.iter().map(|(_, meta)| *meta);
    let loaded = metadata().filter_map(|m| m["engine_loaded"].as_bool());
    let slots = metadata().try_fold(0u64, |sum, m| sum.checked_add(m["execution_slots"].as_u64()?));
    let mut obs = json!({
        "model_id": id,
        "nodes": workers.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "worker_count": workers.len(),
        "load_reports": loaded.clone().count(),
        "loaded_count": loaded.filter(|&v| v).count(),
        "execution_slots": slots,
        "policy_complete": true,
    });
    let positive = |v: &Value| v.as_u64().filter(|&n| n > 0);
    field(
        &mut obs,
        "max_seq",
        metadata().map(|m| positive(&m["context_window"]).or_else(|| positive(&m["max_seq"]))),
    );
    field(
        &mut obs,
        "max_output",
        metadata().map(|m| positive(&m["max_output_tokens"])),
    );
    field(
        &mut obs,
        "idle_timeout_sec",
        metadata().map(|m| m["idle_timeout_sec"].as_u64()),
    );
    field(&mut obs, "pin", metadata().map(|m| m["pin"].as_bool()));
    obs
}

// Only advertised IDs are evidence of a worker. Metadata can enrich an ID but never add one.
fn observations(nodes: &[ClusterNode], cutoff: f64) -> BTreeMap<&str, Value> {
    let mut reports: BTreeMap<&str, Vec<(&str, &Value)>> = BTreeMap::new();
    for node in nodes {
        let fresh_heartbeat = node.last_heartbeat.is_some_and(|t| t >= cutoff);
        let fresh_probe = node.last_error.is_none() && node.last_probe_at.is_some_and(|t| t >= cutoff);
        if !node.healthy || !(fresh_heartbeat || fresh_probe) {
            continue;
        }
        for id in node.models.iter().collect::<BTreeSet<_>>() {
            if id.trim().is_empty() || id == "*" {
                continue;
            }
            reports
                .entry(id)
                .or_default()
                .push((&node.name, node.model_metadata.get(id).unwrap_or(&Value::Null)));
        }
    }
    reports
        .into_iter()
        .map(|(id, workers)| (id, summarize(id, &workers)))
        .collect()
}

pub(super) fn payload(configs: &[ModelConfigRecord], nodes: &[ClusterNode], probe_secs: u64) -> Value {
    // Allow several missed probe ticks and a minute for heartbeat-only workers.
    let cutoff = unix_now_f64() - (3.0 * probe_secs as f64).max(60.0);
    let mut reports = observations(nodes, cutoff);
    let observed = reports.values().collect::<Vec<_>>();
    let mut data = json!({"planned_models": configs, "observed_models": observed});
    let mut drifted = 0;
    let mut unserved = 0;
    let mut rows = Vec::with_capacity(configs.len());
    for config in configs {
        let mut row = json!(config);
        let mut diffs = Vec::new();
        let obs = reports.remove(config.model_id.as_str()).unwrap_or_else(|| {
            json!({
                "model_id": config.model_id, "worker_count": 0, "nodes": []
            })
        });
        for (field, key) in [
            ("max_ctx", "max_seq"),
            ("max_tokens", "max_output"),
            ("idle_timeout_sec", "idle_timeout_sec"),
            ("keep_hot", "pin"),
        ] {
            let value = obs.get(key).or_else(|| obs["mixed"].get(key));
            if let Some(value) = value.filter(|v| **v != row[field]) {
                diffs.push(json!({"field": field, "planned": row[field], "observed": value}));
            }
        }
        let status = if obs["worker_count"] == 0 {
            unserved += 1;
            "unserved"
        } else if !diffs.is_empty() {
            drifted += 1;
            "drifted"
        } else if obs["policy_complete"] == true {
            "matched"
        } else {
            "partial"
        };
        row["observed"] = obs;
        row["drift"] = json!({"status":status, "diffs":diffs});
        rows.push(row);
    }
    data["models"] = Value::Array(rows);
    data["config_drift"] = json!({
        "drifted_models": drifted, "unserved_count": unserved, "unplanned_count": reports.len(),
    });
    data["unplanned_models"] = Value::Array(reports.into_values().collect());
    data
}

#[derive(Deserialize)]
struct ModelForm {
    model_id: String,
    display_name: String,
    max_ctx: i64,
    max_tokens: i64,
    rpm_limit: Option<i64>,
    tpm_limit: Option<i64>,
    keep_hot: bool,
    idle_timeout_sec: i64,
    enabled: bool,
}

pub(super) fn save(store: &AccessStore, body: Value) -> Response<RespBody> {
    if !body.is_object() {
        return bad_req("Expected a model policy object");
    }
    let Ok(form) = serde_json::from_value::<ModelForm>(body) else {
        return bad_req("Invalid model policy fields");
    };
    let id = form.model_id.trim();
    if id.is_empty() || matches!(id, "." | ".." | "*") || form.model_id.chars().any(char::is_control) {
        return bad_req("Invalid model identifier");
    }
    if form.max_ctx < 512
        || form.max_tokens < 256
        || !(30..=86400).contains(&form.idle_timeout_sec)
        || form.rpm_limit.is_some_and(|n| n <= 0)
        || form.tpm_limit.is_some_and(|n| n <= 0)
    {
        return bad_req("Invalid context, output, rate limit or idle timeout");
    }
    let result = store.with_conn(|conn| conn.execute(
        "INSERT INTO model_configs (model_id, display_name, max_ctx, max_tokens, rpm_limit, tpm_limit,
                                    keep_hot, idle_timeout_sec, enabled, updated_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
         ON CONFLICT(model_id) DO UPDATE SET display_name=excluded.display_name,
             max_ctx=excluded.max_ctx, max_tokens=excluded.max_tokens, rpm_limit=excluded.rpm_limit,
             tpm_limit=excluded.tpm_limit, keep_hot=excluded.keep_hot, idle_timeout_sec=excluded.idle_timeout_sec,
             enabled=excluded.enabled, updated_at=excluded.updated_at",
        params![id, form.display_name.trim(), form.max_ctx, form.max_tokens, form.rpm_limit,
            form.tpm_limit, form.keep_hot, form.idle_timeout_sec, form.enabled, unix_now_f64()],
    ));
    match result {
        Ok(1) => ok_json(json!({"status":"ok", "model_id":id})),
        _ => err_500("Unable to save model policy"),
    }
}
