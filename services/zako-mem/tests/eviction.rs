use serde_json::json;
use zako_mem::assemble::inject_into_openai_value;
use zako_mem::{
    BudgetPreset, MemoryRecord, MemoryStore, RetrievalParams, TrustTier, Zone, retrieve,
};

#[test]
fn epistemic_zero_inject_gate_blocks_unrelated_queries() {
    let mut store = MemoryStore::new("gate_test", BudgetPreset::Default.bytes()).unwrap();
    store
        .commit(MemoryRecord::new(
            "db_port",
            "Postgres runs on port 5432 in container pg-main",
            TrustTier::Tool,
            Zone::TrustedFacts,
            false,
            vec!["postgres".into()],
            1,
        ))
        .unwrap();
    let snap = store.snapshot();
    let res = retrieve(&snap, "what is the capital of france", &RetrievalParams::default());
    assert!(res.gated);
    assert!(res.items.is_empty());
}

#[test]
fn logdet_diversity_prefers_distinct_facts_and_kv_prefix_stays_intact() {
    let mut store = MemoryStore::new("div_test", BudgetPreset::Default.bytes()).unwrap();
    // Two near-duplicate facts + one distinct complementary fact.
    store
        .commit(MemoryRecord::new(
            "dup1",
            "zako-fe listens on port 8990 with warm worker routing",
            TrustTier::Tool,
            Zone::TrustedFacts,
            false,
            vec!["zako-fe".into()],
            1,
        ))
        .unwrap();
    store
        .commit(MemoryRecord::new(
            "dup2",
            "zako-fe listens on port 8990 with warm worker routing enabled",
            TrustTier::Tool,
            Zone::TrustedFacts,
            false,
            vec!["zako-fe".into()],
            2,
        ))
        .unwrap();
    store
        .commit_decision(
            "distinct",
            "zako-fe session queue timeout is 30000ms in services/zako-fe/src/cluster/session.rs",
            vec!["zako-fe".into(), "session.rs".into()],
        )
        .unwrap();

    let snap = store.snapshot();
    let mut params = RetrievalParams::default();
    params.top_k = 2;
    let res = retrieve(&snap, "zako-fe port 8990 session queue timeout", &params);
    assert!(!res.gated);
    assert_eq!(res.items.len(), 2);
    let keys: Vec<&str> = res.items.iter().map(|i| i.record.key.as_str()).collect();
    assert!(keys.contains(&"distinct"), "diverse distinct fact should beat duplicate: {keys:?}");

    // Verify KV-prefix-safe injection keeps messages[0] byte-for-byte unchanged.
    let mut oai = json!({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": "STATIC_SYSTEM_PREFIX_DO_NOT_TOUCH"},
            {"role": "user", "content": "earlier turn"},
            {"role": "assistant", "content": "earlier reply"},
            {"role": "user", "content": "what is the zako-fe session timeout?"}
        ]
    });
    let changed = inject_into_openai_value(&mut oai, &res.items);
    assert!(changed);
    let msgs = oai["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 5);
    assert_eq!(msgs[0]["content"], "STATIC_SYSTEM_PREFIX_DO_NOT_TOUCH");
    assert_eq!(msgs[3]["role"], "system");
    assert!(msgs[3]["content"].as_str().unwrap().starts_with("[zako-mem]\n"));
    assert_eq!(msgs[4]["role"], "user");
    assert_eq!(msgs[4]["content"], "what is the zako-fe session timeout?");
}
