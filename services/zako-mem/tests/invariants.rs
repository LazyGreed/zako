use tempfile::tempdir;
use zako_mem::{BudgetPreset, MemError, MemoryRecord, MemoryStore, TrustTier, Zone};

#[test]
fn presets_invariants_and_cas_roundtrip() {
    let dir = tempdir().unwrap();
    for preset in [BudgetPreset::Compact, BudgetPreset::Default, BudgetPreset::Large] {
        let path = dir.path().join(format!("store_{}.zmem", preset.bytes()));
        let mut store = MemoryStore::open_or_create(path.clone(), "ns_test", preset.bytes()).unwrap();
        for i in 0..40 {
            let rec = MemoryRecord::new(
                format!("fact_{i}"),
                format!("Service endpoint port=80{i:02} path=/srv/app_{i}/main.rs"),
                TrustTier::Tool,
                Zone::TrustedFacts,
                false,
                vec![format!("app_{i}"), "rust".into()],
                1000 + i as u64,
            );
            store.commit(rec).unwrap();
            store.verify_invariants().unwrap();
            assert!(store.total_bytes_used() <= preset.bytes());
        }
        let rev = store.save_cas(0).unwrap();
        assert_eq!(rev, store.rev());

        // Stale CAS expected_rev must fail without corrupting file.
        let conflict = store.save_cas(0);
        assert!(matches!(conflict, Err(MemError::CasConflict { expected: 0, actual }) if actual == rev));

        // Reload and verify checksum + invariants.
        let reloaded = MemoryStore::load(&path).unwrap();
        assert_eq!(reloaded.rev(), rev);
        assert_eq!(reloaded.len(), store.len());
        reloaded.verify_invariants().unwrap();

        // Bit-flip corruption must fail SHA-256 verification.
        let mut raw = std::fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        std::fs::write(&path, raw).unwrap();
        assert!(matches!(MemoryStore::load(&path), Err(MemError::CorruptSnapshot(_))));
    }
}
