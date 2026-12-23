use std::collections::{HashMap, HashSet};

use crate::store::StoreSnapshot;
use crate::types::{MemoryRecord, RecalledItem, RetrievalParams, RetrievalResult};

#[inline]
fn is_no_space_script(ch: char) -> bool {
    matches!(
        ch,
        '\u{1780}'..='\u{17FF}' // Khmer (incl. combining vowels/coeng)
            | '\u{0E00}'..='\u{0E7F}' // Thai (incl. combining marks)
            | '\u{3040}'..='\u{30FF}' // Hiragana & Katakana
            | '\u{3400}'..='\u{4DBF}' // CJK Extension A
            | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
            | '\u{AC00}'..='\u{D7AF}' // Hangul Syllables
    )
}

fn push_script_ngrams(run: &[char], out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    if run.len() <= 2 {
        out.push(run.iter().collect());
        return;
    }
    for win in run.windows(2) {
        out.push(win.iter().collect());
    }
    for win in run.windows(3) {
        out.push(win.iter().collect());
    }
}

/// Tokenizes text keeping path/symbol forms intact alongside split subtokens
/// and overlapping character n-grams for whitespace-less scripts (Khmer/Thai/CJK).
pub fn tokenize_terms(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let trimmed = raw
            .trim_matches(|c: char| {
                !c.is_alphanumeric()
                    && !is_no_space_script(c)
                    && c != '_'
                    && c != '/'
                    && c != '.'
                    && c != ':'
            })
            .to_lowercase();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().any(is_no_space_script) {
            let mut latin = String::new();
            let mut script_run: Vec<char> = Vec::new();
            for ch in trimmed.chars() {
                if is_no_space_script(ch) {
                    if !latin.is_empty() {
                        out.push(std::mem::take(&mut latin));
                    }
                    script_run.push(ch);
                } else if ch.is_alphanumeric() || ch == '_' || ch == '/' || ch == '.' || ch == ':' {
                    if !script_run.is_empty() {
                        push_script_ngrams(&script_run, &mut out);
                        script_run.clear();
                    }
                    latin.push(ch);
                } else {
                    if !script_run.is_empty() {
                        push_script_ngrams(&script_run, &mut out);
                        script_run.clear();
                    }
                    if !latin.is_empty() {
                        out.push(std::mem::take(&mut latin));
                    }
                }
            }
            if !script_run.is_empty() {
                push_script_ngrams(&script_run, &mut out);
            }
            if !latin.is_empty() {
                out.push(latin);
            }
            continue;
        }
        out.push(trimmed.clone());
        if trimmed.contains('/') || trimmed.contains('.') || trimmed.contains(':') || trimmed.contains('_') {
            for part in trimmed.split(|c: char| !c.is_alphanumeric()) {
                if part.chars().count() >= 2 {
                    out.push(part.to_owned());
                }
            }
        }
    }
    out
}

/// Sparse L2-normalized TF + entity vector for diversity / leverage calculations.
pub(crate) fn feature_vector(rec: &MemoryRecord) -> HashMap<String, f64> {
    let mut tf: HashMap<String, f64> = HashMap::new();
    for tok in tokenize_terms(&rec.text) {
        *tf.entry(tok).or_insert(0.0) += 1.0;
    }
    for tok in tokenize_terms(&rec.key) {
        *tf.entry(tok).or_insert(0.0) += 1.25;
    }
    for ent in &rec.entities {
        *tf.entry(format!("ent:{}", ent.to_ascii_lowercase())).or_insert(0.0) += 2.0;
    }
    for v in tf.values_mut() {
        *v = 1.0 + v.ln();
    }
    let norm = tf.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        for v in tf.values_mut() {
            *v /= norm;
        }
    }
    tf
}

fn sparse_dot(a: &HashMap<String, f64>, b: &HashMap<String, f64>) -> f64 {
    let (small, big) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small
        .iter()
        .filter_map(|(k, v)| big.get(k).map(|bv| v * bv))
        .sum()
}

/// Computes leave-one-out leverage per byte `psi_i = delta_i / max(bytes_i, 1)`
/// for a candidate eviction band using squared residual norm against the remaining records.
pub(crate) fn compute_loo_leverage_per_byte(
    band: &[&MemoryRecord],
    eps: f64,
) -> Vec<(u64, f64)> {
    if band.is_empty() {
        return Vec::new();
    }
    let vecs: Vec<HashMap<String, f64>> = band.iter().map(|r| feature_vector(r)).collect();
    let mut out = Vec::with_capacity(band.len());
    for i in 0..band.len() {
        // Maximum cosine overlap with peers approximates redundancy -> lower residual delta_i.
        let mut max_sim_sq = 0.0_f64;
        for j in 0..band.len() {
            if i == j {
                continue;
            }
            let sim = sparse_dot(&vecs[i], &vecs[j]);
            let sim_sq = (sim * sim).clamp(0.0, 1.0);
            if sim_sq > max_sim_sq {
                max_sim_sq = sim_sq;
            }
        }
        let residual_sq = (1.0 - max_sim_sq).max(0.0);
        let delta_i = (1.0 + residual_sq / eps.max(1e-6)).ln();
        let bytes = band[i].accounted_bytes().max(1) as f64;
        out.push((band[i].id, delta_i / bytes));
    }
    out
}

/// Lock-free coarse-to-fine retrieval:
/// BM25 -> 1-hop entity graph diffusion -> epistemic zero-inject gate ->
/// incremental Gram-Schmidt Log-Det diversity selection under byte budget.
pub fn retrieve(
    snapshot: &StoreSnapshot,
    query: &str,
    params: &RetrievalParams,
) -> RetrievalResult {
    let n = snapshot.records.len();
    if n == 0 || query.trim().is_empty() || params.top_k == 0 {
        return RetrievalResult {
            items: Vec::new(),
            gated: true,
            max_score: 0.0,
        };
    }

    let q_terms = tokenize_terms(query);
    if q_terms.is_empty() {
        return RetrievalResult {
            items: Vec::new(),
            gated: true,
            max_score: 0.0,
        };
    }
    let q_unique: HashSet<&str> = q_terms.iter().map(String::as_str).collect();

    // 1. Okapi BM25 over snapshot records.
    let mut doc_terms: Vec<HashMap<String, usize>> = Vec::with_capacity(n);
    let mut doc_lens: Vec<usize> = Vec::with_capacity(n);
    let mut df: HashMap<String, usize> = HashMap::new();
    for rec in &snapshot.records {
        let mut counts: HashMap<String, usize> = HashMap::new();
        let mut len = 0usize;
        for tok in tokenize_terms(&rec.text).into_iter().chain(tokenize_terms(&rec.key)) {
            *counts.entry(tok).or_insert(0) += 1;
            len += 1;
        }
        for ent in &rec.entities {
            *counts.entry(ent.to_ascii_lowercase()).or_insert(0) += 1;
            len += 1;
        }
        for k in counts.keys() {
            *df.entry(k.clone()).or_insert(0) += 1;
        }
        doc_terms.push(counts);
        doc_lens.push(len.max(1));
    }
    let avgdl = (doc_lens.iter().sum::<usize>() as f64 / n as f64).max(1.0);
    let k1 = 1.2_f64;
    let b = 0.75_f64;

    let mut bm25 = vec![0.0_f64; n];
    for i in 0..n {
        let dl = doc_lens[i] as f64;
        let mut score = 0.0_f64;
        for &qt in &q_unique {
            if let Some(&tf_u) = doc_terms[i].get(qt) {
                let tf = tf_u as f64;
                let df_t = *df.get(qt).unwrap_or(&0) as f64;
                let idf = (((n as f64 - df_t + 0.5) / (df_t + 0.5)) + 1.0).ln();
                let denom = tf + k1 * (1.0 - b + b * dl / avgdl);
                score += idf * (tf * (k1 + 1.0) / denom);
            }
        }
        bm25[i] = score;
    }

    // 2. 1-hop entity/symbol graph diffusion.
    let id_to_idx: HashMap<u64, usize> = snapshot
        .records
        .iter()
        .enumerate()
        .map(|(idx, r)| (r.id, idx))
        .collect();
    let mut deg = vec![0.0_f64; n];
    for e in &snapshot.edges {
        if let (Some(&u), Some(&v)) = (id_to_idx.get(&e.src), id_to_idx.get(&e.dst)) {
            deg[u] += e.weight as f64;
            deg[v] += e.weight as f64;
        }
    }
    let mut diffused = bm25.clone();
    for e in &snapshot.edges {
        if let (Some(&u), Some(&v)) = (id_to_idx.get(&e.src), id_to_idx.get(&e.dst)) {
            let w = e.weight as f64;
            if deg[u] > 0.0 {
                diffused[v] += params.diffusion_damping * (w / deg[u]) * bm25[u];
            }
            if deg[v] > 0.0 {
                diffused[u] += params.diffusion_damping * (w / deg[v]) * bm25[v];
            }
        }
    }

    // 3. Epistemic zero-inject gate.
    let max_score = diffused.iter().copied().fold(0.0_f64, f64::max);
    if max_score < params.tau_gate {
        return RetrievalResult {
            items: Vec::new(),
            gated: true,
            max_score,
        };
    }

    // 4. Cap to top_m candidates and run incremental Gram-Schmidt Log-Det selection.
    let mut cand_indices: Vec<usize> = (0..n).filter(|&i| diffused[i] > 0.0).collect();
    cand_indices.sort_by(|&a, &b| {
        diffused[b]
            .total_cmp(&diffused[a])
            .then_with(|| snapshot.records[a].id.cmp(&snapshot.records[b].id))
    });
    cand_indices.truncate(params.top_m_candidates.max(params.top_k));

    let mut cand_vecs: Vec<HashMap<String, f64>> = cand_indices
        .iter()
        .map(|&idx| feature_vector(&snapshot.records[idx]))
        .collect();

    let mut basis: Vec<HashMap<String, f64>> = Vec::with_capacity(params.top_k);
    let mut chosen_mask = vec![false; cand_indices.len()];
    let mut selected = Vec::with_capacity(params.top_k);
    let mut used_bytes = 0usize;
    let eps = params.ridge_eps.max(1e-6);

    for _ in 0..params.top_k {
        let mut best_pos: Option<usize> = None;
        let mut best_gain = -1.0_f64;
        for (ci, &rec_idx) in cand_indices.iter().enumerate() {
            if chosen_mask[ci] {
                continue;
            }
            let rec = &snapshot.records[rec_idx];
            let rec_bytes = rec.text.len() + 16;
            if !selected.is_empty() && used_bytes + rec_bytes > params.max_inject_bytes {
                continue;
            }
            // Residual squared norm after projecting out current orthonormal basis Q.
            let v = &cand_vecs[ci];
            let mut norm_sq: f64 = v.values().map(|x| x * x).sum();
            for q in &basis {
                let proj = sparse_dot(v, q);
                norm_sq -= proj * proj;
            }
            let res_sq = norm_sq.max(0.0);
            let gain = diffused[rec_idx] * (1.0 + res_sq / eps).ln();
            if gain > best_gain {
                best_gain = gain;
                best_pos = Some(ci);
            }
        }
        let Some(ci) = best_pos else {
            break;
        };
        chosen_mask[ci] = true;
        let rec_idx = cand_indices[ci];
        let rec = snapshot.records[rec_idx].clone();
        used_bytes += rec.text.len() + 16;
        selected.push(RecalledItem {
            record: rec,
            score: diffused[rec_idx],
        });

        // Orthogonalize chosen vector against basis and append if non-degenerate.
        let mut residual = std::mem::take(&mut cand_vecs[ci]);
        for q in &basis {
            let proj = sparse_dot(&residual, q);
            if proj.abs() > 1e-12 {
                for (k, qv) in q {
                    *residual.entry(k.clone()).or_insert(0.0) -= proj * qv;
                }
            }
        }
        let r_norm = residual.values().map(|x| x * x).sum::<f64>().sqrt();
        if r_norm > 1e-6 {
            for val in residual.values_mut() {
                *val /= r_norm;
            }
            basis.push(residual);
        }
    }

    RetrievalResult {
        items: selected,
        gated: false,
        max_score,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_terms_handles_khmer_thai_cjk_unicode_and_paths() {
        let kh = tokenize_terms("សួស្តីពិភពលោក");
        assert!(kh.len() > 2, "expected khmer ngrams, got {kh:?}");

        let cjk = tokenize_terms("你好世界");
        assert!(cjk.contains(&"你好".to_string()) && cjk.contains(&"你好世".to_string()), "cjk={cjk:?}");

        let uni = tokenize_terms("CAFÉ src/main.rs");
        assert!(uni.contains(&"café".to_string()), "uni={uni:?}");
        assert!(uni.contains(&"src/main.rs".to_string()) && uni.contains(&"main".to_string()), "uni={uni:?}");
    }
}
