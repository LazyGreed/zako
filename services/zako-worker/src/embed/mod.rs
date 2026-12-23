//! Native Rust feature-hashed subword L2-normalized embedder and BM25+subword reranker.
//!
//! Serves `/v1/embeddings` and `/v1/rerank` directly on every worker with zero
//! external runtime dependencies, and acts as the deterministic fallback when
//! dedicated `zako-embed` weights are not loaded.

use std::collections::{HashMap, HashSet};

pub const DEFAULT_EMBED_DIM: usize = 384;
pub const MAX_EMBED_DIM: usize = 4096;

#[inline]
fn fnv1a_64(bytes: &[u8], seed: u64) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3u64);
    }
    h
}

fn tokenize_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Deterministic feature-hashed subword + word-unigram/bigram L2-normalized embedding.
pub fn embed_text_lexical(text: &str, dim: usize) -> Vec<f32> {
    let d = dim.clamp(1, MAX_EMBED_DIM);
    let mut vec = vec![0.0f32; d];
    let words = tokenize_words(text);
    if words.is_empty() {
        // Stable non-zero unit vector for empty/whitespace-only inputs.
        vec[0] = 1.0;
        return vec;
    }

    let mut add_feat = |bytes: &[u8], weight: f32, seed: u64| {
        let h = fnv1a_64(bytes, seed);
        let idx = (h as usize) % d;
        let sign = if (h >> 63) == 0 { 1.0f32 } else { -1.0f32 };
        vec[idx] += sign * weight;
    };

    // Word unigrams (weight 1.0)
    for w in &words {
        add_feat(w.as_bytes(), 1.0, 0x1111_2222_3333_4444);
        // Character 3..=5-grams for morphological / multilingual / typo resilience (weight 0.35)
        let chars: Vec<char> = w.chars().collect();
        if chars.len() >= 3 {
            let mut padded = Vec::with_capacity(chars.len() + 2);
            padded.push('^');
            padded.extend_from_slice(&chars);
            padded.push('$');
            for n in 3..=5 {
                if padded.len() < n {
                    continue;
                }
                for win in padded.windows(n) {
                    let s: String = win.iter().collect();
                    add_feat(s.as_bytes(), 0.35, 0x5555_6666_7777_8888u64.wrapping_add(n as u64));
                }
            }
        }
    }

    // Word bigrams (weight 0.6)
    for pair in words.windows(2) {
        let mut bi = String::with_capacity(pair[0].len() + pair[1].len() + 1);
        bi.push_str(&pair[0]);
        bi.push(' ');
        bi.push_str(&pair[1]);
        add_feat(bi.as_bytes(), 0.6, 0x9999_aaaa_bbbb_cccc);
    }

    let norm = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in &mut vec {
            *x *= inv;
        }
    } else {
        vec[0] = 1.0;
    }
    vec
}

/// Encode little-endian IEEE-754 `f32` slice as standard RFC 4648 base64 (OpenAI `encoding_format: "base64"`).
pub fn encode_f32_base64(values: &[f32]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn char_trigrams(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut set = HashSet::new();
    if chars.len() < 3 {
        if !chars.is_empty() {
            set.insert(chars.into_iter().collect());
        }
        return set;
    }
    for win in chars.windows(3) {
        set.insert(win.iter().collect());
    }
    set
}

/// Score each document against `query` using Okapi BM25 combined with subword cosine + trigram overlap.
/// Returns normalized relevance scores in `[0.0, 1.0]`.
pub fn score_bm25_subword(query: &str, docs: &[String]) -> Vec<f32> {
    if docs.is_empty() {
        return Vec::new();
    }
    let q_terms = tokenize_words(query);
    let q_trigrams = char_trigrams(query);
    let q_vec = embed_text_lexical(query, DEFAULT_EMBED_DIM);

    let doc_tokens: Vec<Vec<String>> = docs.iter().map(|d| tokenize_words(d)).collect();
    let n_docs = docs.len() as f32;
    let avg_dl = (doc_tokens.iter().map(|t| t.len()).sum::<usize>() as f32 / n_docs).max(1.0);

    let mut df: HashMap<&str, usize> = HashMap::new();
    for toks in &doc_tokens {
        let uniq: HashSet<&str> = toks.iter().map(|s| s.as_str()).collect();
        for term in uniq {
            *df.entry(term).or_insert(0) += 1;
        }
    }

    let k1 = 1.5f32;
    let b = 0.75f32;
    let mut raw_bm25 = Vec::with_capacity(docs.len());
    let mut max_bm25 = 0.0f32;

    for toks in &doc_tokens {
        let dl = toks.len() as f32;
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for t in toks {
            *tf.entry(t.as_str()).or_insert(0) += 1;
        }
        let mut score = 0.0f32;
        for qt in &q_terms {
            let f = *tf.get(qt.as_str()).unwrap_or(&0) as f32;
            if f <= 0.0 {
                continue;
            }
            let n_q = *df.get(qt.as_str()).unwrap_or(&0) as f32;
            let idf = ((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0).ln().max(0.0);
            score += idf * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avg_dl))));
        }
        if score > max_bm25 {
            max_bm25 = score;
        }
        raw_bm25.push(score);
    }

    let mut scores = Vec::with_capacity(docs.len());
    for (idx, doc) in docs.iter().enumerate() {
        let bm25_norm = if max_bm25 > 1e-9 {
            raw_bm25[idx] / max_bm25
        } else {
            0.0
        };
        let d_vec = embed_text_lexical(doc, DEFAULT_EMBED_DIM);
        let cos = q_vec
            .iter()
            .zip(d_vec.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            .clamp(0.0, 1.0);
        let d_tri = char_trigrams(doc);
        let tri_overlap = if q_trigrams.is_empty() {
            0.0
        } else {
            let inter = q_trigrams.intersection(&d_tri).count() as f32;
            (inter / q_trigrams.len() as f32).clamp(0.0, 1.0)
        };
        let blended = (0.55 * bm25_norm + 0.30 * cos + 0.15 * tri_overlap).clamp(0.0, 1.0);
        scores.push(blended);
    }
    scores
}

/// Approximate prompt token count for usage accounting.
pub fn estimate_tokens(text: &str) -> u32 {
    if text.trim().is_empty() {
        0
    } else {
        (text.len().div_ceil(4)).max(1) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_embedding_is_unit_normalized_and_discriminative() {
        let a = embed_text_lexical("rust async tokio http server", 384);
        let b = embed_text_lexical("rust tokio async web server", 384);
        let c = embed_text_lexical("banana mango smoothie recipe", 384);

        let norm_a = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_a - 1.0).abs() < 1e-4, "norm_a={norm_a}");
        let sim_ab: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        let sim_ac: f32 = a.iter().zip(&c).map(|(x, y)| x * y).sum();
        assert!(sim_ab > sim_ac + 0.3, "sim_ab={sim_ab} sim_ac={sim_ac}");
    }

    #[test]
    fn base64_f32_encoding_matches_ieee754_le() {
        let enc = encode_f32_base64(&[1.0f32, -0.5f32]);
        // 1.0f32 LE = 00 00 80 3f; -0.5f32 LE = 00 00 00 bf -> 8 bytes -> 12 base64 chars
        assert_eq!(enc, "AACAPwAAAL8=");
    }

    #[test]
    fn bm25_subword_reranker_ranks_relevant_doc_first() {
        let docs = vec![
            "chocolate cake baking temperature".to_string(),
            "zako CUDA prefix KV cache eviction policy".to_string(),
            "gardening tips for summer tomatoes".to_string(),
        ];
        let scores = score_bm25_subword("prefix KV cache eviction in zako", &docs);
        assert_eq!(scores.len(), 3);
        assert!(scores[1] > scores[0] && scores[1] > scores[2], "scores={scores:?}");
    }
}
