//! Bounded, thread-safe content-hash (SHA-256) LRU cache for preprocessed images.
//!
//! Avoids re-decoding PNG/JPEG and running CPU Lanczos/Catmull-Rom resize + patchify
//! on historical screenshots resent on every turn of multi-turn agent loops.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::vision::ProcessedImage;

/// Default maximum cached image entries.
pub const DEFAULT_IMAGE_CACHE_MAX_ENTRIES: usize = 64;
/// Default maximum cached pixel/patch buffer bytes (~128 MiB).
pub const DEFAULT_IMAGE_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Vision model family discriminator for image preprocessing cache keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisionModelKind {
    Gemma4,
    Qwen4,
    Glimmer,
}

/// Content-addressed key for preprocessed vision outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageCacheKey {
    pub model_kind: VisionModelKind,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
    pub sha256: [u8; 32],
}

impl ImageCacheKey {
    /// Compute a SHA-256 content-hash key for raw encoded image bytes + model parameters.
    pub fn from_bytes(
        model_kind: VisionModelKind,
        param0: u32,
        param1: u32,
        param2: u32,
        raw_bytes: &[u8],
    ) -> Self {
        let digest = Sha256::digest(raw_bytes);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&digest);
        Self {
            model_kind,
            param0,
            param1,
            param2,
            sha256,
        }
    }

    pub fn for_qwen4(raw_bytes: &[u8], max_soft_tokens: u32) -> Self {
        Self::from_bytes(VisionModelKind::Qwen4, max_soft_tokens, 0, 0, raw_bytes)
    }

    pub fn for_gemma4(
        raw_bytes: &[u8],
        patch_size: u32,
        pooling_kernel_size: u32,
        max_soft_tokens: u32,
    ) -> Self {
        Self::from_bytes(
            VisionModelKind::Gemma4,
            max_soft_tokens,
            patch_size,
            pooling_kernel_size,
            raw_bytes,
        )
    }

    pub fn for_glimmer(raw_bytes: &[u8], max_soft_tokens: u32) -> Self {
        Self::from_bytes(VisionModelKind::Glimmer, max_soft_tokens, 0, 0, raw_bytes)
    }
}

/// Snapshot of [`ImagePreprocessCache`] utilization and hit/miss counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageCacheStats {
    pub entries: usize,
    pub total_bytes: usize,
    pub max_entries: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

/// Estimated heap memory footprint of a [`ProcessedImage`] in bytes.
#[inline]
pub fn processed_image_bytes(img: &ProcessedImage) -> usize {
    img.patches_f32
        .len()
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(
            img.coords_i32
                .len()
                .saturating_mul(std::mem::size_of::<[i32; 2]>()),
        )
}

struct CacheEntry {
    image: Arc<ProcessedImage>,
    bytes: usize,
}

struct LruInner {
    map: HashMap<ImageCacheKey, CacheEntry>,
    /// Front = LRU, Back = MRU. With `max_entries <= 64`, linear touch is < 100 ns.
    order: VecDeque<ImageCacheKey>,
    total_bytes: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
}

/// Thread-safe, entry- and byte-bounded SHA-256 LRU cache for [`ProcessedImage`].
pub struct ImagePreprocessCache {
    max_entries: usize,
    max_bytes: usize,
    inner: Mutex<LruInner>,
}

impl Default for ImagePreprocessCache {
    fn default() -> Self {
        Self::new(DEFAULT_IMAGE_CACHE_MAX_ENTRIES, DEFAULT_IMAGE_CACHE_MAX_BYTES)
    }
}

impl ImagePreprocessCache {
    /// Create a cache bounded by both `max_entries` and `max_bytes`.
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            inner: Mutex::new(LruInner {
                map: HashMap::with_capacity(max_entries.min(256)),
                order: VecDeque::with_capacity(max_entries.min(256)),
                total_bytes: 0,
                hits: 0,
                misses: 0,
                evictions: 0,
            }),
        }
    }

    /// Look up `key`, promoting it to MRU on hit.
    pub fn get(&self, key: &ImageCacheKey) -> Option<Arc<ProcessedImage>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = inner.map.get(key) {
            let img = Arc::clone(&entry.image);
            inner.hits = inner.hits.saturating_add(1);
            if let Some(pos) = inner.order.iter().position(|k| k == key) {
                inner.order.remove(pos);
            }
            inner.order.push_back(*key);
            Some(img)
        } else {
            inner.misses = inner.misses.saturating_add(1);
            None
        }
    }

    /// Insert `image` under `key`, evicting LRU entries as needed to respect both
    /// `max_entries` and `max_bytes`. Returns `true` if the entry was cached, or
    /// `false` if the cache is disabled (`max_entries == 0`) or the single entry
    /// exceeds `max_bytes`.
    pub fn insert(&self, key: ImageCacheKey, image: Arc<ProcessedImage>) -> bool {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return false;
        }
        let item_bytes = processed_image_bytes(&image);
        if item_bytes > self.max_bytes {
            return false;
        }

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());

        // If key already present, remove old accounting first.
        if let Some(old) = inner.map.remove(&key) {
            inner.total_bytes = inner.total_bytes.saturating_sub(old.bytes);
            if let Some(pos) = inner.order.iter().position(|k| k == &key) {
                inner.order.remove(pos);
            }
        }

        // Evict LRU entries until both entry count and byte limits fit.
        while inner.map.len() >= self.max_entries
            || inner.total_bytes.saturating_add(item_bytes) > self.max_bytes
        {
            let Some(victim_key) = inner.order.pop_front() else {
                break;
            };
            if let Some(victim) = inner.map.remove(&victim_key) {
                inner.total_bytes = inner.total_bytes.saturating_sub(victim.bytes);
                inner.evictions = inner.evictions.saturating_add(1);
            }
        }

        inner.total_bytes = inner.total_bytes.saturating_add(item_bytes);
        inner.map.insert(
            key,
            CacheEntry {
                image,
                bytes: item_bytes,
            },
        );
        inner.order.push_back(key);
        true
    }

    /// Look up `key`; on miss, run `compute()` outside the lock, cache the result, and return it.
    pub fn get_or_try_insert_with<F>(&self, key: ImageCacheKey, compute: F) -> Result<Arc<ProcessedImage>>
    where
        F: FnOnce() -> Result<ProcessedImage>,
    {
        if let Some(hit) = self.get(&key) {
            return Ok(hit);
        }
        let computed = Arc::new(compute()?);
        self.insert(key, Arc::clone(&computed));
        Ok(computed)
    }

    /// Return a snapshot of current cache metrics.
    pub fn stats(&self) -> ImageCacheStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        ImageCacheStats {
            entries: inner.map.len(),
            total_bytes: inner.total_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
            hits: inner.hits,
            misses: inner.misses,
            evictions: inner.evictions,
        }
    }

    /// Clear all cached entries (preserves cumulative hit/miss/eviction counters).
    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.map.clear();
        inner.order.clear();
        inner.total_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::VisionProfileNs;

    fn dummy_image(n_patches: u32, patch_dim: u32) -> ProcessedImage {
        ProcessedImage {
            patches_f32: vec![0.25; (n_patches * patch_dim) as usize],
            coords_i32: (0..n_patches).map(|i| [0, i as i32]).collect(),
            grid_h: 1,
            grid_w: n_patches,
            n_patches,
            n_soft_tokens: 1,
            patch_dim,
            profile_ns: VisionProfileNs::default(),
        }
    }

    #[test]
    fn cache_hit_and_miss_with_distinct_params() {
        let cache = ImagePreprocessCache::new(8, 1024 * 1024);
        let k_qwen = ImageCacheKey::for_qwen4(b"png-bytes-a", 1024);
        let k_qwen_small = ImageCacheKey::for_qwen4(b"png-bytes-a", 512);
        let k_gemma = ImageCacheKey::for_gemma4(b"png-bytes-a", 16, 3, 560);

        assert!(cache.get(&k_qwen).is_none());
        let img = Arc::new(dummy_image(4, 16));
        assert!(cache.insert(k_qwen, Arc::clone(&img)));

        let hit = cache.get(&k_qwen).expect("must hit");
        assert!(Arc::ptr_eq(&hit, &img));
        assert!(cache.get(&k_qwen_small).is_none());
        assert!(cache.get(&k_gemma).is_none());

        let st = cache.stats();
        assert_eq!(st.entries, 1);
        assert_eq!(st.hits, 1);
        assert_eq!(st.misses, 3);
        assert_eq!(st.evictions, 0);
    }

    #[test]
    fn cache_evicts_lru_by_entry_count() {
        let cache = ImagePreprocessCache::new(2, 1024 * 1024);
        let k1 = ImageCacheKey::for_qwen4(b"img-1", 1024);
        let k2 = ImageCacheKey::for_qwen4(b"img-2", 1024);
        let k3 = ImageCacheKey::for_qwen4(b"img-3", 1024);

        cache.insert(k1, Arc::new(dummy_image(2, 8)));
        cache.insert(k2, Arc::new(dummy_image(2, 8)));
        // Touch k1 so k2 becomes LRU.
        assert!(cache.get(&k1).is_some());
        cache.insert(k3, Arc::new(dummy_image(2, 8)));

        assert!(cache.get(&k1).is_some(), "k1 was recently used");
        assert!(cache.get(&k2).is_none(), "k2 should have been evicted as LRU");
        assert!(cache.get(&k3).is_some(), "k3 was just inserted");
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().entries, 2);
    }

    #[test]
    fn cache_evicts_lru_by_byte_budget_and_skips_oversized_item() {
        // Each dummy_image(10, 16) = 10*16*4 + 10*8 = 640 + 80 = 720 bytes.
        let one = dummy_image(10, 16);
        let item_bytes = processed_image_bytes(&one);
        assert_eq!(item_bytes, 720);

        let cache = ImagePreprocessCache::new(64, item_bytes * 2);
        let k1 = ImageCacheKey::for_qwen4(b"a", 1024);
        let k2 = ImageCacheKey::for_qwen4(b"b", 1024);
        let k3 = ImageCacheKey::for_qwen4(b"c", 1024);
        let k_big = ImageCacheKey::for_qwen4(b"huge", 1024);

        assert!(cache.insert(k1, Arc::new(dummy_image(10, 16))));
        assert!(cache.insert(k2, Arc::new(dummy_image(10, 16))));
        assert_eq!(cache.stats().total_bytes, item_bytes * 2);

        // Inserting k3 exceeds byte budget -> evicts k1.
        assert!(cache.insert(k3, Arc::new(dummy_image(10, 16))));
        assert!(cache.get(&k1).is_none());
        assert!(cache.get(&k2).is_some());
        assert!(cache.get(&k3).is_some());
        assert_eq!(cache.stats().total_bytes, item_bytes * 2);
        assert_eq!(cache.stats().evictions, 1);

        // Oversized single item (> max_bytes) is rejected cleanly without evicting existing entries.
        assert!(!cache.insert(k_big, Arc::new(dummy_image(100, 16))));
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(cache.stats().total_bytes, item_bytes * 2);
    }
}
