//! Gemma 4 image token expansion and context budget accounting.

use crate::error::{MmError, Result};
use crate::vision::GEMMA4_MAX_SUPPORTED_SOFT_TOKENS;

/// Beginning-of-image token ID for Gemma 4.
pub const GEMMA4_BOI_TOKEN_ID: u32 = 255_999;
/// Image soft-token placeholder ID for Gemma 4.
pub const GEMMA4_IMAGE_SOFT_TOKEN_ID: u32 = 258_880;
/// End-of-image token ID for Gemma 4.
pub const GEMMA4_EOI_TOKEN_ID: u32 = 258_882;
/// Canonical text placeholder spliced into normalized OpenAI message content.
pub const IMAGE_PLACEHOLDER_STR: &str = "<|image|>";

/// Expand each placeholder token into `[BOI, SOFT * N_soft, EOI]` using Gemma 4 defaults.
pub fn expand_image_tokens(token_ids: &[u32], soft_token_counts: &[u32]) -> Result<Vec<u32>> {
    let placeholder = if token_ids.contains(&GEMMA4_IMAGE_SOFT_TOKEN_ID) {
        GEMMA4_IMAGE_SOFT_TOKEN_ID
    } else {
        GEMMA4_BOI_TOKEN_ID
    };
    expand_image_tokens_with(
        token_ids,
        soft_token_counts,
        placeholder,
        GEMMA4_BOI_TOKEN_ID,
        GEMMA4_IMAGE_SOFT_TOKEN_ID,
        GEMMA4_EOI_TOKEN_ID,
        GEMMA4_MAX_SUPPORTED_SOFT_TOKENS,
    )
}

/// Expand each `placeholder_token_id` into `[boi_token_id, soft_token_id * N_soft, eoi_token_id]`.
///
/// If the tokenizer split `<|image|>` into subwords so fewer placeholder tokens appear than
/// `soft_token_counts.len()`, remaining image spans are prepended in order (matching
/// `multimodal.py:754-758`).
pub fn expand_image_tokens_with(
    token_ids: &[u32],
    soft_token_counts: &[u32],
    placeholder_token_id: u32,
    boi_token_id: u32,
    soft_token_id: u32,
    eoi_token_id: u32,
    max_soft_tokens: u32,
) -> Result<Vec<u32>> {
    if soft_token_counts.is_empty() {
        return Ok(token_ids.to_vec());
    }

    let mut total_vision_tokens: usize = 0;
    for (idx, &n_soft) in soft_token_counts.iter().enumerate() {
        if n_soft < 1 || n_soft > max_soft_tokens {
            return Err(MmError::invalid_image_tokens(format!(
                "Image {idx} soft token count {n_soft} out of bounds [1, {max_soft_tokens}]"
            )));
        }
        total_vision_tokens += (n_soft as usize) + 2;
    }

    let mut expanded = Vec::with_capacity(token_ids.len() + total_vision_tokens);
    let mut img_idx: usize = 0;
    let n_imgs = soft_token_counts.len();

    for &tid in token_ids {
        if tid == placeholder_token_id && img_idx < n_imgs {
            let n_soft = soft_token_counts[img_idx] as usize;
            expanded.push(boi_token_id);
            expanded.resize(expanded.len() + n_soft, soft_token_id);
            expanded.push(eoi_token_id);
            img_idx += 1;
        } else {
            expanded.push(tid);
        }
    }

    // Split-placeholder prepend fallback: matches Python `expanded = prefix + expanded` per remaining image.
    if img_idx < n_imgs {
        let mut final_buf = Vec::with_capacity(expanded.len() + total_vision_tokens);
        // Each subsequent remaining image was prepended in front of the previous one in Python,
        // so iterating remaining images in reverse yields the exact same prefix sequence in O(N).
        for &n_soft in soft_token_counts[img_idx..].iter().rev() {
            final_buf.push(boi_token_id);
            final_buf.resize(final_buf.len() + (n_soft as usize), soft_token_id);
            final_buf.push(eoi_token_id);
        }
        final_buf.extend_from_slice(&expanded);
        return Ok(final_buf);
    }

    Ok(expanded)
}

/// Return total prompt tokens consumed by images (`N_soft + 2` per image for BOI/EOI).
#[inline]
pub fn estimate_vision_token_budget(soft_token_counts: &[u32]) -> usize {
    soft_token_counts.iter().map(|&n| (n as usize) + 2).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_replaces_placeholders_in_order() {
        let ph = 999_999;
        let ids = [10, ph, 20, ph, 30];
        let expanded = expand_image_tokens_with(
            &ids,
            &[4, 2],
            ph,
            GEMMA4_BOI_TOKEN_ID,
            GEMMA4_IMAGE_SOFT_TOKEN_ID,
            GEMMA4_EOI_TOKEN_ID,
            GEMMA4_MAX_SUPPORTED_SOFT_TOKENS,
        )
        .unwrap();
        let expected = vec![
            10, 255_999, 258_880, 258_880, 258_880, 258_880, 258_882, 20, 255_999, 258_880,
            258_880, 258_882, 30,
        ];
        assert_eq!(expanded, expected);
        assert_eq!(estimate_vision_token_budget(&[4, 2]), 10);
    }

    #[test]
    fn expand_split_placeholder_prepends_remaining() {
        let ids = [10, 20];
        let expanded = expand_image_tokens(&ids, &[2, 1]).unwrap();
        // Python loop: first prepends [BOI, S, S, EOI], then prepends [BOI, S, EOI] in front.
        let expected = vec![
            255_999, 258_880, 258_882, 255_999, 258_880, 258_880, 258_882, 10, 20,
        ];
        assert_eq!(expanded, expected);
    }

    #[test]
    fn expand_rejects_out_of_bounds_soft_count() {
        let err = expand_image_tokens(&[1, 2], &[0]).unwrap_err();
        assert_eq!(err.code(), "invalid_image_tokens");
        // High-detail budget up to 1120 is supported
        let ok_hi = expand_image_tokens(&[1, GEMMA4_IMAGE_SOFT_TOKEN_ID, 2], &[1120]).unwrap();
        assert_eq!(ok_hi.len(), 2 + 2 + 1120);
        let err2 = expand_image_tokens(&[1, 2], &[1121]).unwrap_err();
        assert_eq!(err2.code(), "invalid_image_tokens");
    }
}
