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


/// Beginning-of-vision token ID for Qwen4 (`<|vision_start|>`).
pub const QWEN4_BOI_TOKEN_ID: u32 = 248_053;
/// Image pad placeholder token ID for Qwen4 (`<|image_pad|>`).
pub const QWEN4_IMAGE_TOKEN_ID: u32 = 248_056;
/// End-of-vision token ID for Qwen4 (`<|vision_end|>`).
pub const QWEN4_EOI_TOKEN_ID: u32 = 248_054;
/// Maximum supported merged visual tokens per Qwen4 image (e.g., 1280x1280 / 32^2 = 1600).
pub const QWEN4_MAX_SUPPORTED_SOFT_TOKENS: u32 = 1_600;

/// Expand each placeholder token into `[QWEN4_BOI, QWEN4_IMAGE * N_soft, QWEN4_EOI]`.
pub fn expand_qwen4_image_tokens(token_ids: &[u32], soft_token_counts: &[u32]) -> Result<Vec<u32>> {
    let placeholder = if token_ids.contains(&QWEN4_IMAGE_TOKEN_ID) {
        QWEN4_IMAGE_TOKEN_ID
    } else {
        QWEN4_BOI_TOKEN_ID
    };
    expand_image_tokens_with(
        token_ids,
        soft_token_counts,
        placeholder,
        QWEN4_BOI_TOKEN_ID,
        QWEN4_IMAGE_TOKEN_ID,
        QWEN4_EOI_TOKEN_ID,
        QWEN4_MAX_SUPPORTED_SOFT_TOKENS,
    )
}


/// Beginning-of-image token ID for Muse Glimmer 1.5 (`<|image_start|>`).
pub const GLIMMER_BOI_TOKEN_ID: u32 = 200_080;
/// End-of-image token ID for Muse Glimmer 1.5 (`<|image_end|>`).
pub const GLIMMER_EOI_TOKEN_ID: u32 = 200_081;
/// Image placeholder token ID for Muse Glimmer 1.5 (`<|image|>`).
pub const GLIMMER_PLACEHOLDER_TOKEN_ID: u32 = 200_090;
/// Image patch token ID for Muse Glimmer 1.5 (`<|patch|>`).
pub const GLIMMER_IMAGE_TOKEN_ID: u32 = 200_092;
/// Maximum supported merged visual tokens per Muse Glimmer image.
pub const GLIMMER_MAX_SUPPORTED_SOFT_TOKENS: u32 = 4_096;

/// Expand each placeholder token into `[GLIMMER_BOI, GLIMMER_IMAGE * N_soft, GLIMMER_EOI]`.
pub fn expand_glimmer_image_tokens(
    token_ids: &[u32],
    soft_token_counts: &[u32],
) -> Result<Vec<u32>> {
    let placeholder = if token_ids.contains(&GLIMMER_IMAGE_TOKEN_ID) {
        GLIMMER_IMAGE_TOKEN_ID
    } else if token_ids.contains(&GLIMMER_PLACEHOLDER_TOKEN_ID) {
        GLIMMER_PLACEHOLDER_TOKEN_ID
    } else {
        GLIMMER_BOI_TOKEN_ID
    };
    expand_image_tokens_with(
        token_ids,
        soft_token_counts,
        placeholder,
        GLIMMER_BOI_TOKEN_ID,
        GLIMMER_IMAGE_TOKEN_ID,
        GLIMMER_EOI_TOKEN_ID,
        GLIMMER_MAX_SUPPORTED_SOFT_TOKENS,
    )
}

/// Expand each `placeholder_token_id` into `[boi_token_id, soft_token_id * N_soft, eoi_token_id]`.
///
/// Prepend missing placeholders so spans consume counts in embedding payload order.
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

    let matched = token_ids
        .iter()
        .filter(|&&tid| tid == placeholder_token_id)
        .take(n_imgs)
        .count();
    let prefix = std::iter::repeat_n(placeholder_token_id, n_imgs - matched);
    for tid in prefix.chain(token_ids.iter().copied()) {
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
    fn expand_preserves_payload_order_with_missing_placeholders() {
        let ph = GEMMA4_IMAGE_SOFT_TOKEN_ID;
        let first = [255_999, ph, ph, 258_882];
        let second = [255_999, ph, 258_882];
        let third = [255_999, ph, ph, ph, 258_882];
        let counts = [2, 1, 3];
        assert_eq!(
            expand_image_tokens(&[10, 20], &counts).unwrap(),
            [&first[..], &second, &third, &[10, 20]].concat()
        );
        assert_eq!(
            expand_image_tokens(&[10, ph, 20], &counts).unwrap(),
            [&first[..], &second, &[10], &third, &[20]].concat()
        );
        let ids = [10, ph, 20, ph, 30, ph];
        assert_eq!(
            expand_image_tokens(&ids, &counts).unwrap(),
            [&[10][..], &first, &[20], &second, &[30], &third].concat()
        );
        assert_eq!(expand_image_tokens(&ids, &[]).unwrap(), ids);
    }

    #[test]
    fn expand_rejects_out_of_bounds_soft_count() {
        let err = expand_image_tokens(&[10, GEMMA4_IMAGE_SOFT_TOKEN_ID], &[0, 1]).unwrap_err();
        assert_eq!(err.code(), "invalid_image_tokens");
        // High-detail budget up to 1120 is supported
        let ok_hi = expand_image_tokens(&[1, GEMMA4_IMAGE_SOFT_TOKEN_ID, 2], &[1120]).unwrap();
        assert_eq!(ok_hi.len(), 2 + 2 + 1120);
        let err2 = expand_image_tokens(&[10, GEMMA4_IMAGE_SOFT_TOKEN_ID], &[1, 1121]).unwrap_err();
        assert_eq!(err2.code(), "invalid_image_tokens");
    }

    #[test]
    fn expand_glimmer_image_tokens_wraps_boi_and_eoi() {
        let ids = [1, GLIMMER_IMAGE_TOKEN_ID, 2];
        let expanded = expand_glimmer_image_tokens(&ids, &[3]).unwrap();
        assert_eq!(
            expanded,
            vec![
                1,
                GLIMMER_BOI_TOKEN_ID,
                GLIMMER_IMAGE_TOKEN_ID,
                GLIMMER_IMAGE_TOKEN_ID,
                GLIMMER_IMAGE_TOKEN_ID,
                GLIMMER_EOI_TOKEN_ID,
                2
            ]
        );
    }
}
