//! Pure GPU profile selection from observed hardware identity, compute capability,
//! model track and an optional explicit override.
//!
//! Selection is deliberately independent of engine resolution: it never inspects
//! model paths or engine binaries. Missing or contradictory signals preserve the
//! existing configuration instead of guessing a profile.

use serde::{Deserialize, Serialize};

/// Compute capability reported by the DGX GB10 (`sm_121a`).
pub const GB10_COMPUTE_CAPABILITY: (u32, u32) = (12, 1);
/// Compute capability reported by the RTX 5070 Ti (`sm_120a`).
pub const RTX_5070_TI_COMPUTE_CAPABILITY: (u32, u32) = (12, 0);
/// Compute capability reported by the Ampere RTX 3050 (`sm_86`).
pub const RTX_3050_COMPUTE_CAPABILITY: (u32, u32) = (8, 6);

/// Canonical hardware profiles matching `normalize_gpu_profile` in
/// `engines/zako/tools/model_registry.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuProfile {
    #[serde(rename = "sm_86")]
    Sm86,
    #[serde(rename = "sm_120a")]
    Sm120a,
    #[serde(rename = "gb10")]
    Gb10,
}

impl GpuProfile {
    pub fn canonical_key(self) -> &'static str {
        match self {
            Self::Sm86 => "sm_86",
            Self::Sm120a => "sm_120a",
            Self::Gb10 => "gb10",
        }
    }

    pub fn compute_capability(self) -> (u32, u32) {
        match self {
            Self::Sm86 => RTX_3050_COMPUTE_CAPABILITY,
            Self::Sm120a => RTX_5070_TI_COMPUTE_CAPABILITY,
            Self::Gb10 => GB10_COMPUTE_CAPABILITY,
        }
    }

    /// Map a compute capability to a profile. Unknown capabilities yield `None`.
    pub fn from_capability(capability: (u32, u32)) -> Option<Self> {
        match capability {
            RTX_3050_COMPUTE_CAPABILITY => Some(Self::Sm86),
            RTX_5070_TI_COMPUTE_CAPABILITY => Some(Self::Sm120a),
            GB10_COMPUTE_CAPABILITY => Some(Self::Gb10),
            _ => None,
        }
    }

    /// Map a GPU identity string (device name or profile alias) to a profile.
    /// Full `nvidia-smi` names such as `NVIDIA GeForce RTX 5070 Ti` are accepted.
    pub fn from_identity(identity: &str) -> Option<Self> {
        let name = normalize_token(identity);
        if name.is_empty() {
            return None;
        }
        if name.contains("gb10")
            || name.contains("dgx spark")
            || name.contains("dgxspark")
            || name.contains("sm 121")
            || name.contains("sm121")
            || name == "spark"
        {
            return Some(Self::Gb10);
        }
        if name.contains("5070 ti")
            || name.contains("5070ti")
            || name.contains("sm 120")
            || name.contains("sm120")
            || name.contains("blackwell")
        {
            return Some(Self::Sm120a);
        }
        if name.contains("3050")
            || name.contains("sm 86")
            || name.contains("sm86")
            || name.contains("ampere")
            || name.contains("centurion")
        {
            return Some(Self::Sm86);
        }
        None
    }

    /// Model tracks that this profile can serve, mirroring the ranking tracks in
    /// `model_registry.py`. Generic tracks such as `core` are accepted everywhere.
    pub fn compatible_tracks(self) -> &'static [&'static str] {
        match self {
            Self::Sm86 => &["core", "gguf", "lamq14", "iq3 xxs", "nvfp4", "auto"],
            Self::Sm120a => &[
                "core", "lamq14", "gemma4", "glimmer", "nvfp4", "glfp4", "gguf", "iq3 xxs", "auto",
            ],
            Self::Gb10 => &[
                "core", "lamq14", "gemma4", "glimmer", "gb10", "nvfp4", "g4fp4", "glfp4", "gguf", "iq3 xxs", "auto",
            ],
        }
    }

    pub fn supports_track(self, track: &str) -> bool {
        let track = normalize_token(track);
        track.is_empty() || self.compatible_tracks().contains(&track.as_str())
    }
}

/// Why a hardware-derived profile was not selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuProfilePreserved {
    MissingIdentity,
    UnknownIdentity,
    MissingCapability,
    UnknownCapability,
    ConflictingSignals,
    IncompatibleTrack,
}

/// Result of profile selection. `Overridden` and `Preserved` both mean the
/// existing configuration must be left untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuProfileSelection {
    Selected(GpuProfile),
    Overridden(GpuProfile),
    Preserved(GpuProfilePreserved),
}

impl GpuProfileSelection {
    /// Profile to keep in configuration, if any.
    pub fn effective(self) -> Option<GpuProfile> {
        match self {
            Self::Selected(profile) | Self::Overridden(profile) => Some(profile),
            Self::Preserved(_) => None,
        }
    }

    /// Profile detected from hardware, ignoring an explicit override.
    pub fn detected(self) -> Option<GpuProfile> {
        match self {
            Self::Selected(profile) => Some(profile),
            _ => None,
        }
    }
}

/// Select a GPU profile from explicit signals. An explicit override always wins.
/// Identity and capability must both be present, agree, and remain compatible
/// with the model track; otherwise the selection is preserved unchanged.
pub fn select_gpu_profile(
    identity: Option<&str>,
    capability: Option<(u32, u32)>,
    track: Option<&str>,
    explicit_override: Option<GpuProfile>,
) -> GpuProfileSelection {
    if let Some(profile) = explicit_override {
        return GpuProfileSelection::Overridden(profile);
    }

    let identity = identity.map(str::trim).unwrap_or("");
    if identity.is_empty() {
        return GpuProfileSelection::Preserved(GpuProfilePreserved::MissingIdentity);
    }
    let Some(identity_profile) = GpuProfile::from_identity(identity) else {
        return GpuProfileSelection::Preserved(GpuProfilePreserved::UnknownIdentity);
    };

    let Some(capability) = capability else {
        return GpuProfileSelection::Preserved(GpuProfilePreserved::MissingCapability);
    };
    let Some(capability_profile) = GpuProfile::from_capability(capability) else {
        return GpuProfileSelection::Preserved(GpuProfilePreserved::UnknownCapability);
    };

    if identity_profile != capability_profile {
        return GpuProfileSelection::Preserved(GpuProfilePreserved::ConflictingSignals);
    }

    if let Some(track) = track {
        if !identity_profile.supports_track(track) {
            return GpuProfileSelection::Preserved(GpuProfilePreserved::IncompatibleTrack);
        }
    }

    GpuProfileSelection::Selected(identity_profile)
}

/// Parse a compute capability such as `12.1`, `12.1a` or `sm_121`.
pub fn parse_compute_capability(raw: &str) -> Option<(u32, u32)> {
    let trimmed = raw.trim();
    let (had_sm_prefix, body) = match trimmed
        .strip_prefix("sm_")
        .or_else(|| trimmed.strip_prefix("sm"))
    {
        Some(rest) => (true, rest),
        None => (false, trimmed),
    };
    if let Some((major, minor)) = body.split_once('.') {
        let major: u32 = major.parse().ok()?;
        let minor_digits: String = minor.chars().take_while(char::is_ascii_digit).collect();
        if minor_digits.is_empty() {
            return None;
        }
        return Some((major, minor_digits.parse().ok()?));
    }
    // Compact CUDA arch form requires the `sm` prefix: `sm86` -> (8, 6),
    // `sm120` -> (12, 0), `sm121` -> (12, 1).
    if !had_sm_prefix || !body.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let digits = body;
    let split = if digits.len() <= 2 {
        1
    } else {
        digits.len() - 1
    };
    let (major, minor) = digits.split_at(split);
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn normalize_token(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut last_space = false;
    for ch in raw.trim().to_ascii_lowercase().chars() {
        let ch = if ch == '-' || ch == '_' { ' ' } else { ch };
        if ch.is_whitespace() {
            if !last_space && !out.is_empty() {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb10_identity_and_capability_select_gb10() {
        assert_eq!(
            select_gpu_profile(Some("NVIDIA GB10"), Some((12, 1)), Some("core"), None),
            GpuProfileSelection::Selected(GpuProfile::Gb10)
        );
    }

    #[test]
    fn rtx_5070_ti_identity_and_capability_select_sm120a() {
        assert_eq!(
            select_gpu_profile(
                Some("NVIDIA GeForce RTX 5070 Ti"),
                Some((12, 0)),
                Some("lamq14"),
                None
            ),
            GpuProfileSelection::Selected(GpuProfile::Sm120a)
        );
    }

    #[test]
    fn missing_signals_preserve_configuration() {
        assert_eq!(
            select_gpu_profile(None, Some((12, 1)), None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::MissingIdentity)
        );
        assert_eq!(
            select_gpu_profile(Some("GB10"), None, None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::MissingCapability)
        );
        assert_eq!(
            select_gpu_profile(Some("mystery gpu"), Some((12, 1)), None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::UnknownIdentity)
        );
        assert_eq!(
            select_gpu_profile(Some("GB10"), Some((11, 8)), None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::UnknownCapability)
        );
    }

    #[test]
    fn conflicting_identity_and_capability_preserve_configuration() {
        assert_eq!(
            select_gpu_profile(Some("GB10"), Some((12, 0)), None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::ConflictingSignals)
        );
        assert_eq!(
            select_gpu_profile(Some("RTX 5070 Ti"), Some((12, 1)), None, None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::ConflictingSignals)
        );
    }

    #[test]
    fn incompatible_track_preserves_configuration() {
        assert_eq!(
            select_gpu_profile(Some("RTX 5070 Ti"), Some((12, 0)), Some("gb10"), None),
            GpuProfileSelection::Preserved(GpuProfilePreserved::IncompatibleTrack)
        );
    }

    #[test]
    fn explicit_override_wins_over_every_signal() {
        assert_eq!(
            select_gpu_profile(
                Some("GB10"),
                Some((12, 0)),
                Some("gb10"),
                Some(GpuProfile::Sm120a)
            ),
            GpuProfileSelection::Overridden(GpuProfile::Sm120a)
        );
        assert_eq!(
            select_gpu_profile(None, None, None, Some(GpuProfile::Gb10)),
            GpuProfileSelection::Overridden(GpuProfile::Gb10)
        );
    }

    #[test]
    fn identity_aliases_normalize() {
        assert_eq!(
            GpuProfile::from_identity("dgx-spark"),
            Some(GpuProfile::Gb10)
        );
        assert_eq!(
            GpuProfile::from_identity("sm_120a"),
            Some(GpuProfile::Sm120a)
        );
        assert_eq!(GpuProfile::from_identity("sm_121"), Some(GpuProfile::Gb10));
        assert_eq!(
            GpuProfile::from_identity("centurion"),
            Some(GpuProfile::Sm86)
        );
        assert_eq!(
            GpuProfile::from_identity("RTX_3050"),
            Some(GpuProfile::Sm86)
        );
        assert_eq!(GpuProfile::from_identity("  "), None);
    }

    #[test]
    fn iq3_xxs_track_is_supported_everywhere() {
        for profile in [GpuProfile::Sm86, GpuProfile::Sm120a, GpuProfile::Gb10] {
            assert!(profile.supports_track("iq3_xxs"), "{profile:?}");
            assert!(profile.supports_track("IQ3-XXS"), "{profile:?}");
        }
        assert!(GpuProfile::Sm86.supports_track("nvfp4"));
        assert!(!GpuProfile::Sm86.supports_track("gb10"));
    }

    #[test]
    fn compute_capability_parses_explicit_strings() {
        assert_eq!(parse_compute_capability("12.1"), Some((12, 1)));
        assert_eq!(parse_compute_capability("12.1a"), Some((12, 1)));
        assert_eq!(parse_compute_capability("sm_120"), Some((12, 0)));
        assert_eq!(parse_compute_capability("sm_86"), Some((8, 6)));
        assert_eq!(parse_compute_capability("8.6"), Some((8, 6)));
        assert_eq!(parse_compute_capability("12"), None);
        assert_eq!(parse_compute_capability(""), None);
    }
}
