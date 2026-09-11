//! Pure-Rust, WASM-safe computational engine for `kvfit`.
//!
//! `kvfit-core` contains zero async runtimes, network clients, or filesystem I/O
//! so that identical analytical models and deterministic simulations run natively
//! in `kvfit-cli` and client-side in `kvfit-wasm`.

#![forbid(unsafe_code)]
#![warn(clippy::all, clippy::pedantic)]
// Intentional crate-wide allow: structs like `MemoryConfig` and `GpuSpec` live in
// domain-named modules (`memory`, `hardware`) for ergonomic flat re-exports.
#![allow(clippy::module_name_repetitions)]

pub mod error;
pub mod hardware;
pub mod memory;
pub mod model;

use error::KvfitError;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Crate semantic version matching the workspace manifest.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version of the structured JSON output schema emitted by `kvfit`.
pub const SCHEMA_VERSION: u32 = 1;

/// High-level summary extracted during lightweight `config.json` validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigHeader {
    /// Model type identifier (from `model_type`, falling back to `text_config.model_type`).
    pub model_type: String,
    /// Declared Hugging Face architecture classes, if present.
    pub architectures: Vec<String>,
    /// True when transformer parameters are nested under `text_config` (multimodal wrappers).
    pub uses_text_config: bool,
}

/// Validates that `raw_json` is a well-formed Hugging Face `config.json` object
/// and extracts its top-level header metadata.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidJson`] if `raw_json` is not valid JSON, or
/// [`KvfitError::InvalidConfig`] if the root value is not a JSON object or lacks
/// a string `model_type` field.
pub fn inspect_config_header(raw_json: &str) -> Result<ConfigHeader, KvfitError> {
    let root: Value = serde_json::from_str(raw_json)?;
    let root_obj = root.as_object().ok_or_else(|| KvfitError::InvalidConfig {
        message: "root JSON value must be an object".to_owned(),
    })?;

    let text_obj = root_obj.get("text_config").and_then(Value::as_object);
    let uses_text_config = text_obj.is_some();

    let model_type = root_obj
        .get("model_type")
        .and_then(Value::as_str)
        .or_else(|| {
            text_obj
                .and_then(|obj| obj.get("model_type"))
                .and_then(Value::as_str)
        })
        .ok_or_else(|| KvfitError::InvalidConfig {
            message: "missing string field `model_type`".to_owned(),
        })?
        .to_owned();

    let architectures = root_obj
        .get("architectures")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default();

    Ok(ConfigHeader {
        model_type,
        architectures,
        uses_text_config,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_object_json() {
        let err = inspect_config_header("[1, 2, 3]").expect_err("array should fail");
        assert!(matches!(err, KvfitError::InvalidConfig { .. }));
    }

    #[test]
    fn rejects_missing_model_type() {
        let err = inspect_config_header(r#"{"hidden_size": 4096}"#)
            .expect_err("missing model_type should fail");
        assert!(matches!(err, KvfitError::InvalidConfig { .. }));
    }

    #[test]
    fn extracts_multimodal_text_config_header() {
        let raw = r#"{
            "architectures": ["Gemma3ForConditionalGeneration"],
            "model_type": "gemma3",
            "text_config": { "model_type": "gemma3_text" }
        }"#;
        let header = inspect_config_header(raw).expect("valid multimodal header");
        assert_eq!(header.model_type, "gemma3");
        assert_eq!(
            header.architectures,
            vec!["Gemma3ForConditionalGeneration".to_owned()]
        );
        assert!(header.uses_text_config);
    }
}
