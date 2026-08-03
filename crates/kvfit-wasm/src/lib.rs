//! Thin `wasm-bindgen` bindings over `kvfit-core`.

#![forbid(unsafe_code)]
#![warn(clippy::all, clippy::pedantic)]

use kvfit_core::{inspect_config_header, SCHEMA_VERSION, VERSION};
use wasm_bindgen::prelude::*;

/// Returns the `kvfit-core` crate version.
#[wasm_bindgen]
#[must_use]
pub fn version() -> String {
    VERSION.to_owned()
}

/// Returns the versioned JSON output schema number.
#[wasm_bindgen]
#[must_use]
pub fn schema_version() -> u32 {
    SCHEMA_VERSION
}

/// Validates a Hugging Face `config.json` string and returns its normalized header as JSON.
///
/// # Errors
///
/// Returns a JS error string if the input is not valid JSON or is missing required
/// top-level model metadata.
#[wasm_bindgen]
pub fn inspect_config_header_json(config_json: &str) -> Result<String, JsValue> {
    let header =
        inspect_config_header(config_json).map_err(|err| JsValue::from_str(&err.to_string()))?;
    serde_json::to_string(&header).map_err(|err| JsValue::from_str(&err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_core_metadata() {
        assert_eq!(version(), VERSION);
        assert_eq!(schema_version(), SCHEMA_VERSION);
    }
}
