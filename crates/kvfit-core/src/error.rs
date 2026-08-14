//! Typed error definitions for `kvfit-core`.

use thiserror::Error;

/// Errors returned by `kvfit-core` parsing, validation, and computation APIs.
#[derive(Debug, Error)]
pub enum KvfitError {
    /// Raw JSON input failed to deserialize.
    #[error("invalid JSON input: {0}")]
    InvalidJson(#[from] serde_json::Error),

    /// Parsed JSON did not represent a valid Hugging Face model configuration.
    #[error("invalid model configuration: {message}")]
    InvalidConfig {
        /// Human-readable explanation of the configuration error.
        message: String,
    },

    /// Requested GPU name was not found in the built-in hardware catalog.
    #[error("unknown GPU `{name}` (run `kvfit` or check hardware catalog for supported GPUs)")]
    UnknownGpu {
        /// Unrecognized GPU identifier supplied by caller.
        name: String,
    },

    /// Numeric or structural input failed domain validation.
    #[error("invalid input `{field}`: {message}")]
    InvalidInput {
        /// Parameter name that failed validation.
        field: &'static str,
        /// Explanation of the domain constraint violated.
        message: String,
    },
}
