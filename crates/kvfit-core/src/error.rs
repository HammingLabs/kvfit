//! Typed error definitions for `kvfit-core`.

use thiserror::Error;

/// Errors returned by `kvfit-core` parsing, validation, and computation APIs.
#[derive(Debug, Error)]
pub enum KvfitError {
    /// Raw JSON input failed to deserialize.
    #[error("invalid JSON input: {0}")]
    InvalidJson(#[from] serde_json::Error),

    /// Parsed JSON did not represent an object or was missing a required field.
    #[error("invalid model configuration: {message}")]
    InvalidConfig {
        /// Human-readable explanation of the configuration error.
        message: String,
    },
}
