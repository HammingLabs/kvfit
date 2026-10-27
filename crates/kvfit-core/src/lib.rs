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
pub mod flags;
pub mod hardware;
pub mod memory;
pub mod model;
pub mod prefix;
pub mod queueing;
pub mod roofline;
pub mod sim;

use error::KvfitError;
use flags::{synthesize_flags, ServingRecommendation};
use hardware::{CalibrationProfile, GpuSpec};
use memory::{MemoryBudget, MemoryConfig};
use model::ModelSpec;
use queueing::{analyze_queueing, QueueingDiagnostic, SlaSpec, WorkloadSpec};
use roofline::RooflineModel;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sim::arrivals::ArrivalProcess;
use sim::metrics::{CliffComparison, SimMetrics};
use sim::{run_simulation, sweep_saturation_cliff, SimConfig};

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

/// Complete end-to-end offline sizing request shared by `kvfit-cli` and `kvfit-wasm`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizingRequest {
    /// Display or Hugging Face repo identifier used in synthesized launch commands.
    pub model_id: String,
    /// Parsed model architectural specification.
    pub model: ModelSpec,
    /// Target GPU specification.
    pub gpu: GpuSpec,
    /// PagedAttention memory and TP configuration.
    pub memory: MemoryConfig,
    /// Roofline efficiency profile (default priors or `kvfit calibrate` profile).
    pub calibration: CalibrationProfile,
    /// Target arrival rate, context lengths, burstiness, and prefix-hit assumptions.
    pub workload: WorkloadSpec,
    /// Tail-latency SLA thresholds.
    pub sla: SlaSpec,
    /// Deterministic DES execution controls.
    pub sim: SimConfig,
    /// Number of RPS points in the Uniform vs. Bursty saturation sweep (default `10`).
    pub sweep_points: usize,
}

/// End-to-end versioned sizing report returned by [`analyze`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizingReport {
    /// Structured output schema version.
    pub schema_version: u32,
    /// `kvfit-core` crate version.
    pub kvfit_version: String,
    /// Model identifier echoed from the request.
    pub model_id: String,
    /// Normalized model summary.
    pub model: ModelSpec,
    /// Selected GPU specification.
    pub gpu: GpuSpec,
    /// Roofline efficiency parameters used (explicitly flagging uncalibrated priors).
    pub calibration: CalibrationProfile,
    /// Exact PagedAttention memory budget and warnings.
    pub memory: MemoryBudget,
    /// Closed-form Kingman G/G/1 and Little's Law queueing baseline.
    pub queueing: QueueingDiagnostic,
    /// Continuous-batching DES metrics at the requested operating point (`workload.rps`).
    pub simulation: SimMetrics,
    /// Uniform vs. Bursty saturation cliff sweep.
    pub cliff: CliffComparison,
    /// Synthesized `vllm serve` and `sglang.launch_server` commands and replica counts.
    pub recommendation: ServingRecommendation,
}

/// Runs the complete offline sizing pipeline: memory budget -> roofline -> Kingman queueing
/// -> continuous-batching DES -> Uniform vs. Bursty cliff sweep -> serving flag synthesis.
///
/// # Errors
///
/// Returns [`KvfitError::InvalidInput`] if GPU, memory, calibration, workload, or SLA inputs fail validation.
pub fn analyze(req: &SizingRequest) -> Result<SizingReport, KvfitError> {
    let budget = MemoryBudget::compute(&req.model, &req.gpu, &req.memory)?;
    let roofline =
        RooflineModel::new(&req.model, &req.gpu, &req.memory, &budget, &req.calibration)?;
    let queueing = analyze_queueing(&roofline, &req.memory, &req.workload)?;

    let process = ArrivalProcess::from_cv2(req.workload.arrival_cv2);
    let simulation = run_simulation(
        &req.model,
        &req.memory,
        &budget,
        &roofline,
        &req.workload,
        &process,
        req.sla,
        &req.sim,
    )?;

    let cliff = sweep_saturation_cliff(
        &req.model,
        &req.memory,
        &budget,
        &roofline,
        &req.workload,
        req.sla,
        &req.sim,
        queueing.effective_service_rps,
        req.sweep_points.max(4),
    )?;

    let recommendation = synthesize_flags(
        &req.model_id,
        &req.model,
        &req.gpu,
        &req.memory,
        &budget,
        &req.workload,
        req.sla,
        &cliff,
    );

    Ok(SizingReport {
        schema_version: SCHEMA_VERSION,
        kvfit_version: VERSION.to_owned(),
        model_id: req.model_id.clone(),
        model: req.model.clone(),
        gpu: req.gpu.clone(),
        calibration: req.calibration.clone(),
        memory: budget,
        queueing,
        simulation,
        cliff,
        recommendation,
    })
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
