//! Thin `wasm-bindgen` bindings over `kvfit-core` for `hamminglabs.com/tools/kvfit/`.
//!
//! All APIs use JSON-in / JSON-out strings to keep the JS glue minimal and the
//! gzipped WebAssembly binary well below 250 KB.

#![forbid(unsafe_code)]
#![warn(clippy::all, clippy::pedantic)]

use kvfit_core::hardware::{builtin_gpus, lookup_gpu, CalibrationProfile};
use kvfit_core::memory::MemoryConfig;
use kvfit_core::model::attention::DType;
use kvfit_core::model::ModelSpec;
use kvfit_core::prefix::audit_text_prompts;
use kvfit_core::queueing::{SlaSpec, WorkloadSpec};
use kvfit_core::sim::SimConfig;
use kvfit_core::{analyze, inspect_config_header, SizingRequest, SCHEMA_VERSION, VERSION};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

#[derive(Debug, Serialize)]
struct PresetModel {
    id: &'static str,
    label: &'static str,
    family: &'static str,
    config_json: &'static str,
}

const PRESET_MODELS: &[PresetModel] = &[
    PresetModel {
        id: "Qwen/Qwen3-32B",
        label: "Qwen3-32B (GQA, explicit head_dim)",
        family: "GQA",
        config_json: include_str!("../../../fixtures/configs/qwen3-32b.json"),
    },
    PresetModel {
        id: "Qwen/Qwen3-30B-A3B",
        label: "Qwen3-30B-A3B (128-expert MoE + GQA)",
        family: "MoE + GQA",
        config_json: include_str!("../../../fixtures/configs/qwen3-30b-a3b.json"),
    },
    PresetModel {
        id: "meta-llama/Llama-3.1-8B-Instruct",
        label: "Llama-3.1-8B-Instruct (GQA)",
        family: "GQA",
        config_json: include_str!("../../../fixtures/configs/llama-3.1-8b-instruct.json"),
    },
    PresetModel {
        id: "meta-llama/Llama-3.3-70B-Instruct",
        label: "Llama-3.3-70B-Instruct (GQA multi-GPU)",
        family: "GQA",
        config_json: include_str!("../../../fixtures/configs/llama-3.3-70b-instruct.json"),
    },
    PresetModel {
        id: "google/gemma-3-27b-it",
        label: "Gemma-3-27B-IT (Hybrid 5:1 SWA + multimodal)",
        family: "Hybrid SWA",
        config_json: include_str!("../../../fixtures/configs/gemma-3-27b-it.json"),
    },
    PresetModel {
        id: "deepseek-ai/DeepSeek-V3",
        label: "DeepSeek-V3 (MLA + 256-expert MoE + FP8)",
        family: "MLA + MoE",
        config_json: include_str!("../../../fixtures/configs/deepseek-v3.json"),
    },
    PresetModel {
        id: "mistralai/Mistral-7B-v0.1",
        label: "Mistral-7B-v0.1 (Pure SWA W=4096)",
        family: "Pure SWA",
        config_json: include_str!("../../../fixtures/configs/mistral-7b-v0.1.json"),
    },
];

/// Compact request payload accepted by [`analyze_config_json`].
#[derive(Debug, Deserialize)]
struct WasmAnalyzeParams {
    model_id: String,
    gpu: String,
    #[serde(default = "default_tp")]
    tp_size: u32,
    #[serde(default)]
    weight_dtype: Option<String>,
    #[serde(default = "default_kv_dtype")]
    kv_dtype: String,
    #[serde(default = "default_util")]
    gpu_memory_utilization: f64,
    #[serde(default = "default_block_size")]
    block_size: u32,
    #[serde(default = "default_batch_tokens")]
    max_num_batched_tokens: u32,
    #[serde(default = "default_prompt")]
    prompt_tokens: u32,
    #[serde(default = "default_output")]
    output_tokens: u32,
    #[serde(default = "default_rps")]
    rps: f64,
    #[serde(default = "default_cv2")]
    arrival_cv2: f64,
    #[serde(default)]
    prefix_hit_rate: f64,
    #[serde(default = "default_ttft")]
    p99_ttft_ms: f64,
    #[serde(default = "default_tpot")]
    p99_tpot_ms: f64,
    #[serde(default = "default_seed")]
    seed: u64,
}

const fn default_tp() -> u32 {
    1
}
fn default_kv_dtype() -> String {
    "bf16".to_owned()
}
const fn default_util() -> f64 {
    0.90
}
const fn default_block_size() -> u32 {
    16
}
const fn default_batch_tokens() -> u32 {
    4096
}
const fn default_prompt() -> u32 {
    2048
}
const fn default_output() -> u32 {
    256
}
const fn default_rps() -> f64 {
    4.0
}
const fn default_cv2() -> f64 {
    4.0
}
const fn default_ttft() -> f64 {
    800.0
}
const fn default_tpot() -> f64 {
    40.0
}
const fn default_seed() -> u64 {
    42
}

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

/// Returns the full built-in 12-GPU hardware catalog as JSON.
#[wasm_bindgen]
#[must_use]
pub fn list_gpus_json() -> String {
    serde_json::to_string(&builtin_gpus()).unwrap_or_else(|_| "[]".to_owned())
}

/// Returns bundled preset Hugging Face `config.json` snapshots as JSON for instant offline browser UX.
#[wasm_bindgen]
#[must_use]
pub fn list_preset_models_json() -> String {
    serde_json::to_string(PRESET_MODELS).unwrap_or_else(|_| "[]".to_owned())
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

/// Runs the complete `kvfit-core` sizing pipeline (memory budget, Kingman diagnostics,
/// continuous-batching DES, Uniform vs. Bursty cliff sweep, and serving flag synthesis).
///
/// # Errors
///
/// Returns a JS error string if JSON parsing or physical domain validation fails.
#[wasm_bindgen]
pub fn analyze_config_json(config_json: &str, request_json: &str) -> Result<String, JsValue> {
    analyze_config_impl(config_json, request_json).map_err(|msg| JsValue::from_str(&msg))
}

/// Audits a JSON array of raw prompt strings using the block-aligned local radix tree.
///
/// # Errors
///
/// Returns a JS error string if `prompts_json` is not a valid JSON string array.
#[wasm_bindgen]
pub fn audit_prefix_prompts_json(prompts_json: &str, block_size: u32) -> Result<String, JsValue> {
    let prompts: Vec<String> =
        serde_json::from_str(prompts_json).map_err(|err| JsValue::from_str(&err.to_string()))?;
    let report = audit_text_prompts(&prompts, block_size, 8192);
    serde_json::to_string(&report).map_err(|err| JsValue::from_str(&err.to_string()))
}

fn analyze_config_impl(config_json: &str, request_json: &str) -> Result<String, String> {
    let model = ModelSpec::from_hf_config_json(config_json).map_err(|e| e.to_string())?;
    let params: WasmAnalyzeParams =
        serde_json::from_str(request_json).map_err(|e| format!("invalid request JSON: {e}"))?;
    let gpu = lookup_gpu(&params.gpu).map_err(|e| e.to_string())?;

    let weight_dtype = match &params.weight_dtype {
        Some(raw) if !raw.trim().is_empty() && raw != "auto" => {
            DType::parse_str(raw).map_err(|e| e.to_string())?
        }
        _ => model.default_weight_dtype,
    };
    let kv_dtype = DType::parse_str(&params.kv_dtype).map_err(|e| e.to_string())?;

    let req = SizingRequest {
        model_id: params.model_id,
        model,
        gpu,
        memory: MemoryConfig {
            tp_size: params.tp_size,
            weight_dtype,
            kv_dtype,
            gpu_memory_utilization: params.gpu_memory_utilization,
            block_size: params.block_size,
            max_num_batched_tokens: params.max_num_batched_tokens,
            enforce_eager: false,
            dp_attention: false,
        },
        calibration: CalibrationProfile::default(),
        workload: WorkloadSpec {
            prompt_tokens_mean: params.prompt_tokens,
            prompt_tokens_cv: 0.25,
            output_tokens_mean: params.output_tokens,
            output_tokens_cv: 0.25,
            rps: params.rps,
            arrival_cv2: params.arrival_cv2,
            prefix_hit_rate: params.prefix_hit_rate,
            max_model_len: None,
        },
        sla: SlaSpec {
            p99_ttft_ms: params.p99_ttft_ms,
            p99_tpot_ms: params.p99_tpot_ms,
        },
        sim: SimConfig {
            num_requests: 500,
            warmup_requests: 50,
            max_num_seqs: 256,
            enable_prefix_caching: params.prefix_hit_rate > 0.0,
            seed: params.seed,
        },
        sweep_points: 8,
    };

    let report = analyze(&req).map_err(|e| e.to_string())?;
    serde_json::to_string(&report).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_core_metadata_and_presets() {
        assert_eq!(version(), VERSION);
        assert_eq!(schema_version(), SCHEMA_VERSION);
        let gpus: serde_json::Value =
            serde_json::from_str(&list_gpus_json()).expect("gpus JSON valid");
        assert_eq!(gpus.as_array().expect("array").len(), 12);
        let presets: serde_json::Value =
            serde_json::from_str(&list_preset_models_json()).expect("presets JSON valid");
        assert_eq!(presets.as_array().expect("array").len(), 7);
    }

    #[test]
    fn analyze_config_impl_succeeds_for_every_preset() {
        for preset in PRESET_MODELS {
            let tp = if preset.id.contains("DeepSeek-V3") {
                8
            } else if preset.id.contains("70B") {
                4
            } else {
                1
            };
            let gpu = if preset.id.contains("DeepSeek-V3") {
                "H200-141GB-SXM"
            } else {
                "H100-80GB-SXM"
            };
            let req = format!(
                r#"{{"model_id":"{}","gpu":"{gpu}","tp_size":{tp},"kv_dtype":"fp8","rps":2.0,"arrival_cv2":4.0}}"#,
                preset.id
            );
            let out = analyze_config_impl(preset.config_json, &req)
                .unwrap_or_else(|e| panic!("preset {} failed: {e}", preset.id));
            let val: serde_json::Value = serde_json::from_str(&out).expect("report JSON valid");
            assert_eq!(val["schema_version"], SCHEMA_VERSION);
        }
    }
}
