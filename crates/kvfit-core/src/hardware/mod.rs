//! Embedded production GPU roofline catalog and empirical efficiency calibration profiles.

use serde::{Deserialize, Serialize};

use crate::error::KvfitError;
use crate::model::attention::DType;

/// Number of bytes in one gibibyte (`1024^3`).
pub const GIB: u64 = 1024 * 1024 * 1024;

/// Intra-node GPU interconnect family used to estimate TP all-reduce latency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterconnectKind {
    /// PCIe Gen 4 x16 (~32 GB/s unidirectional).
    Pcie4,
    /// PCIe Gen 5 x16 (~64 GB/s unidirectional).
    Pcie5,
    /// NVIDIA NVLink 3 (A100 SXM, ~300 GB/s unidirectional).
    NvLink3,
    /// NVIDIA NVLink 4 (H100/H200 SXM, ~450 GB/s unidirectional).
    NvLink4,
    /// NVIDIA NVLink 5 (B200 SXM, ~900 GB/s unidirectional).
    NvLink5,
    /// AMD Infinity Fabric (MI300X, ~448 GB/s unidirectional).
    InfinityFabric,
}

impl InterconnectKind {
    /// Typical per-collective base synchronization latency in microseconds (`alpha_lat`).
    #[must_use]
    pub const fn base_allreduce_latency_us(self) -> f64 {
        match self {
            Self::Pcie4 => 22.0,
            Self::Pcie5 => 18.0,
            Self::NvLink3 => 8.0,
            Self::NvLink4 => 6.0,
            Self::NvLink5 => 4.5,
            Self::InfinityFabric => 7.5,
        }
    }
}

/// Hardware specification for a single GPU accelerator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuSpec {
    /// Canonical catalog identifier (e.g., `H100-80GB-SXM`).
    pub name: String,
    /// Total HBM/GDDR capacity in GiB.
    pub vram_gib: u32,
    /// Peak memory bandwidth in TB/s.
    pub hbm_bw_tb_s: f64,
    /// Dense (non-sparse 2:4) BF16/FP16 Tensor Core peak compute in TFLOPS.
    pub bf16_tflops: f64,
    /// Dense FP8 Tensor Core peak compute in TFLOPS, if supported natively in hardware.
    pub fp8_tflops: Option<f64>,
    /// Unidirectional intra-node interconnect bandwidth in GB/s.
    pub interconnect_bw_gb_s: f64,
    /// Interconnect technology family.
    pub interconnect: InterconnectKind,
    /// True if hardware supports native FP8 KV-cache scaling without software dequant fallback.
    pub supports_fp8_kv: bool,
    /// Indicative on-demand cloud hourly price in USD (for relative cost-per-SLA comparisons).
    pub indicative_hourly_usd: f64,
}

impl GpuSpec {
    /// Total VRAM capacity in bytes (`vram_gib * 1024^3`).
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        (self.vram_gib as u64) * GIB
    }

    /// Peak HBM bandwidth in bytes per second.
    #[must_use]
    pub fn hbm_bw_bytes_per_s(&self) -> f64 {
        self.hbm_bw_tb_s * 1.0e12
    }

    /// Effective dense peak FLOP/s for the selected weight dtype.
    #[must_use]
    pub fn peak_flops(&self, weight_dtype: DType) -> f64 {
        let tflops = match weight_dtype {
            DType::Fp8 | DType::Int8 => self.fp8_tflops.unwrap_or(self.bf16_tflops),
            DType::Fp32 => self.bf16_tflops * 0.5,
            DType::Bf16 | DType::Fp16 | DType::Int4 => self.bf16_tflops,
        };
        tflops * 1.0e12
    }

    /// Unidirectional interconnect bandwidth in bytes per second.
    #[must_use]
    pub fn interconnect_bw_bytes_per_s(&self) -> f64 {
        self.interconnect_bw_gb_s * 1.0e9
    }

    /// Parses a custom GPU specification from JSON (`--gpu-spec`).
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidJson`] on malformed JSON or [`KvfitError::InvalidInput`]
    /// if VRAM, bandwidth, or TFLOPS values are non-positive.
    pub fn from_json(raw_json: &str) -> Result<Self, KvfitError> {
        let spec: Self = serde_json::from_str(raw_json)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Validates numeric domains of a [`GpuSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if any physical metric is non-positive or non-finite.
    pub fn validate(&self) -> Result<(), KvfitError> {
        if self.name.trim().is_empty() {
            return Err(KvfitError::InvalidInput {
                field: "gpu.name",
                message: "GPU name must not be empty".to_owned(),
            });
        }
        if self.vram_gib == 0 {
            return Err(KvfitError::InvalidInput {
                field: "gpu.vram_gib",
                message: "VRAM must be greater than zero".to_owned(),
            });
        }
        if !self.hbm_bw_tb_s.is_finite() || self.hbm_bw_tb_s <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "gpu.hbm_bw_tb_s",
                message: "HBM bandwidth must be finite and positive".to_owned(),
            });
        }
        if !self.bf16_tflops.is_finite() || self.bf16_tflops <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "gpu.bf16_tflops",
                message: "BF16 TFLOPS must be finite and positive".to_owned(),
            });
        }
        if !self.interconnect_bw_gb_s.is_finite() || self.interconnect_bw_gb_s <= 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "gpu.interconnect_bw_gb_s",
                message: "interconnect bandwidth must be finite and positive".to_owned(),
            });
        }
        Ok(())
    }
}

/// Empirical roofline efficiency parameters (uncalibrated priors by default, overridden by `kvfit calibrate`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationProfile {
    /// GEMM compute utilization efficiency (`eta_c`, typically `0.45..0.75`, default `0.55`).
    pub eta_c: f64,
    /// HBM memory bandwidth utilization efficiency (`eta_m`, typically `0.60..0.85`, default `0.72`).
    pub eta_m: f64,
    /// Fixed per-iteration scheduler & kernel-launch overhead in milliseconds (default `0.35`).
    pub t_sched_ms: f64,
    /// Optional smooth-max exponent `p` blending compute and memory time (`None` = hard `max`).
    pub smooth_max_p: Option<f64>,
    /// True if produced by `kvfit calibrate` against a live endpoint; false for default priors.
    pub calibrated: bool,
    /// Optional metadata recording the model/GPU/engine calibrated against.
    pub source_note: Option<String>,
}

impl Default for CalibrationProfile {
    fn default() -> Self {
        Self {
            eta_c: 0.55,
            eta_m: 0.72,
            t_sched_ms: 0.35,
            smooth_max_p: None,
            calibrated: false,
            source_note: None,
        }
    }
}

impl CalibrationProfile {
    /// Validates efficiency bounds to guarantee strictly positive step durations without `NaN`/`Inf`.
    ///
    /// # Errors
    ///
    /// Returns [`KvfitError::InvalidInput`] if any field is out of physical bounds.
    pub fn validate(&self) -> Result<(), KvfitError> {
        if !self.eta_c.is_finite() || self.eta_c <= 0.0 || self.eta_c > 1.0 {
            return Err(KvfitError::InvalidInput {
                field: "calibration.eta_c",
                message: "eta_c must be in (0.0, 1.0]".to_owned(),
            });
        }
        if !self.eta_m.is_finite() || self.eta_m <= 0.0 || self.eta_m > 1.0 {
            return Err(KvfitError::InvalidInput {
                field: "calibration.eta_m",
                message: "eta_m must be in (0.0, 1.0]".to_owned(),
            });
        }
        if !self.t_sched_ms.is_finite() || self.t_sched_ms < 0.0 {
            return Err(KvfitError::InvalidInput {
                field: "calibration.t_sched_ms",
                message: "t_sched_ms must be finite and >= 0.0".to_owned(),
            });
        }
        if let Some(p) = self.smooth_max_p {
            if !p.is_finite() || p < 1.0 {
                return Err(KvfitError::InvalidInput {
                    field: "calibration.smooth_max_p",
                    message: "smooth_max_p must be finite and >= 1.0".to_owned(),
                });
            }
        }
        Ok(())
    }
}

struct StaticGpuRow {
    name: &'static str,
    vram_gib: u32,
    hbm_bw_tb_s: f64,
    bf16_tflops: f64,
    fp8_tflops: Option<f64>,
    interconnect_bw_gb_s: f64,
    interconnect: InterconnectKind,
    supports_fp8_kv: bool,
    indicative_hourly_usd: f64,
}

const GPU_CATALOG: &[StaticGpuRow] = &[
    StaticGpuRow {
        name: "RTX-4090",
        vram_gib: 24,
        hbm_bw_tb_s: 1.008,
        bf16_tflops: 165.2,
        fp8_tflops: Some(330.3),
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie4,
        supports_fp8_kv: true,
        indicative_hourly_usd: 0.44,
    },
    StaticGpuRow {
        name: "RTX-5090",
        vram_gib: 32,
        hbm_bw_tb_s: 1.792,
        bf16_tflops: 209.5,
        fp8_tflops: Some(419.0),
        interconnect_bw_gb_s: 64.0,
        interconnect: InterconnectKind::Pcie5,
        supports_fp8_kv: true,
        indicative_hourly_usd: 0.89,
    },
    StaticGpuRow {
        name: "L4",
        vram_gib: 24,
        hbm_bw_tb_s: 0.300,
        bf16_tflops: 121.0,
        fp8_tflops: Some(242.0),
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie4,
        supports_fp8_kv: true,
        indicative_hourly_usd: 0.45,
    },
    StaticGpuRow {
        name: "A10G",
        vram_gib: 24,
        hbm_bw_tb_s: 0.600,
        bf16_tflops: 125.0,
        fp8_tflops: None,
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie4,
        supports_fp8_kv: false,
        indicative_hourly_usd: 0.75,
    },
    StaticGpuRow {
        name: "L40S",
        vram_gib: 48,
        hbm_bw_tb_s: 0.864,
        bf16_tflops: 362.0,
        fp8_tflops: Some(733.0),
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie4,
        supports_fp8_kv: true,
        indicative_hourly_usd: 1.14,
    },
    StaticGpuRow {
        name: "A100-40GB-PCIe",
        vram_gib: 40,
        hbm_bw_tb_s: 1.555,
        bf16_tflops: 312.0,
        fp8_tflops: None,
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie4,
        supports_fp8_kv: false,
        indicative_hourly_usd: 1.29,
    },
    StaticGpuRow {
        name: "A100-80GB-SXM",
        vram_gib: 80,
        hbm_bw_tb_s: 2.039,
        bf16_tflops: 312.0,
        fp8_tflops: None,
        interconnect_bw_gb_s: 300.0,
        interconnect: InterconnectKind::NvLink3,
        supports_fp8_kv: false,
        indicative_hourly_usd: 1.89,
    },
    StaticGpuRow {
        name: "H100-80GB-PCIe",
        vram_gib: 80,
        hbm_bw_tb_s: 2.000,
        bf16_tflops: 756.0,
        fp8_tflops: Some(1513.0),
        interconnect_bw_gb_s: 32.0,
        interconnect: InterconnectKind::Pcie5,
        supports_fp8_kv: true,
        indicative_hourly_usd: 2.39,
    },
    StaticGpuRow {
        name: "H100-80GB-SXM",
        vram_gib: 80,
        hbm_bw_tb_s: 3.350,
        bf16_tflops: 989.5,
        fp8_tflops: Some(1979.0),
        interconnect_bw_gb_s: 450.0,
        interconnect: InterconnectKind::NvLink4,
        supports_fp8_kv: true,
        indicative_hourly_usd: 2.89,
    },
    StaticGpuRow {
        name: "H200-141GB-SXM",
        vram_gib: 141,
        hbm_bw_tb_s: 4.800,
        bf16_tflops: 989.5,
        fp8_tflops: Some(1979.0),
        interconnect_bw_gb_s: 450.0,
        interconnect: InterconnectKind::NvLink4,
        supports_fp8_kv: true,
        indicative_hourly_usd: 3.99,
    },
    StaticGpuRow {
        name: "B200-192GB-SXM",
        vram_gib: 192,
        hbm_bw_tb_s: 8.000,
        bf16_tflops: 2250.0,
        fp8_tflops: Some(4500.0),
        interconnect_bw_gb_s: 900.0,
        interconnect: InterconnectKind::NvLink5,
        supports_fp8_kv: true,
        indicative_hourly_usd: 5.99,
    },
    StaticGpuRow {
        name: "MI300X-192GB",
        vram_gib: 192,
        hbm_bw_tb_s: 5.300,
        bf16_tflops: 1307.0,
        fp8_tflops: Some(2614.0),
        interconnect_bw_gb_s: 448.0,
        interconnect: InterconnectKind::InfinityFabric,
        supports_fp8_kv: true,
        indicative_hourly_usd: 3.29,
    },
];

/// Returns the complete built-in catalog of 12 production GPUs.
///
/// All TFLOPS figures are dense (non-sparse 2:4) Tensor Core ratings.
#[must_use]
pub fn builtin_gpus() -> Vec<GpuSpec> {
    GPU_CATALOG
        .iter()
        .map(|row| GpuSpec {
            name: row.name.to_owned(),
            vram_gib: row.vram_gib,
            hbm_bw_tb_s: row.hbm_bw_tb_s,
            bf16_tflops: row.bf16_tflops,
            fp8_tflops: row.fp8_tflops,
            interconnect_bw_gb_s: row.interconnect_bw_gb_s,
            interconnect: row.interconnect,
            supports_fp8_kv: row.supports_fp8_kv,
            indicative_hourly_usd: row.indicative_hourly_usd,
        })
        .collect()
}

/// Resolves a GPU identifier or common shorthand (case-insensitive, ignoring hyphens/spaces)
/// against the built-in 12-GPU catalog.
///
/// # Errors
///
/// Returns [`KvfitError::UnknownGpu`] if no catalog entry matches `query`.
pub fn lookup_gpu(query: &str) -> Result<GpuSpec, KvfitError> {
    let norm = normalize_key(query);
    let canonical = match norm.as_str() {
        "rtx4090" | "4090" => "rtx4090",
        "rtx5090" | "5090" => "rtx5090",
        "l4" => "l4",
        "a10g" => "a10g",
        "l40s" => "l40s",
        "a10040gb" | "a10040gbpcie" | "a10040" => "a10040gbpcie",
        "a100" | "a10080gb" | "a10080gbsxm" | "a100sxm" | "a10080" => "a10080gbsxm",
        "h100pcie" | "h10080gbpcie" => "h10080gbpcie",
        "h100" | "h100sxm" | "h10080gb" | "h10080gbsxm" => "h10080gbsxm",
        "h200" | "h200sxm" | "h200141gb" | "h200141gbsxm" => "h200141gbsxm",
        "b200" | "b200sxm" | "b200192gb" | "b200192gbsxm" => "b200192gbsxm",
        "mi300x" | "mi300x192gb" => "mi300x192gb",
        other => other,
    };

    builtin_gpus()
        .into_iter()
        .find(|gpu| normalize_key(&gpu.name) == canonical)
        .ok_or_else(|| KvfitError::UnknownGpu {
            name: query.to_owned(),
        })
}

fn normalize_key(raw: &str) -> String {
    raw.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}
