//! Minimal Hugging Face `config.json` fetcher with local disk caching and `HF_TOKEN` support.
//!
//! Fetches only `config.json` (never model weights) and supports direct local file paths.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;
use kvfit_core::model::ModelSpec;

/// Loaded model configuration alongside its display identifier and resolved source path/URL.
#[derive(Debug, Clone)]
pub struct LoadedModel {
    /// Model display ID (e.g., `Qwen/Qwen3-32B` or local file stem).
    pub model_id: String,
    /// Raw JSON text of `config.json`.
    pub raw_json: String,
    /// Parsed canonical [`ModelSpec`].
    pub spec: ModelSpec,
    /// Origin string (`local file`, `cache`, or `huggingface`).
    pub source: String,
}

/// Loads a [`ModelSpec`] from a local JSON file path, `~/.cache/kvfit/configs/`,
/// or `https://huggingface.co/<repo>/resolve/main/config.json`.
///
/// # Errors
///
/// Returns an error string if the file cannot be read, the HTTP request fails (including gated 401/403),
/// or the JSON fails [`ModelSpec::from_hf_config_json`].
pub async fn load_model_spec(model_arg: &str, no_cache: bool) -> Result<LoadedModel, String> {
    let as_path = Path::new(model_arg);
    if as_path.is_file() {
        let raw_json = fs::read_to_string(as_path)
            .map_err(|err| format!("failed to read {}: {err}", as_path.display()))?;
        let spec = ModelSpec::from_hf_config_json(&raw_json)
            .map_err(|err| format!("invalid config in {}: {err}", as_path.display()))?;
        let model_id = as_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(model_arg)
            .to_owned();
        return Ok(LoadedModel {
            model_id,
            raw_json,
            spec,
            source: format!("local:{}", as_path.display()),
        });
    }

    let cache_path = cache_file_for_repo(model_arg);
    if !no_cache {
        if let Some(ref path) = cache_path {
            if path.is_file() {
                if let Ok(raw_json) = fs::read_to_string(path) {
                    if let Ok(spec) = ModelSpec::from_hf_config_json(&raw_json) {
                        return Ok(LoadedModel {
                            model_id: model_arg.to_owned(),
                            raw_json,
                            spec,
                            source: format!("cache:{}", path.display()),
                        });
                    }
                }
            }
        }
    }

    let url = format!("https://huggingface.co/{model_arg}/resolve/main/config.json");
    let client = reqwest::Client::builder()
        .user_agent(format!("kvfit/{}", kvfit_core::VERSION))
        .build()
        .map_err(|err| format!("failed to construct HTTP client: {err}"))?;

    let mut req = client.get(&url);
    if let Ok(token) = env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            req = req.bearer_auth(token.trim());
        }
    }

    let resp = req
        .send()
        .await
        .map_err(|err| format!("failed to fetch {url}: {err}"))?;
    let status = resp.status();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        return Err(format!(
            "Hugging Face returned HTTP {status} for {model_arg}; set HF_TOKEN for gated models or pass a local config.json path"
        ));
    }
    if !status.is_success() {
        return Err(format!("Hugging Face returned HTTP {status} for {url}"));
    }

    let raw_json = resp
        .text()
        .await
        .map_err(|err| format!("failed reading response body from {url}: {err}"))?;
    let spec = ModelSpec::from_hf_config_json(&raw_json)
        .map_err(|err| format!("failed parsing config.json from {model_arg}: {err}"))?;

    if let Some(ref path) = cache_path {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(path, &raw_json);
    }

    Ok(LoadedModel {
        model_id: model_arg.to_owned(),
        raw_json,
        spec,
        source: format!("huggingface:{model_arg}"),
    })
}

fn cache_file_for_repo(repo_id: &str) -> Option<PathBuf> {
    let dirs = ProjectDirs::from("com", "hamminglabs", "kvfit")?;
    let sanitized: String = repo_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Some(
        dirs.cache_dir()
            .join("configs")
            .join(format!("{sanitized}.json")),
    )
}
