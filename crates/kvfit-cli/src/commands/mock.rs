//! Built-in deterministic OpenAI-compatible SSE mock server driven by `kvfit-core`'s
//! roofline model and block-aligned LRU prefix cache.
//!
//! Enables complete GPU-free `kvfit bench` and `kvfit calibrate` testing on macOS and Linux CI.

use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Args, ValueEnum};
use futures_util::stream::{self, Stream};
use kvfit_core::hardware::{lookup_gpu, CalibrationProfile, GpuSpec};
use kvfit_core::memory::{MemoryBudget, MemoryConfig};
use kvfit_core::model::ModelSpec;
use kvfit_core::prefix::tokenize_approx;
use kvfit_core::roofline::RooflineModel;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

use crate::hf_fetch::load_model_spec;

/// Toggle for prefix-cache simulation inside `kvfit mock-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PrefixCacheToggle {
    On,
    Off,
}

/// CLI arguments for `kvfit mock-server`.
#[derive(Debug, Args)]
pub struct MockServerArgs {
    /// Model HF repo ID or local `config.json` path driving roofline physics.
    pub model: String,

    /// Target GPU from built-in catalog.
    #[arg(long, default_value = "H100-80GB-SXM")]
    pub gpu: String,

    /// Tensor parallelism degree.
    #[arg(long, default_value_t = 1)]
    pub tp: u32,

    /// Bind host.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// Bind port.
    #[arg(long, default_value_t = 8000)]
    pub port: u16,

    /// Wall-clock time scaling factor (`1.0` = real-time, `0.01` = 100x accelerated for CI).
    #[arg(long, default_value_t = 1.0)]
    pub time_scale: f64,

    /// Enable or disable simulated block-aligned prefix caching.
    #[arg(long, value_enum, default_value_t = PrefixCacheToggle::On)]
    pub simulate_prefix_cache: PrefixCacheToggle,

    /// PagedAttention block size in tokens.
    #[arg(long, default_value_t = 16)]
    pub block_size: u32,

    /// Optional compute utilization override `eta_c` for calibration testing.
    #[arg(long)]
    pub eta_c: Option<f64>,

    /// Optional memory bandwidth utilization override `eta_m` for calibration testing.
    #[arg(long)]
    pub eta_m: Option<f64>,

    /// Optional per-step scheduler overhead override `t_sched_ms`.
    #[arg(long)]
    pub t_sched_ms: Option<f64>,
}

/// Programmatic configuration for spawning an in-process mock server (used by CLI and tests).
#[derive(Debug, Clone)]
pub struct MockServerConfig {
    /// Parsed model specification.
    pub model: ModelSpec,
    /// Target GPU specification.
    pub gpu: GpuSpec,
    /// Memory configuration.
    pub memory: MemoryConfig,
    /// Roofline efficiency parameters.
    pub calibration: CalibrationProfile,
    /// Wall-clock sleep scale factor (`(0.0, 10.0]`).
    pub time_scale: f64,
    /// Whether aligned prefix blocks hit cache and skip prefill latency.
    pub simulate_prefix_cache: bool,
}

/// Handle returned by [`spawn_mock_server`] containing bound address and shutdown trigger.
pub struct RunningMockServer {
    /// Bound local socket address.
    pub addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl RunningMockServer {
    /// Base OpenAI API URL (`http://127.0.0.1:<port>/v1`).
    #[must_use]
    pub fn base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    /// Gracefully stops the background server task.
    pub fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

struct MockState {
    roofline: RooflineModel,
    max_num_batched_tokens: u32,
    block_size: u32,
    time_scale: f64,
    simulate_prefix_cache: bool,
    active_decode_reqs: AtomicUsize,
    prefix_cache: Mutex<PrefixHashCache>,
}

struct PrefixHashCache {
    blocks: HashMap<u64, u64>,
    clock: u64,
    capacity: usize,
}

impl PrefixHashCache {
    fn new(capacity: usize) -> Self {
        Self {
            blocks: HashMap::new(),
            clock: 0,
            capacity: capacity.max(64),
        }
    }

    fn match_and_insert(&mut self, tokens: &[u32], block_size: u32) -> u32 {
        let blk = block_size.max(1) as usize;
        let full_blocks = tokens.len() / blk;
        let mut parent = 0xcbf2_9ce4_8422_2325_u64;
        let mut matched_blocks = 0_u32;
        let mut still_matching = true;

        for b_idx in 0..full_blocks {
            let slice = &tokens[b_idx * blk..(b_idx + 1) * blk];
            let mut h = parent;
            for &tok in slice {
                for byte in tok.to_le_bytes() {
                    h ^= u64::from(byte);
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
            }
            self.clock += 1;

            if still_matching {
                if let Some(ts) = self.blocks.get_mut(&h) {
                    *ts = self.clock;
                    matched_blocks += 1;
                } else {
                    still_matching = false;
                    self.insert(h);
                }
            } else {
                self.insert(h);
            }
            parent = h;
        }
        matched_blocks.saturating_mul(block_size.max(1))
    }

    fn insert(&mut self, key: u64) {
        if self.blocks.len() >= self.capacity && !self.blocks.contains_key(&key) {
            if let Some((&oldest, _)) = self.blocks.iter().min_by_key(|(_, &ts)| ts) {
                self.blocks.remove(&oldest);
            }
        }
        self.blocks.insert(key, self.clock);
    }
}

struct ActiveDecodeGuard {
    state: Arc<MockState>,
}

impl Drop for ActiveDecodeGuard {
    fn drop(&mut self) {
        self.state.active_decode_reqs.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Deserialize)]
struct CompletionRequest {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: String,
}

#[derive(Debug, Serialize)]
struct SseChunk {
    id: &'static str,
    object: &'static str,
    choices: Vec<SseChoice>,
}

#[derive(Debug, Serialize)]
struct SseChoice {
    index: u32,
    delta: SseDelta,
    finish_reason: Option<&'static str>,
}

#[derive(Debug, Serialize)]
struct SseDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'static str>,
}

/// Spawns the mock SSE server on `bind_addr` (pass port `0` for an ephemeral port).
///
/// # Errors
///
/// Returns an error string if roofline initialization or TCP binding fails.
pub async fn spawn_mock_server(
    bind_addr: SocketAddr,
    cfg: MockServerConfig,
) -> Result<RunningMockServer, String> {
    let budget =
        MemoryBudget::compute(&cfg.model, &cfg.gpu, &cfg.memory).map_err(|e| e.to_string())?;
    let roofline = RooflineModel::new(&cfg.model, &cfg.gpu, &cfg.memory, &budget, &cfg.calibration)
        .map_err(|e| e.to_string())?;

    let state = Arc::new(MockState {
        roofline,
        max_num_batched_tokens: cfg.memory.max_num_batched_tokens,
        block_size: cfg.memory.block_size,
        time_scale: cfg.time_scale.clamp(1e-4, 10.0),
        simulate_prefix_cache: cfg.simulate_prefix_cache,
        active_decode_reqs: AtomicUsize::new(0),
        prefix_cache: Mutex::new(PrefixHashCache::new(
            usize::try_from(budget.total_kv_blocks.min(65_536)).unwrap_or(4096),
        )),
    });

    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(handle_sse_completion))
        .route("/v1/completions", post(handle_sse_completion))
        .with_state(state);

    let listener = TcpListener::bind(bind_addr)
        .await
        .map_err(|err| format!("failed to bind {bind_addr}: {err}"))?;
    let addr = listener
        .local_addr()
        .map_err(|err| format!("failed to query local_addr: {err}"))?;

    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let server = axum::serve(listener, app).with_graceful_shutdown(async move {
            let _ = rx.await;
        });
        let _ = server.await;
    });

    Ok(RunningMockServer {
        addr,
        shutdown_tx: Some(tx),
    })
}

async fn handle_sse_completion(
    State(state): State<Arc<MockState>>,
    Json(req): Json<CompletionRequest>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let prompt_text = req.prompt.unwrap_or_else(|| {
        req.messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    });
    let tokens = tokenize_approx(&prompt_text);
    let prompt_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX).max(1);
    let max_tokens = req
        .max_tokens
        .or(req.max_completion_tokens)
        .unwrap_or(32)
        .clamp(1, 512);

    let cached_tokens = if state.simulate_prefix_cache {
        state
            .prefix_cache
            .lock()
            .map_or(0, |mut guard| {
                guard.match_and_insert(&tokens, state.block_size)
            })
            .min(prompt_len.saturating_sub(1))
    } else {
        0
    };
    let uncached = prompt_len.saturating_sub(cached_tokens).max(1);
    let ttft_ms =
        state
            .roofline
            .isolated_prefill_ms(cached_tokens, uncached, state.max_num_batched_tokens)
            * state.time_scale;

    state.active_decode_reqs.fetch_add(1, Ordering::SeqCst);
    let guard = ActiveDecodeGuard {
        state: Arc::clone(&state),
    };

    let start_deadline = tokio::time::Instant::now();
    let event_stream = stream::unfold(
        (
            0_u32,
            max_tokens,
            prompt_len,
            ttft_ms,
            start_deadline,
            guard,
        ),
        |(step, max_toks, plen, first_ms, mut deadline, guard)| async move {
            if step > max_toks {
                return None;
            }
            if step == max_toks {
                let done = Event::default().data("[DONE]");
                return Some((
                    Ok(done),
                    (step + 1, max_toks, plen, first_ms, deadline, guard),
                ));
            }

            if step == 0 {
                if first_ms > 0.0 {
                    deadline += Duration::from_secs_f64(first_ms / 1000.0);
                    tokio::time::sleep_until(deadline).await;
                }
                // Re-anchor decode pacing to the actual first-token emission instant so any
                // prefill scheduling jitter under concurrency does not artificially compress
                // the observed decode span (real engines start decode after prefill completes).
                deadline = tokio::time::Instant::now();
            } else {
                let active = guard.state.active_decode_reqs.load(Ordering::SeqCst).max(1);
                let active_u32 = u32::try_from(active).unwrap_or(u32::MAX);
                let step_ms = guard
                    .state
                    .roofline
                    .steady_decode_step_ms(active_u32, plen.saturating_add(step))
                    * guard.state.time_scale;
                if step_ms > 0.0 {
                    deadline += Duration::from_secs_f64(step_ms / 1000.0);
                    tokio::time::sleep_until(deadline).await;
                }
            }

            let is_last = step + 1 == max_toks;
            let chunk = SseChunk {
                id: "cmpl-kvfit-mock",
                object: "chat.completion.chunk",
                choices: vec![SseChoice {
                    index: 0,
                    delta: SseDelta {
                        content: Some(" tok"),
                    },
                    finish_reason: if is_last { Some("length") } else { None },
                }],
            };
            let payload = serde_json::to_string(&chunk).unwrap_or_else(|_| "{}".to_owned());
            let event = Event::default().data(payload);
            Some((
                Ok(event),
                (step + 1, max_toks, plen, first_ms, deadline, guard),
            ))
        },
    );

    Sse::new(event_stream)
}

/// Runs the foreground `kvfit mock-server` CLI subcommand until interrupted.
///
/// # Errors
///
/// Returns an error string if model/GPU loading or TCP binding fails.
pub async fn run_mock_server(args: MockServerArgs) -> Result<String, String> {
    let loaded = load_model_spec(&args.model, false).await?;
    let gpu = lookup_gpu(&args.gpu).map_err(|e| e.to_string())?;
    let mut mem_cfg = MemoryConfig::default_for_model(&loaded.spec, args.tp);
    mem_cfg.block_size = args.block_size;

    let mut cal = CalibrationProfile::default();
    if let Some(ec) = args.eta_c {
        cal.eta_c = ec;
    }
    if let Some(em) = args.eta_m {
        cal.eta_m = em;
    }
    if let Some(ts) = args.t_sched_ms {
        cal.t_sched_ms = ts;
    }

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .map_err(|err| format!("invalid bind address: {err}"))?;

    let running = spawn_mock_server(
        addr,
        MockServerConfig {
            model: loaded.spec,
            gpu,
            memory: mem_cfg,
            calibration: cal,
            time_scale: args.time_scale,
            simulate_prefix_cache: args.simulate_prefix_cache == PrefixCacheToggle::On,
        },
    )
    .await?;

    println!(
        "kvfit mock-server listening on {} (model={}, prefix_cache={:?}, time_scale={})",
        running.base_url(),
        loaded.model_id,
        args.simulate_prefix_cache,
        args.time_scale
    );

    let _ = tokio::signal::ctrl_c().await;
    running.shutdown();
    Ok("mock-server stopped".to_owned())
}
