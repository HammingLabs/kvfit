// Vanilla ES module frontend for hamminglabs.com/tools/kvfit/ (zero frameworks).
// Expects wasm-pack output built into ./pkg/kvfit_wasm.js:
//   wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg

import init, {
  analyze_config_json,
  list_gpus_json,
  list_preset_models_json,
  version,
} from "./pkg/kvfit_wasm.js";

const GIB = 1024 ** 3;
let presets = [];
let activeConfigJson = "";
let activeModelId = "";

const el = (id) => document.getElementById(id);

function showError(msg) {
  const banner = el("error-banner");
  if (!msg) {
    banner.hidden = true;
    banner.textContent = "";
  } else {
    banner.hidden = false;
    banner.textContent = msg;
  }
}

function renderVramSvg(report) {
  const m = report.memory;
  const total = Math.max(m.total_vram_bytes, 1);
  const segs = [
    { label: "Weights", bytes: m.weights_per_rank_bytes, color: "#38bdf8" },
    { label: "Activations", bytes: m.activations_bytes, color: "#818cf8" },
    { label: "CUDA Graphs", bytes: m.cuda_graph_bytes, color: "#a78bfa" },
    { label: "Runtime", bytes: m.runtime_overhead_bytes, color: "#64748b" },
    { label: "Available KV", bytes: m.available_kv_bytes, color: "#22c55e" },
    {
      label: "Headroom (1-u)",
      bytes: Math.max(0, m.total_vram_bytes - m.usable_vram_bytes),
      color: "#1e293b",
    },
  ];

  const width = 760;
  const barY = 14;
  const barH = 32;
  let x = 0;
  let rects = "";
  let legend = "";
  let lx = 0;

  segs.forEach((s, idx) => {
    const w = Math.max(0, (s.bytes / total) * width);
    rects += `<rect x="${x.toFixed(1)}" y="${barY}" width="${w.toFixed(1)}" height="${barH}" fill="${s.color}" />`;
    x += w;

    const gib = (s.bytes / GIB).toFixed(2);
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    lx = col * 250;
    const ly = 68 + row * 20;
    legend += `<rect x="${lx}" y="${ly - 10}" width="10" height="10" rx="2" fill="${s.color}" />`;
    legend += `<text x="${lx + 16}" y="${ly}" fill="#9aa7bd" font-size="12" font-family="monospace">${s.label}: ${gib} GiB</text>`;
  });

  el("vram-chart").innerHTML = `
    <svg viewBox="0 0 ${width} 102" role="img" aria-label="Per-GPU VRAM breakdown">
      <rect x="0" y="${barY}" width="${width}" height="${barH}" rx="4" fill="#0f172a" stroke="#2a3346" />
      ${rects}
      ${legend}
    </svg>`;
}

function renderCliffSvg(report) {
  const uCurve = report.cliff.uniform_curve;
  const bCurve = report.cliff.bursty_curve;
  const slaMs = Number(el("sla-ttft").value) || 800;

  const width = 760;
  const height = 288;
  const pad = { top: 34, right: 24, bottom: 50, left: 64 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxRps = Math.max(...bCurve.map((p) => p.rps), 1);
  // Cap Y axis at 4x SLA so the cliff crossing stays legible even when saturated points spike.
  const yCap = Math.max(slaMs * 3.5, 1000);
  const clampY = (ms) => Math.min(ms, yCap);

  const sx = (rps) => pad.left + (rps / maxRps) * plotW;
  const sy = (ms) => pad.top + plotH - (clampY(ms) / yCap) * plotH;

  const poly = (pts) =>
    pts.map((p) => `${sx(p.rps).toFixed(1)},${sy(p.p99_ttft_ms).toFixed(1)}`).join(" ");

  const slaY = sy(slaMs).toFixed(1);
  let yTicks = "";
  for (let i = 0; i <= 4; i++) {
    const v = (yCap * i) / 4;
    const y = sy(v).toFixed(1);
    yTicks += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#1f2937" />`;
    yTicks += `<text x="${pad.left - 8}" y="${Number(y) + 4}" text-anchor="end" fill="#9aa7bd" font-size="11" font-family="monospace">${Math.round(v)}ms</text>`;
  }

  let xTicks = "";
  for (const pt of bCurve) {
    const x = sx(pt.rps).toFixed(1);
    xTicks += `<text x="${x}" y="${height - 26}" text-anchor="middle" fill="#9aa7bd" font-size="11" font-family="monospace">${pt.rps.toFixed(1)}</text>`;
  }

  const preemptDots = bCurve
    .filter((p) => p.preemption_count > 0)
    .map(
      (p) =>
        `<circle cx="${sx(p.rps).toFixed(1)}" cy="${sy(p.p99_ttft_ms).toFixed(1)}" r="4.5" fill="#ef4444" stroke="#0c0f14" stroke-width="1.5" />`
    )
    .join("");

  el("cliff-chart").innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Uniform vs Bursty p99 TTFT saturation cliff">
      <rect x="${pad.left}" y="12" width="12" height="3" fill="#38bdf8" />
      <text x="${pad.left + 18}" y="17" fill="#e6ecf5" font-size="11" font-family="monospace">Uniform (c_a^2 = 0)</text>
      <rect x="${pad.left + 178}" y="12" width="12" height="3" fill="#f97316" />
      <text x="${pad.left + 196}" y="17" fill="#e6ecf5" font-size="11" font-family="monospace">Bursty (c_a^2 = ${report.cliff.bursty_cv2.toFixed(1)})</text>
      <circle cx="${pad.left + 368}" cy="13.5" r="4" fill="#ef4444" />
      <text x="${pad.left + 378}" y="17" fill="#e6ecf5" font-size="11" font-family="monospace">KV Preemptions > 0</text>
      ${yTicks}
      <line x1="${pad.left}" y1="${slaY}" x2="${width - pad.right}" y2="${slaY}" stroke="#22c55e" stroke-dasharray="5,4" stroke-width="1.5" />
      <text x="${width - pad.right}" y="${Number(slaY) - 6}" text-anchor="end" fill="#22c55e" font-size="11" font-family="monospace">SLA p99 TTFT = ${slaMs}ms</text>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${poly(uCurve)}" />
      <polyline fill="none" stroke="#f97316" stroke-width="2.5" points="${poly(bCurve)}" />
      ${preemptDots}
      ${xTicks}
      <text x="${pad.left + plotW / 2}" y="${height - 6}" text-anchor="middle" fill="#9aa7bd" font-size="11">Offered Arrival Rate (RPS)</text>
    </svg>`;
}

function formatMemoryWarning(w) {
  switch (w.kind) {
    case "mla_latent_replication":
      return `MLA latent KV cache is replicated across all TP=${w.tp_size} ranks (enable Data-Parallel Attention to shard).`;
    case "kv_head_replication":
      return `Only ${w.num_kv_heads} KV heads across TP=${w.tp_size}; KV heads are replicated ${w.replication_factor}x per rank.`;
    case "fp8_kv_unsupported":
      return `${w.gpu_name} lacks native FP8 KV-cache scaling; using BF16/FP16 KV is recommended.`;
    case "weights_exceed_vram":
      return `Model weights exceed usable VRAM on this rank; increase TP size or use tighter weight quantization.`;
    default:
      return typeof w === "string" ? w : Object.values(w).join(" ");
  }
}

function recompute() {
  if (!activeConfigJson) return;
  el("prefix-hit-val").textContent = `${Math.round(Number(el("prefix-hit").value) * 100)}%`;
  el("burstiness-val").textContent = Number(el("burstiness-slider").value).toFixed(1);

  const req = {
    model_id: activeModelId || "custom-model",
    gpu: el("gpu-select").value,
    tp_size: Number(el("tp-select").value),
    weight_dtype: el("weight-dtype-select").value,
    kv_dtype: el("kv-dtype-select").value,
    gpu_memory_utilization: 0.9,
    block_size: 16,
    max_num_batched_tokens: 4096,
    prompt_tokens: Number(el("prompt-tokens").value),
    output_tokens: Number(el("output-tokens").value),
    rps: Number(el("rps-input").value),
    arrival_cv2: Number(el("burstiness-slider").value),
    prefix_hit_rate: Number(el("prefix-hit").value),
    p99_ttft_ms: Number(el("sla-ttft").value),
    p99_tpot_ms: Number(el("sla-tpot").value),
    seed: 42,
  };

  try {
    const rawReport = analyze_config_json(activeConfigJson, JSON.stringify(req));
    const report = JSON.parse(rawReport);
    showError("");

    el("kpi-kv").textContent = `${(report.memory.available_kv_bytes / GIB).toFixed(2)} GiB`;
    el("kpi-blocks").textContent = `${report.memory.total_kv_blocks.toLocaleString()} blocks (${(
      report.memory.kv_bytes_per_token_per_rank / 1024
    ).toFixed(1)} KiB/tok)`;

    el("kpi-bursty-cliff").textContent = `${report.cliff.bursty_cliff_rps.toFixed(2)} rps`;
    el("kpi-uniform-cliff").textContent = `Uniform: ${report.cliff.uniform_cliff_rps.toFixed(2)} rps`;

    const gpus = report.recommendation.total_gpus_bursty;
    el("kpi-gpus").textContent = gpus > 0 ? `${gpus}x ${report.gpu.name}` : "Unmet / OOM";
    el("kpi-cost").textContent =
      gpus > 0
        ? `~\$${(gpus * report.gpu.indicative_hourly_usd).toFixed(2)}/hr (${report.recommendation.min_replicas_bursty} replicas)`
        : "Increase TP or relax SLA";

    el("kpi-ttft").textContent = `${report.simulation.ttft.p99_ms.toFixed(0)} ms`;
    el("kpi-preempt").textContent = `Preemptions: ${report.simulation.preemption_count} | Peak KV: ${(
      report.simulation.peak_kv_utilization * 100
    ).toFixed(0)}%`;

    const warnBox = el("warnings-box");
    if (report.memory.warnings.length > 0) {
      warnBox.hidden = false;
      warnBox.textContent = report.memory.warnings.map(formatMemoryWarning).join(" | ");
    } else {
      warnBox.hidden = true;
    }

    renderVramSvg(report);
    renderCliffSvg(report);

    el("vllm-cmd").textContent = report.recommendation.vllm_command;
    el("sglang-cmd").textContent = report.recommendation.sglang_command;
    el("bench-cmd").textContent =
      `kvfit bench --url http://127.0.0.1:8000/v1 --model ${req.model_id} --rps ${req.rps} --arrival bursty --cv2 ${req.arrival_cv2}`;

    const list = el("rationale-list");
    list.innerHTML = "";
    for (const item of report.recommendation.rationale) {
      const li = document.createElement("li");
      li.textContent = item;
      list.appendChild(li);
    }
  } catch (err) {
    showError(String(err));
  }
}

async function boot() {
  try {
    await init();
    el("wasm-status").textContent = `WASM v${version()}`;
  } catch (err) {
    el("wasm-status").textContent = "WASM build required";
    showError(
      `Failed to load ./pkg/kvfit_wasm.js. Build with: wasm-pack build crates/kvfit-wasm --target web --release --out-dir ../../web/pkg (${err})`
    );
    return;
  }

  presets = JSON.parse(list_preset_models_json());
  const gpus = JSON.parse(list_gpus_json());

  const presetSelect = el("preset-select");
  presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.label;
    presetSelect.appendChild(opt);
  });

  const gpuSelect = el("gpu-select");
  gpus.forEach((g) => {
    const opt = document.createElement("option");
    opt.value = g.name;
    opt.textContent = `${g.name} (${g.vram_gib} GiB, ${g.hbm_bw_tb_s} TB/s)`;
    if (g.name === "H100-80GB-SXM") opt.selected = true;
    gpuSelect.appendChild(opt);
  });

  const selectPreset = (index) => {
    const p = presets[index];
    if (!p) return;
    activeModelId = p.id;
    activeConfigJson = p.config_json;
    el("raw-config-input").value = p.config_json;
    if (p.id.includes("DeepSeek-V3")) {
      el("gpu-select").value = "H200-141GB-SXM";
      el("tp-select").value = "8";
    } else if (p.id.includes("70B")) {
      el("tp-select").value = "4";
    } else {
      el("tp-select").value = "1";
    }
    recompute();
  };

  presetSelect.addEventListener("change", () => selectPreset(Number(presetSelect.value)));
  el("raw-config-input").addEventListener("input", () => {
    activeConfigJson = el("raw-config-input").value;
    activeModelId = "custom-config";
    recompute();
  });

  el("hf-fetch-btn").addEventListener("click", async () => {
    const repo = el("hf-repo-input").value.trim();
    if (!repo) return;
    try {
      const resp = await fetch(`https://huggingface.co/${repo}/resolve/main/config.json`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${repo}/config.json`);
      const text = await resp.text();
      activeModelId = repo;
      activeConfigJson = text;
      el("raw-config-input").value = text;
      recompute();
    } catch (err) {
      showError(`HF fetch failed (gated repos require pasting config.json): ${err}`);
    }
  });

  [
    "gpu-select",
    "tp-select",
    "weight-dtype-select",
    "kv-dtype-select",
    "prompt-tokens",
    "output-tokens",
    "rps-input",
    "prefix-hit",
    "burstiness-slider",
    "sla-ttft",
    "sla-tpot",
  ].forEach((id) => el(id).addEventListener("input", recompute));

  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = el(btn.dataset.copyTarget);
      if (target && navigator.clipboard) {
        await navigator.clipboard.writeText(target.textContent || "");
        btn.textContent = "Copied";
        setTimeout(() => (btn.textContent = "Copy"), 1200);
      }
    });
  });

  selectPreset(0);
}

boot();
