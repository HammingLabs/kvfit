// ─────────────────────────────────────────────────────────────────────────────
// kvfit Interactive WebAssembly Workbench (Hamming Labs)
// Pure ES module over ./pkg/kvfit_wasm.js — zero frameworks.
// ─────────────────────────────────────────────────────────────────────────────

import init, {
  analyze_config_json,
  list_gpus_json,
  list_preset_models_json,
  version,
} from "./pkg/kvfit_wasm.js";

const GIB = 1024 ** 3;

const SCENARIOS = [
  {
    id: "qwen3-rag",
    label: "Qwen3-30B-A3B",
    tag: "Bursty RAG",
    presetMatch: "Qwen3-30B-A3B",
    gpu: "H100-80GB-SXM",
    tp: 1,
    weightDtype: "bf16",
    kvDtype: "fp8",
    prompt: 4096,
    output: 512,
    rps: 3.5,
    burstiness: 4.0,
    prefixHit: 0.5,
    slaTtft: 800,
    slaTpot: 40,
  },
  {
    id: "llama8b-chat",
    label: "Llama-3.1-8B",
    tag: "Low-Latency",
    presetMatch: "Llama-3.1-8B",
    gpu: "A100-80GB-SXM",
    tp: 1,
    weightDtype: "bf16",
    kvDtype: "bf16",
    prompt: 1024,
    output: 128,
    rps: 6.0,
    burstiness: 4.0,
    prefixHit: 0.2,
    slaTtft: 800,
    slaTpot: 40,
  },
  {
    id: "gemma27b-swa",
    label: "Gemma-3-27B",
    tag: "Hybrid SWA",
    presetMatch: "Gemma-3-27B",
    gpu: "H100-80GB-SXM",
    tp: 1,
    weightDtype: "bf16",
    kvDtype: "fp8",
    prompt: 8192,
    output: 512,
    rps: 2.0,
    burstiness: 4.0,
    prefixHit: 0.4,
    slaTtft: 1000,
    slaTpot: 40,
  },
  {
    id: "deepseek-v3",
    label: "DeepSeek-V3",
    tag: "8x H200 MLA",
    presetMatch: "DeepSeek-V3",
    gpu: "H200-141GB-SXM",
    tp: 8,
    weightDtype: "fp8",
    kvDtype: "fp8",
    prompt: 4096,
    output: 512,
    rps: 8.0,
    burstiness: 4.0,
    prefixHit: 0.6,
    slaTtft: 800,
    slaTpot: 40,
  },
];

let presets = [];
let gpus = [];
let activeConfigJson = "";
let activeModelId = "";
let activeTab = "vllm";
let latestReport = null;
let latestCmds = { vllm: "", sglang: "", bench: "", json: "" };

const state = {
  tp: 1,
  weightDtype: "bf16",
  kvDtype: "fp8",
  burstiness: 4.0,
  prefixHit: 0.5,
};

const el = (id) => document.getElementById(id);

function showError(msg) {
  const box = el("kvf-error");
  if (!msg) {
    box.hidden = true;
    box.textContent = "";
  } else {
    box.hidden = false;
    box.textContent = msg;
  }
}

function formatMemoryWarning(w) {
  switch (w.kind) {
    case "mla_latent_replication":
      return `MLA latent KV cache is replicated across all TP=${w.tp_size} ranks unless Data-Parallel Attention is enabled.`;
    case "kv_head_replication":
      return `Only ${w.num_kv_heads} KV heads across TP=${w.tp_size}: KV heads are replicated ${w.replication_factor}× per rank.`;
    case "fp8_kv_unsupported":
      return `${w.gpu_name} lacks native FP8 KV-cache scaling; BF16/FP16 KV cache is recommended.`;
    case "weights_exceed_vram":
      return `Model weights exceed usable VRAM on this GPU rank. Increase TP size or use tighter weight quantization.`;
    default:
      return typeof w === "string" ? w : Object.values(w).join(" ");
  }
}

function setSegActive(groupId, val) {
  const group = el(groupId);
  if (!group) return;
  group.querySelectorAll("button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.val === String(val));
  });
}

function wireSeg(groupId, onSelect) {
  const group = el(groupId);
  if (!group) return;
  group.querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      setSegActive(groupId, btn.dataset.val);
      onSelect(btn.dataset.val);
      recompute();
    });
  });
}

function renderArchitectureMeta(report) {
  const m = report.model;
  const totalB = (m.total_params / 1e9).toFixed(1);
  const activeB = (m.active_params / 1e9).toFixed(1);
  const attn = m.attention?.kind ? m.attention.kind.toUpperCase() : "GQA";
  const moePart = m.moe ? ` · ${m.moe.num_routed_experts}E MoE (k=${m.moe.num_experts_per_tok})` : "";
  const swaPart =
    m.window_topology?.num_swa_layers > 0
      ? ` · ${m.window_topology.num_swa_layers} SWA / ${m.window_topology.num_full_layers} full`
      : "";
  el("kvf-arch-pill").textContent =
    `${attn} · ${m.num_hidden_layers}L${moePart}${swaPart} · ${totalB}B total / ${activeB}B active`;
}

function renderVerdict(report, rps) {
  const box = el("kvf-verdict");
  const tag = el("kvf-verdict-tag");
  const text = el("kvf-verdict-text");
  const delta = el("kvf-verdict-delta");

  const fits = report.memory.fits;
  const uCliff = report.cliff.uniform_cliff_rps;
  const bCliff = report.cliff.bursty_cliff_rps;
  const simPass = report.simulation.meets_sla;

  box.classList.remove("kvf-verdict-pass", "kvf-verdict-warn", "kvf-verdict-fail");

  if (!fits) {
    box.classList.add("kvf-verdict-fail");
    tag.textContent = "OOM · Does Not Fit";
    text.innerHTML = `Weights + runtime overhead exceed usable VRAM on <strong>${report.gpu.name} (TP=${report.memory.tp_size})</strong>. Increase TP or use FP8/INT4 weights.`;
    delta.textContent = "0 KV blocks";
    return;
  }

  if (simPass && bCliff >= rps * 0.98) {
    box.classList.add("kvf-verdict-pass");
    tag.textContent = "Passes Bursty SLA";
    text.innerHTML = `Safe at <strong>${rps.toFixed(1)} req/s</strong> under bursty arrivals (c_a² = ${report.cliff.bursty_cv2.toFixed(1)}). Minimum fleet: <strong>${report.recommendation.total_gpus_bursty}× ${report.gpu.name}</strong>.`;
    const headroom = bCliff > 0 ? Math.max(0, ((bCliff - rps) / bCliff) * 100) : 0;
    delta.textContent = `Headroom: ${headroom.toFixed(0)}% to bursty cliff`;
    return;
  }

  if (uCliff >= rps && bCliff < rps) {
    box.classList.add("kvf-verdict-warn");
    tag.textContent = "Bursty Cliff Risk";
    const factor = bCliff > 0 ? `${(uCliff / bCliff).toFixed(1)}×` : "∞";
    text.innerHTML = `A smooth uniform benchmark passes up to <strong>${uCliff.toFixed(2)} req/s</strong>, but bursty arrivals fail above <strong>${bCliff.toFixed(2)} req/s</strong> (${report.simulation.preemption_count} KV preemptions at target RPS).`;
    delta.textContent = `Uniform overestimates by ${factor}`;
    return;
  }

  box.classList.add("kvf-verdict-fail");
  tag.textContent = "Saturated · Scale Out";
  const gpusNeeded = report.recommendation.total_gpus_bursty;
  text.innerHTML =
    gpusNeeded > 0
      ? `Single replica saturates at <strong>${rps.toFixed(1)} req/s</strong>. Provision <strong>${report.recommendation.min_replicas_bursty} replicas (${gpusNeeded}× ${report.gpu.name})</strong> to hold p99 SLA.`
      : `Single request / micro-burst breaches SLA at this latency budget. Increase TP, enable FP8 KV, or relax SLA target.`;
  delta.textContent = `p99 TTFT: ${Math.round(report.simulation.ttft.p99_ms)} ms`;
}

function renderVramSvg(report) {
  const m = report.memory;
  const total = Math.max(m.total_vram_bytes, 1);
  const segs = [
    { label: "Weights", bytes: m.weights_per_rank_bytes, color: "#3077ff" },
    { label: "Activations", bytes: m.activations_bytes, color: "#8b5cff" },
    { label: "CUDA Graphs", bytes: m.cuda_graph_bytes, color: "#4be4ff" },
    { label: "Runtime", bytes: m.runtime_overhead_bytes, color: "#64748b" },
    { label: "Available KV Pool", bytes: m.available_kv_bytes, color: "#b9f33d" },
    {
      label: "Headroom (1-u)",
      bytes: Math.max(0, m.total_vram_bytes - m.usable_vram_bytes),
      color: "#1e293b",
    },
  ];

  const width = 820;
  const barY = 12;
  const barH = 30;
  let x = 0;
  let rects = "";
  let legend = "";

  segs.forEach((s, idx) => {
    const w = Math.max(0, (s.bytes / total) * width);
    const pct = ((s.bytes / total) * 100).toFixed(0);
    rects += `<rect x="${x.toFixed(1)}" y="${barY}" width="${w.toFixed(1)}" height="${barH}" fill="${s.color}"><title>${s.label}: ${(s.bytes / GIB).toFixed(2)} GiB (${pct}%)</title></rect>`;
    if (w > 54) {
      const txtColor = s.color === "#b9f33d" || s.color === "#4be4ff" ? "#07111f" : "#ffffff";
      rects += `<text x="${(x + w / 2).toFixed(1)}" y="${barY + 19}" text-anchor="middle" fill="${txtColor}" font-size="11" font-weight="700" font-family="ui-monospace,monospace">${pct}%</text>`;
    }
    x += w;

    const gib = (s.bytes / GIB).toFixed(2);
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const lx = col * 274;
    const ly = 68 + row * 22;
    legend += `<rect x="${lx}" y="${ly - 10}" width="10" height="10" rx="2.5" fill="${s.color}" />`;
    legend += `<text x="${lx + 16}" y="${ly}" fill="#cbd5e1" font-size="12" font-family="ui-monospace,monospace">${s.label}: <tspan fill="#ffffff" font-weight="600">${gib} GiB</tspan></text>`;
  });

  el("kvf-vram-meta").textContent =
    `${(m.total_vram_bytes / GIB).toFixed(0)} GiB total · ${m.total_kv_blocks.toLocaleString()} blocks (${(m.kv_bytes_per_token_per_rank / 1024).toFixed(1)} KiB/tok)`;

  el("kvf-vram-chart").innerHTML = `
    <svg viewBox="0 0 ${width} 102" role="img" aria-label="Per-GPU VRAM allocation">
      <defs>
        <clipPath id="vramClip"><rect x="0" y="${barY}" width="${width}" height="${barH}" rx="5" /></clipPath>
      </defs>
      <rect x="0" y="${barY}" width="${width}" height="${barH}" rx="5" fill="#0f172a" stroke="rgba(255,255,255,.14)" />
      <g clip-path="url(#vramClip)">${rects}</g>
      ${legend}
    </svg>`;
}

function renderCliffSvg(report) {
  const uCurve = report.cliff.uniform_curve;
  const bCurve = report.cliff.bursty_curve;
  const slaMs = Number(el("kvf-sla-ttft").value) || 800;

  const width = 820;
  const height = 296;
  const pad = { top: 38, right: 24, bottom: 52, left: 66 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxRps = Math.max(...bCurve.map((p) => p.rps), 1);
  const yCap = Math.max(slaMs * 3.5, 1000);
  const clampY = (ms) => Math.min(ms, yCap);

  const sx = (rps) => pad.left + (rps / maxRps) * plotW;
  const sy = (ms) => pad.top + plotH - (clampY(ms) / yCap) * plotH;
  const poly = (pts) =>
    pts.map((p) => `${sx(p.rps).toFixed(1)},${sy(p.p99_ttft_ms).toFixed(1)}`).join(" ");

  const slaY = sy(slaMs).toFixed(1);

  // Shaded danger zone between bursty cliff and uniform cliff
  const bCliff = report.cliff.bursty_cliff_rps;
  const uCliff = report.cliff.uniform_cliff_rps;
  let dangerBand = "";
  if (uCliff > bCliff + 0.05) {
    const x1 = sx(bCliff);
    const x2 = sx(uCliff);
    dangerBand = `
      <rect x="${x1.toFixed(1)}" y="${pad.top}" width="${Math.max(0, x2 - x1).toFixed(1)}" height="${plotH}" fill="#ff6b5c" fill-opacity="0.11" />
      <text x="${((x1 + x2) / 2).toFixed(1)}" y="${pad.top + 16}" text-anchor="middle" fill="#ff9d94" font-size="10.5" font-weight="600" font-family="Manrope,sans-serif">Danger Zone</text>
    `;
  }

  let yTicks = "";
  for (let i = 0; i <= 4; i++) {
    const v = (yCap * i) / 4;
    const y = sy(v).toFixed(1);
    yTicks += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="rgba(255,255,255,.08)" />`;
    yTicks += `<text x="${pad.left - 10}" y="${Number(y) + 4}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="ui-monospace,monospace">${Math.round(v)}ms</text>`;
  }

  let xTicks = "";
  const step = bCurve.length > 10 ? 2 : 1;
  bCurve.forEach((pt, idx) => {
    if (idx % step !== 0 && idx !== bCurve.length - 1) return;
    const x = sx(pt.rps).toFixed(1);
    xTicks += `<text x="${x}" y="${height - 26}" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="ui-monospace,monospace">${pt.rps.toFixed(1)}</text>`;
  });

  const preemptDots = bCurve
    .filter((p) => p.preemption_count > 0)
    .map(
      (p) =>
        `<circle cx="${sx(p.rps).toFixed(1)}" cy="${sy(p.p99_ttft_ms).toFixed(1)}" r="4.5" fill="#ff6b5c" stroke="#07111f" stroke-width="1.5" />`
    )
    .join("");

  el("kvf-cliff-meta").textContent =
    `Uniform cliff: ${uCliff.toFixed(2)} req/s · Bursty cliff: ${bCliff.toFixed(2)} req/s · Hover chart to inspect`;

  el("kvf-cliff-chart").innerHTML = `
    <svg id="kvf-cliff-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Uniform vs Bursty p99 TTFT saturation cliff">
      <rect x="${pad.left}" y="12" width="14" height="3" rx="1.5" fill="#4be4ff" />
      <text x="${pad.left + 20}" y="17" fill="#e2e8f0" font-size="11.5" font-family="ui-monospace,monospace">Uniform (c_a²=0)</text>
      <rect x="${pad.left + 168}" y="12" width="14" height="3" rx="1.5" fill="#ff6b5c" />
      <text x="${pad.left + 188}" y="17" fill="#e2e8f0" font-size="11.5" font-family="ui-monospace,monospace">Bursty (c_a²=${report.cliff.bursty_cv2.toFixed(1)})</text>
      <circle cx="${pad.left + 346}" cy="13.5" r="4" fill="#ff6b5c" />
      <text x="${pad.left + 356}" y="17" fill="#e2e8f0" font-size="11.5" font-family="ui-monospace,monospace">KV Preemptions &gt; 0</text>
      <line x1="${pad.left + 518}" y1="13.5" x2="${pad.left + 538}" y2="13.5" stroke="#b9f33d" stroke-width="1.8" stroke-dasharray="4,3" />
      <text x="${pad.left + 544}" y="17" fill="#b9f33d" font-size="11.5" font-family="ui-monospace,monospace">SLA ${slaMs}ms</text>

      ${yTicks}
      ${dangerBand}
      <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="rgba(255,255,255,.18)" />
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="rgba(255,255,255,.18)" />
      <line x1="${pad.left}" y1="${slaY}" x2="${width - pad.right}" y2="${slaY}" stroke="#b9f33d" stroke-dasharray="5,4" stroke-width="1.5" />

      <polyline fill="none" stroke="#4be4ff" stroke-width="2.5" stroke-linejoin="round" points="${poly(uCurve)}" />
      <polyline fill="none" stroke="#ff6b5c" stroke-width="2.5" stroke-linejoin="round" points="${poly(bCurve)}" />
      ${preemptDots}
      ${xTicks}
      <text x="${pad.left + plotW / 2}" y="${height - 6}" text-anchor="middle" fill="#94a3b8" font-size="11.5" font-family="Manrope,sans-serif">Offered Arrival Rate (requests / second)</text>

      <line id="kvf-crosshair" x1="0" y1="${pad.top}" x2="0" y2="${pad.top + plotH}" stroke="rgba(255,255,255,.35)" stroke-dasharray="3,3" visibility="hidden" />
      <circle id="kvf-dot-u" cx="0" cy="0" r="5" fill="#4be4ff" stroke="#07111f" stroke-width="1.8" visibility="hidden" />
      <circle id="kvf-dot-b" cx="0" cy="0" r="5" fill="#ff6b5c" stroke="#07111f" stroke-width="1.8" visibility="hidden" />
      <rect id="kvf-hit" x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair" />
    </svg>`;

  // Wire smooth hover crosshair + live readout tooltip
  const hit = el("kvf-hit");
  const svg = el("kvf-cliff-svg");
  const cross = el("kvf-crosshair");
  const dotU = el("kvf-dot-u");
  const dotB = el("kvf-dot-b");
  const tooltip = el("kvf-tooltip");

  if (hit && svg && tooltip && bCurve.length) {
    hit.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const rpsGuess = ((svgX - pad.left) / plotW) * maxRps;
      let bestIdx = 0;
      let bestDist = Infinity;
      bCurve.forEach((pt, i) => {
        const d = Math.abs(pt.rps - rpsGuess);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      });

      const u = uCurve[bestIdx];
      const b = bCurve[bestIdx];
      const x = sx(b.rps);
      cross.setAttribute("x1", x.toFixed(1));
      cross.setAttribute("x2", x.toFixed(1));
      cross.setAttribute("visibility", "visible");
      dotU.setAttribute("cx", x.toFixed(1));
      dotU.setAttribute("cy", sy(u.p99_ttft_ms).toFixed(1));
      dotU.setAttribute("visibility", "visible");
      dotB.setAttribute("cx", x.toFixed(1));
      dotB.setAttribute("cy", sy(b.p99_ttft_ms).toFixed(1));
      dotB.setAttribute("visibility", "visible");

      tooltip.innerHTML = `
        <div class="kvf-tt-head">${b.rps.toFixed(2)} req/s · ${b.meets_sla ? "PASSES SLA" : "FAILS SLA"}</div>
        <div class="kvf-tt-row"><span class="kvf-tt-blue">Uniform p99 TTFT</span><span>${u.p99_ttft_ms.toFixed(0)} ms</span></div>
        <div class="kvf-tt-row"><span class="kvf-tt-coral">Bursty p99 TTFT</span><span>${b.p99_ttft_ms.toFixed(0)} ms</span></div>
        <div class="kvf-tt-row"><span>Bursty p99 TPOT</span><span>${b.p99_tpot_ms.toFixed(1)} ms</span></div>
        <div class="kvf-tt-row"><span>KV Preemptions</span><span>${b.preemption_count}</span></div>
      `;
      tooltip.classList.add("visible");
    });

    hit.addEventListener("mouseleave", () => {
      cross.setAttribute("visibility", "hidden");
      dotU.setAttribute("visibility", "hidden");
      dotB.setAttribute("visibility", "hidden");
      tooltip.classList.remove("visible");
    });
  }
}

function renderCommandTab() {
  const code = el("kvf-code-box");
  if (!code) return;
  code.textContent = latestCmds[activeTab] || "";
}

function recompute() {
  if (!activeConfigJson) return;
  const rps = Math.max(0.1, Number(el("kvf-rps").value) || 4.0);
  const promptTokens = Math.max(16, Number(el("kvf-prompt").value) || 2048);
  const outputTokens = Math.max(8, Number(el("kvf-output").value) || 256);
  const slaTtft = Math.max(50, Number(el("kvf-sla-ttft").value) || 800);
  const slaTpot = Math.max(5, Number(el("kvf-sla-tpot").value) || 40);

  el("kvf-burstiness-val").textContent = `c_a² = ${state.burstiness.toFixed(1)}`;
  el("kvf-prefix-val").textContent = `${Math.round(state.prefixHit * 100)}%`;

  const req = {
    model_id: activeModelId || "custom-model",
    gpu: el("kvf-gpu").value,
    tp_size: state.tp,
    weight_dtype: state.weightDtype,
    kv_dtype: state.kvDtype,
    gpu_memory_utilization: 0.9,
    block_size: 16,
    max_num_batched_tokens: 4096,
    prompt_tokens: promptTokens,
    output_tokens: outputTokens,
    rps,
    arrival_cv2: state.burstiness,
    prefix_hit_rate: state.prefixHit,
    p99_ttft_ms: slaTtft,
    p99_tpot_ms: slaTpot,
    seed: 42,
  };

  try {
    const rawReport = analyze_config_json(activeConfigJson, JSON.stringify(req));
    const report = JSON.parse(rawReport);
    latestReport = report;
    showError("");

    renderArchitectureMeta(report);
    renderVerdict(report, rps);

    // KPI tiles
    el("kvf-kpi-kv").textContent = `${(report.memory.available_kv_bytes / GIB).toFixed(2)} GiB`;
    el("kvf-kpi-blocks").textContent = `${report.memory.total_kv_blocks.toLocaleString()} blocks · ${(
      report.memory.kv_bytes_per_token_per_rank / 1024
    ).toFixed(1)} KiB/tok`;

    el("kvf-kpi-bursty").textContent = `${report.cliff.bursty_cliff_rps.toFixed(2)} rps`;
    el("kvf-kpi-uniform").textContent = `Uniform ceiling: ${report.cliff.uniform_cliff_rps.toFixed(2)} rps`;

    const gpuCount = report.recommendation.total_gpus_bursty;
    el("kvf-kpi-gpus").textContent = gpuCount > 0 ? `${gpuCount}× ${report.gpu.name}` : "Unmet / OOM";
    el("kvf-kpi-cost").textContent =
      gpuCount > 0
        ? `~$${(gpuCount * report.gpu.indicative_hourly_usd).toFixed(2)}/hr · ${report.recommendation.min_replicas_bursty} replica${report.recommendation.min_replicas_bursty > 1 ? "s" : ""}`
        : "Increase TP or relax SLA";

    el("kvf-kpi-ttft").textContent = `${Math.round(report.simulation.ttft.p99_ms).toLocaleString()} ms`;
    el("kvf-kpi-preempt").textContent = `Preemptions: ${report.simulation.preemption_count} · Peak KV: ${(
      report.simulation.peak_kv_utilization * 100
    ).toFixed(0)}%`;

    // Warnings
    const warnBox = el("kvf-warnings");
    if (report.memory.warnings.length > 0) {
      warnBox.hidden = false;
      warnBox.textContent = report.memory.warnings.map(formatMemoryWarning).join(" ");
    } else {
      warnBox.hidden = true;
    }

    renderVramSvg(report);
    renderCliffSvg(report);

    latestCmds = {
      vllm: report.recommendation.vllm_command,
      sglang: report.recommendation.sglang_command,
      bench: `kvfit bench \\\n  --url http://127.0.0.1:8000/v1 \\\n  --model ${req.model_id} \\\n  --rps ${rps} --arrival bursty --cv2 ${state.burstiness.toFixed(1)} --num-requests 60`,
      json: JSON.stringify(
        {
          model: req.model_id,
          gpu: report.gpu.name,
          tp_size: state.tp,
          memory: {
            fits: report.memory.fits,
            weights_gib: Number((report.memory.weights_per_rank_bytes / GIB).toFixed(2)),
            available_kv_gib: Number((report.memory.available_kv_bytes / GIB).toFixed(2)),
            total_kv_blocks: report.memory.total_kv_blocks,
          },
          cliff: {
            uniform_cliff_rps: Number(report.cliff.uniform_cliff_rps.toFixed(2)),
            bursty_cliff_rps: Number(report.cliff.bursty_cliff_rps.toFixed(2)),
          },
          recommendation: {
            min_replicas_bursty: report.recommendation.min_replicas_bursty,
            total_gpus_bursty: report.recommendation.total_gpus_bursty,
          },
        },
        null,
        2
      ),
    };
    renderCommandTab();

    const list = el("kvf-rationale");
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

function defaultHardwareForPreset(id) {
  const lower = (id || "").toLowerCase();
  if (lower.includes("deepseek")) {
    return { gpu: "H200-141GB-SXM", tp: 8, weightDtype: "fp8", kvDtype: "fp8" };
  }
  if (lower.includes("70b")) {
    return { gpu: "H100-80GB-SXM", tp: 2, weightDtype: "bf16", kvDtype: "fp8" };
  }
  if (lower.includes("llama-3.1-8b") || lower.includes("mistral-7b")) {
    return { gpu: "A100-80GB-SXM", tp: 1, weightDtype: "bf16", kvDtype: "bf16" };
  }
  return { gpu: "H100-80GB-SXM", tp: 1, weightDtype: "bf16", kvDtype: "fp8" };
}

function applyPreset(idx, overrideDefaults = true) {
  const p = presets[idx];
  if (!p) return;
  activeConfigJson = p.config_json;
  activeModelId = p.id;
  el("kvf-model").value = String(idx);
  if (overrideDefaults) {
    const hw = defaultHardwareForPreset(p.id);
    el("kvf-gpu").value = hw.gpu;
    state.tp = hw.tp;
    state.weightDtype = hw.weightDtype;
    state.kvDtype = hw.kvDtype;
    setSegActive("kvf-tp-seg", state.tp);
    setSegActive("kvf-wdtype-seg", state.weightDtype);
    setSegActive("kvf-kvdtype-seg", state.kvDtype);
  }
  recompute();
}

function applyScenario(scen) {
  const idx = presets.findIndex(
    (p) => (p.id || "").includes(scen.presetMatch) || (p.label || "").includes(scen.presetMatch)
  );
  if (idx >= 0) {
    activeConfigJson = presets[idx].config_json;
    activeModelId = presets[idx].id;
    el("kvf-model").value = String(idx);
  }
  el("kvf-gpu").value = scen.gpu;
  state.tp = scen.tp;
  state.weightDtype = scen.weightDtype;
  state.kvDtype = scen.kvDtype;
  state.burstiness = scen.burstiness;
  state.prefixHit = scen.prefixHit;

  setSegActive("kvf-tp-seg", state.tp);
  setSegActive("kvf-wdtype-seg", state.weightDtype);
  setSegActive("kvf-kvdtype-seg", state.kvDtype);
  setSegActive("kvf-burst-seg", String(state.burstiness));

  el("kvf-prompt").value = String(scen.prompt);
  el("kvf-output").value = String(scen.output);
  el("kvf-rps").value = String(scen.rps);
  el("kvf-burstiness").value = String(scen.burstiness);
  el("kvf-prefix").value = String(scen.prefixHit);
  el("kvf-sla-ttft").value = String(scen.slaTtft);
  el("kvf-sla-tpot").value = String(scen.slaTpot);

  document.querySelectorAll(".kvf-scenario-btn[data-scen]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.scen === scen.id);
  });

  recompute();
}

async function main() {
  await init();
  const verEl = el("kvf-version");
  if (verEl) verEl.textContent = `WASM v${version()}`;

  presets = JSON.parse(list_preset_models_json());
  gpus = JSON.parse(list_gpus_json());

  // Populate model select
  const modelSel = el("kvf-model");
  presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.label;
    modelSel.appendChild(opt);
  });

  // Populate GPU select
  const gpuSel = el("kvf-gpu");
  gpus.forEach((g) => {
    const opt = document.createElement("option");
    opt.value = g.name;
    opt.textContent = `${g.name} · ${g.vram_gib} GiB · ${g.hbm_bw_tb_s.toFixed(2)} TB/s`;
    gpuSel.appendChild(opt);
  });

  // Render scenario preset bar
  const scenHost = el("kvf-scenarios");
  SCENARIOS.forEach((scen) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "kvf-scenario-btn";
    btn.dataset.scen = scen.id;
    btn.innerHTML = `<span>${scen.label}</span><span class="kvf-scen-tag">${scen.tag}</span>`;
    btn.addEventListener("click", () => applyScenario(scen));
    scenHost.insertBefore(btn, el("kvf-open-custom"));
  });

  // Wire segmented controls
  wireSeg("kvf-tp-seg", (v) => (state.tp = Number(v)));
  wireSeg("kvf-wdtype-seg", (v) => (state.weightDtype = v));
  wireSeg("kvf-kvdtype-seg", (v) => (state.kvDtype = v));
  wireSeg("kvf-burst-seg", (v) => {
    state.burstiness = Number(v);
    el("kvf-burstiness").value = String(v);
  });

  // Wire selects & numeric/range inputs
  modelSel.addEventListener("change", () => {
    document.querySelectorAll(".kvf-scenario-btn[data-scen]").forEach((b) => b.classList.remove("active"));
    applyPreset(Number(modelSel.value), true);
  });

  gpuSel.addEventListener("change", recompute);

  ["kvf-prompt", "kvf-output", "kvf-rps", "kvf-sla-ttft", "kvf-sla-tpot"].forEach((id) => {
    el(id).addEventListener("input", recompute);
  });

  el("kvf-burstiness").addEventListener("input", (e) => {
    state.burstiness = Number(e.target.value);
    setSegActive("kvf-burst-seg", String(state.burstiness));
    recompute();
  });

  el("kvf-prefix").addEventListener("input", (e) => {
    state.prefixHit = Number(e.target.value);
    recompute();
  });

  // Command tabs
  document.querySelectorAll(".kvf-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      activeTab = tab.dataset.tab;
      document.querySelectorAll(".kvf-tab").forEach((t) => t.classList.toggle("active", t === tab));
      renderCommandTab();
    });
  });

  // Copy active command
  const copyBtn = el("kvf-copy-cmd");
  copyBtn.addEventListener("click", async () => {
    const txt = latestCmds[activeTab] || "";
    if (!txt) return;
    try {
      await navigator.clipboard.writeText(txt);
      copyBtn.textContent = "Copied ✓";
      copyBtn.classList.add("copied");
      setTimeout(() => {
        copyBtn.textContent = "Copy";
        copyBtn.classList.remove("copied");
      }, 1500);
    } catch (_) {}
  });

  // Custom config.json modal
  const modal = el("kvf-modal");
  el("kvf-open-custom").addEventListener("click", () => {
    modal.hidden = false;
    el("kvf-custom-json").focus();
  });
  const closeModal = () => {
    modal.hidden = true;
  };
  el("kvf-modal-close").addEventListener("click", closeModal);
  el("kvf-modal-cancel").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });
  el("kvf-modal-apply").addEventListener("click", () => {
    const raw = el("kvf-custom-json").value.trim();
    if (!raw) return;
    activeConfigJson = raw;
    activeModelId = "custom/hf-config";
    document.querySelectorAll(".kvf-scenario-btn[data-scen]").forEach((b) => b.classList.remove("active"));
    closeModal();
    recompute();
  });

  // Start on the signature Qwen3-30B-A3B Bursty RAG scenario (immediately shows real tension & cliff!)
  applyScenario(SCENARIOS[0]);
}

main().catch((err) => showError(`Failed to initialize kvfit WASM: ${err}`));
