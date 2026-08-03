# Model Configuration Fixtures

Checked-in Hugging Face `config.json` snapshots used for deterministic offline unit tests, exact memory-equation verification, and golden snapshots. All files are unmodified downloads from the pinned upstream revisions listed below.

## Config Snapshots (`fixtures/configs/`)

| Local File | Canonical Model | Architecture Family | Source HF Repository | Pinned Commit SHA | SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `llama-3.1-8b-instruct.json` | `meta-llama/Llama-3.1-8B-Instruct` | GQA (dense) | `NousResearch/Meta-Llama-3.1-8B-Instruct` (ungated mirror) | `d10aef7999a2b5ba950ab3974312feeedbfe0b77` | `29e4c210b0d6ac178b16b2a255a568bdb23b581e50ca1ef6a6d071dd85704e6e` |
| `llama-3.3-70b-instruct.json` | `meta-llama/Llama-3.3-70B-Instruct` | GQA (dense, multi-GPU TP) | `unsloth/Llama-3.3-70B-Instruct` (ungated mirror) | `99cd0d2c829e92a67c844f9144c2509632e5c87f` | `2427aebfcced3177803fc7cd5571cc8e4833b9560791ada65df86d8ed855efce` |
| `qwen3-32b.json` | `Qwen/Qwen3-32B` | GQA + explicit `head_dim` | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` | `97e295b63283935788fac5e4f8860862a56d4089538cafc93f0431f2ebe483bb` |
| `qwen3-30b-a3b.json` | `Qwen/Qwen3-30B-A3B` | Sparse MoE + GQA + explicit `head_dim` | `Qwen/Qwen3-30B-A3B` | `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` | `2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297` |
| `gemma-3-27b-it.json` | `google/gemma-3-27b-it` | Multimodal `text_config` + hybrid 5:1 SWA + explicit `head_dim` | `unsloth/gemma-3-27b-it` (ungated mirror) | `7a5a3053dbd5d1d58e48159e87b9df2fc545a49a` | `a7d75383e1089a270c376275ab413cb74052d24041677be7344179c2c5ac17f5` |
| `deepseek-v3.json` | `deepseek-ai/DeepSeek-V3` | MLA + 256-expert MoE + shared expert + native FP8 | `deepseek-ai/DeepSeek-V3` | `e815299b0bcbac849fa540c768ef21845365c9eb` | `cbf0b95dc614de208a109bb5fd4e7eed11385e9c68411d2c17db5319443035d9` |
| `mistral-7b-v0.1.json` | `mistralai/Mistral-7B-v0.1` | Pure SWA (`sliding_window=4096`) | `mistralai/Mistral-7B-v0.1` | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | `cf25cdf4719f181d1d1d371973285d9afe9afde0d0c6a6fd48de857555ce1e0d` |

## Notes

- Canonical repositories for Llama-3.1, Llama-3.3, and Gemma-3 require gated HF token acceptance for direct HTTP fetches; their fixtures were fetched from widely used ungated BF16 mirrors with identical transformer geometry and pinned by exact commit SHA.
- All fixtures can be verified locally with `shasum -a 256 fixtures/configs/*.json`.
