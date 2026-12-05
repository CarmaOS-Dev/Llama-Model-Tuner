# llama.cpp b11723 – Sync Notes

Reference document for keeping **Llama.cpp Model Launcher** in sync with llama.cpp.
Written for the v0.57 sync (2026-10-19). Previous sync: **b10903** (launcher v0.56).

> Use this file as the starting point for the next sync: section 9 lists the exact commands to repeat the analysis.

---

## 1. Build info

```
> llama-cli --version
version: 0.7.0-dev (build 11723, commit 31288c9c6)
built with Clang 20.1.8 for Windows x86_64
```

Test machine: Windows 11, Intel i5-14400, 2× RTX 5060 Ti 16 GB (CUDA 13 runtime, compute capability 12.0).

### Releases between the two syncs (~820 builds)

| Version | Nightly build | Date | Highlights |
|---|---|---|---|
| (sync v0.56) | b10903 | – | Previous launcher baseline |
| v0.4.1 | b10964 | 2026-09-14 | `--log-jsonl`; `--mmap`/`--mlock`/`--direct-io` replaced by `--load-mode`; `--reasoning-preserve` on by default; lazy tensor loading off on iGPUs; mmproj/draft devices follow `--device` |
| v0.5.0 | b11146 | 2026-09-23 | `--host` accepts comma-separated addresses / UNIX sockets; sampling env vars (temperature, top-p, min-p, penalties); `llama-bench --version`; `video_url` input; Gemma 4 **DSpark** draft backbone; Nemotron MTP; HunyuanOCR DFlash; CUDA graphs for MTP drafting |
| v0.6.0 | b11429 | 2026-10-05 | `llama_batch_ext` API; `/v1/systemone` (decision models); `/v1/models` reports modalities; Qwen4Exp MTP (~1.5× decode), GLM-5.3-Flash; probabilistic sampling for simple draft + MTP; session format v11 / state v4; Web UI model download pipeline |
| v0.7.0 | b11669 | 2026-10-15 | **Default port 8080 → 9931**; `--moe-cache-mib` (GPU LRU cache for CPU-resident MoE experts, up to ~2.2× decode); `--spec-draft-n-ubatch`; `LLAMA_ARG_SLOT_SAVE_PATH`; LiliCorr speculative decoding; MTP for GLM5-Next; Web UI Models Manager; RPC protocol v8; ggml symbols hidden by default |
| (installed) | b11723 | 2026-10-19 | b11714: Web UI "Discover Models" (HF Hub), auto-download of a matching draft (DFlash preferred over MTP), stricter sidecar detection. Rest: CUDA/Hexagon/HIP kernel work |

Sources: [v0.4.1](https://github.com/ggml-org/llama.cpp/releases/tag/v0.4.1) ·
[v0.5.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.5.0) ·
[v0.6.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.6.0) ·
[v0.7.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.7.0) ·
[releases](https://github.com/ggml-org/llama.cpp/releases) ·
[server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) ·
[unified `llama` binary](https://github.com/ggml-org/llama.cpp/discussions/23875) ·
[MoE cache benchmark](https://dev.to/sampop3/llamacpps-moe-cache-nearly-doubled-30b-decode-speed-on-a-free-t4-15np)

---

## 2. Breaking / behaviour changes that affect the launcher

| Change | Since | Impact on the launcher |
|---|---|---|
| **Default `--port` is 9931** (was 8080). Docker images still use 8080 internally | v0.7.0 | Web UI auto-open and every wizard benchmark used 8080 when the model had no `--port`. **Fixed in v0.57** (default read from `--help`, real address read from the `listening on` log line) |
| `--webui` / `--no-webui` are now deprecated aliases of `--ui` / `--no-ui` (log: *"Use --ui/--no-ui (or deprecated --webui/--no-webui)"*) | ≤ b11723 | Launcher now appends `--no-ui` when the build supports it |
| Host model buffer is logged as `CPU_Mapped` (mmap) / `CPU_REPACK` instead of `CPU` | ≤ b11723 | Resource Guard RAM regex never matched. **Fixed** |
| `-np` default `-1` (auto); `-kvu` enabled when slots = auto | earlier | Wizard already forces `-np 1` |
| `-cram` default 8192 MiB ("0 for decision models") | – | Description updated |
| `-ctxcp` default 32, `-cms/--checkpoint-min-step` 8192 | – | Already in DB |
| `--reasoning-preserve` enabled by default | v0.4.1 | Already in DB (`--no-reasoning-preserve`) |
| Removed: `--draft/--draft-n/--draft-max`, `--draft-min/--draft-n-min`, `--spec-ngram-size-n/-m`, `--spec-ngram-min-hits` | earlier | Auto-migrated by `core/llama_cli.py` (`_RENAMES`) / dropped |
| Removed: `--mmap`, `--no-mmap`, `--mlock`, `--direct-io` → `-lm/--load-mode` | v0.4.1 | Auto-migrated (`_LOAD_MODE_FLAGS`) |
| Deprecated: `-dt/--defrag-thold` | earlier | Hidden from the browser |
| Session file format v11, state v4 | v0.6.0 | Old `--slot-save-path` files may not restore |
| RPC protocol v8 | v0.7.0 | All `ggml-rpc-server` peers must run the same build |
| Chat output internally an array of parts (`common_chat_session`) | v0.7.0 | **No visible change**: `/v1/chat/completions` `message.content` is still a string (verified) |

---

## 3. New options not covered by the v0.56 parameter DB

All added to `parameters_db.py` in v0.57.

| Flag | Default | Purpose |
|---|---|---|
| `--moe-cache-mib N` | 0 (off) | GPU LRU cache (MiB) for MoE experts kept in the CPU (`-cmoe`/`-ncmoe`). Split among GPUs like `-ts`. Experimental. Big decode win when experts are offloaded; benefit shrinks with speculative decoding batches |
| `--spec-draft-n-ubatch N` | 0 (= `-ub`) | Smaller physical batch for the draft context to save VRAM |
| `--spec-draft-sampling {greedy,probabilistic}` | greedy | Probabilistic draft + rejection sampling by the target |
| `--spec-synth-len L`, `--spec-synth-rates P0,P1,…` | – | Synthetic acceptance (benchmarking only) |
| `--spec-ngram-map-k-size-n/-size-m/-min-hits` | 12 / 48 / 1 | Parameters for `--spec-type ngram-map-k` |
| `--spec-ngram-map-k4v-size-n/-size-m/-min-hits` | 12 / 48 / 1 | Parameters for `--spec-type ngram-map-k4v` |
| `-Cd/--spec-draft-cpu-mask`, `-Crd/--spec-draft-cpu-range`, `--spec-draft-cpu-strict`, `--spec-draft-prio`, `--spec-draft-poll`, `-Cbd/--spec-draft-cpu-mask-batch`, `--spec-draft-cpu-strict-batch`, `--spec-draft-prio-batch`, `--spec-draft-poll-batch` | same as main model | CPU affinity / priority / polling for the draft model |
| `--cors-methods`, `--cors-headers` | `GET, POST, DELETE, OPTIONS` / `*` | CORS control |
| `--cors-credentials`, `--no-cors-credentials` | enabled | With `--cors-origins *` the Origin is echoed and credentials allowed |

Speculative types available: `none, draft-simple, draft-eagle3, draft-mtp, draft-dflash, draft-dspark, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache`.

---

## 4. Other tools in the build

### Unified `llama.exe`

```
llama <command> [options]
  serve          HTTP API server            (= llama-server)
  cli            interactive CLI            (= llama-cli)
  update         update llama to the latest release
  download       download a model
  completion     text completion
  bench          llama-bench
  batched-bench  batched decoding benchmark
  fit-params     compute parameters that fit in device memory
  quantize / perplexity / version / licenses / help
```
`llama-server.exe` stays as a separate binary; the launcher keeps using it.

### llama-bench (b11723)

New/notable options: `-fitt/--fit-target <MiB>`, `-fitc/--fit-ctx`, `--repack <0|1>`, `-lzm <on|auto|off>`,
`-lm <auto|none|mmap|mlock|mmap+mlock|dio>`, `-nopo <0|1>`, `--no-host <0|1>`, `-embd`, `--progress`, `-oe` (output to stderr),
`-sm none|layer|row|tensor`, `-hf` repo download. Per-GPU lists use `/` (`-ts 1/1`, `-dev CUDA0/CUDA1`), `-ot` uses `;`.

JSON/JSONL record fields (verified):
```
build_commit, build_number, cpu_info, gpu_info, backends, model_filename, model_type, model_size, model_n_params,
n_batch, n_ubatch, n_threads, cpu_mask, cpu_strict, poll, type_k, type_v, n_gpu_layers, n_cpu_moe, split_mode,
main_gpu, no_kv_offload, flash_attn (-1 = auto), devices ("auto"), tensor_split, tensor_buft_overrides ("none"),
load_mode, lazy_mode, embeddings, no_op_offload (int), no_host, repack (bool), fit_target, fit_min_ctx,
n_prompt, n_gen, n_depth, test_time, avg_ns, stddev_ns, avg_ts, stddev_ts, samples_ns, samples_ts
```

### llama-fit-params

Same common params as the server, plus `-fitp/--fit-print [on|off]` (env `LLAMA_ARG_FIT_ESTIMATE`).
Only reads GGUF metadata, so it finishes in about 1–3 s even for very large models. Results go to **stdout** and logs to stderr.

```
> llama-fit-params -m model.gguf -c 0 -np 1
-c 262144 -ngl 65 -ts 31,34                     <- fitted CLI arguments (one line)

> llama-fit-params -m model.gguf -c 4096 -np 1 -ngl all -fit off -ctk f16 -ctv f16 -fitp on
CUDA0 7252 205 268                              <- device  model_MiB  context_MiB  compute_MiB
CUDA1 7835 199 591
Host 682 0 116
```
Verified on Signal 27B (hybrid Qwen3.5-style): the context at `-c 4096` is 404 MiB and at `-c 8192` it is 660 MiB. The slope
is **0.0625 MiB/token**, exactly the 256 MiB / 4096 cells that `llama_kv_cache: size` reports. The intercept (~148 MiB) is
the fixed recurrent state. The launcher v0.57 uses this as a fast KV-cost probe.

### llama-results

Generates or checks reference results (`-o/--output-file FNAME`, `--check`). The launcher does not use it.

---

## 5. Log formats verified against b11723

Every log line now has the prefix `<elapsed> <level> <component> <func>:`, for example `1.11.041.737 I srv  llama_server: model loaded`.
Regexes are defined in `ui/main_window.py` (`__init__`).

| Regex | Status | Real line |
|---|---|---|
| `tps_regex` | OK | `slot print_timing: id  0 \| task 0 \|        eval time =    2683.14 ms /    64 tokens (   42.59 ms per token,    23.48 tokens per second)` |
| `idle_regex` | OK | `srv  update_slots: all slots are idle` |
| `layer_count_regex` | OK | `print_info: n_layer = 64` |
| `context_length_regex` | OK | `qwen35.context_length u32 = 262144` |
| `kv_cache_regex` | OK | `llama_kv_cache: size =  256.00 MiB (  4096 cells,  16 layers,  1/1 seqs), K (f16): 128.00 MiB, V (f16): 128.00 MiB` |
| `kv_memory_table_regex` | NOT VERIFIED | The memory breakdown table is printed only on a clean shutdown. Fallback only |
| `buffer_cpu_regex` | **BROKEN → fixed** | `load_tensors:   CPU_Mapped model buffer size =   682.03 MiB` (also `CPU_REPACK`) |
| `buffer_cuda_regex` | OK | `load_tensors:        CUDA0 model buffer size =  7252.61 MiB` |
| `cuda_device_regex` | OK | `CUDA0: NVIDIA GeForce RTX 5060 Ti (16283 MiB, 15172 MiB free)` (`--list-devices`) |
| `cuda_pci_regex` | OK | `llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 5060 Ti) (0000:01:00.0) - 15172 MiB free` |
| "model loaded" | OK | `srv  llama_server: model loaded` |
| `listening_regex` (new in v0.57) | OK | `srv  llama_server: listening on http://127.0.0.1:9997` |
| `n_expert` | OK | `print_info: n_expert = 0` |

Other useful lines:
```
srv  init_listene: Use --ui/--no-ui (or deprecated --webui/--no-webui) to enable/disable
srv  load_model: speculative decoding will use checkpoints
srv  load_model: initializing, n_slots = 1, n_ctx_slot = 4096, kv_unified = 'false'
srv  load_model: prompt cache is enabled, size limit: 8192 MiB
srv  load_model: context checkpoints enabled, max = 32, min spacing = 8192
W srv  llama_server: security: no API key is set and CORS allows all origins
```

---

## 6. HTTP API notes

- Default address: `127.0.0.1:9931`.
- `GET /health`: returns 503 `{"error":{"code":503,"message":"Loading model"}}` while loading, then 200 `{"status":"ok"}`.
- `POST /v1/chat/completions` accepts `n_predict`, and the reply contains `timings` (verified):
  `cache_n, prompt_n, prompt_ms, prompt_per_token_ms, prompt_per_second, predicted_n, predicted_ms, predicted_per_token_ms, predicted_per_second`
  (plus `draft_n` and `draft_n_accepted` when speculative decoding is active), and
  `usage` {`completion_tokens`, `prompt_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`}.
  `message` has `role`, `content` (string) and `reasoning_content`.
- Other endpoints: `/completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/embedding(s)`, `/reranking`, `/infill`, `/props`,
  `/slots`, `/metrics`, `/lora-adapters`, `/v1/models`, `/v1/completions`, `/v1/chat/completions/control`, `/v1/systemone`.
- Router mode: `--models-dir`, `--models-preset` (INI), `--models-max` (4), `--models-autoload`.

---

## 7. New models / features worth knowing

- **MoE expert cache** (`--moe-cache-mib`), shared across GPUs.
- **Speculative decoding**: LiliCorr (candidate selection on top of DFlash), DSpark (Gemma 4 backbone), MTP for GLM5-Next,
  Qwen4Exp, Nemotron and Qwen3.8 Flash Next, probabilistic draft sampling, and draft checkpoints in slot save/restore.
- **Models**: GLM-5.3-Flash, Qwen4Exp, K2 Horizon, Prism Bonsai 2 27B, EmbeddingGemma-2, MiniCPM-V 4.7, Nemotron Super 3.5 VL,
  Nemotron Bolt 74B A9B, Ling 3.0 VL, MiMo-V2.6, HunyuanOCR, Tencent Hy 4 and Maple 20B-A1B, plus decision models
  (Clef, Nimble, LiquidAI d1, pplx-decider) served through `/v1/systemone`.
- **Web UI**: Models Manager, Discover Models (HF Hub), resumable downloads and memory-fit estimation.
- **Agent features** (experimental): `--tools`, `--tools-runtime docker:/podman:/ssh:`, `--mcp-servers-config/-json`, `-ag/--agent`.

---

## 8. Impact on this project (v0.57)

| File | Change |
|---|---|
| `core/llama_cli.py` | `default_port(cli_info)`; migration `--webui/--no-webui` → `--ui/--no-ui` |
| `core/fit_params.py` (new) | Wrapper for `llama-fit-params`: fitted args, `-fitp` memory, KV cost from two context sizes |
| `ui/main_window.py` | Port from the build + `listening_regex`; `CPU(_Mapped\|_REPACK)` buffer regex; `--no-ui`; passes the llama.cpp dir to the wizard |
| `tuning_wizard.py` | Phase 2 uses llama-fit-params (with the server probe as fallback); fit suggestion; Phase 6 "MoE expert cache" dimension |
| `ui/summary_panel.py` | Fit suggestion line; "MoE expert cache" sweep checkbox |
| `ui/bench_dialog.py` | New fields `-lzm`, `-nkvo`, `--no-host`, `-nopo`, `--repack`; `repack` → `-nr` |
| `parameters_db.py` | 25 new flags, port 9931, `--no-ui`, `-cram` text, help text |

Pending / ideas for the future:
- `kv_memory_table_regex` cannot be verified while the launcher kills the server. It is only a fallback now that the probe uses fit-params.
- Support `llama.exe serve` as the executable (it is a single binary that handles every command).
- Expose `llama-bench -fitt` so benchmarks fit memory automatically.
- `--spec-draft-sampling probabilistic` could be another dimension of the speculative sweep.

---

## 9. How to repeat this sync next time

```powershell
$dir = 'A:/AI_Tools/llama.cpp'
& "$dir/llama-cli.exe" --version
& "$dir/llama-server.exe" --help 2>&1 | Out-File -Encoding utf8 server_help.txt
& "$dir/llama-bench.exe" --help 2>&1 | Out-File -Encoding utf8 bench_help.txt
& "$dir/llama.exe" help all
```

Diff the help against the parameter DB (run from the repo root):

```python
import sys, re; sys.path.insert(0, '.')
from Llamacpp_Model_launcher.core.llama_cli import parse_help
from Llamacpp_Model_launcher import parameters_db as db
entries = parse_help(open('server_help.txt', encoding='utf-8-sig').read())
fm = {f: e for e in entries for f in e.flags}
known = {r.get('prefix') for g in db.LLAMA_CPP_PARAMETERS for r in g['parameters']}
for pre in sorted(p for p in known if p):
    e = fm.get(pre)
    if e is None or e.removed or e.deprecated:
        print('DB flag gone/removed/deprecated:', pre)
for e in entries:
    if not e.removed and not (set(e.flags) & known):
        print('NEW:', e.section, '|', ', '.join(e.flags), '|', e.placeholder)
```

Check the log regexes:
1. Start a small model on an unused port with `-lv 4 -np 1 -fit off`, redirecting stderr to a file.
2. Wait for `/health` to return 200.
3. POST one `/v1/chat/completions` request.
4. Run every regex from `MainWindow.__init__` against the file.
5. Also check the `timings` keys of the JSON reply.

Also look at the release notes for each `vX.Y.Z` tag between the two builds (the nightly build number appears in "Assets").

---

## 10. Full llama-server parameter reference (b11723)

Generated with `parse_help()` from `llama-server --help`. **NEW (not in DB v0.56)** marks the options that the
launcher database did not cover before v0.57.

#### common params

| Flags | Value | Default | Env | Notes |
|---|---|---|---|---|
| `-h, --help, --usage` |  |  |  | **NEW (not in DB v0.56)** print usage and exit |
| `--version` |  |  |  | show version and build info |
| `-cl, --cache-list` |  |  |  | show list of models in cache |
| `--completion-bash` |  |  |  | **NEW (not in DB v0.56)** print source-able bash completion script for llama.cpp |
| `-t, --threads` | `N` | -1 | `LLAMA_ARG_THREADS` | number of CPU threads to use during generation |
| `-tb, --threads-batch` | `N` | same as --threads |  | number of threads to use during batch and prompt processing |
| `-C, --cpu-mask` | `M` | "" |  | CPU affinity mask: arbitrarily long hex. Complements cpu-range |
| `-Cr, --cpu-range` | `lo-hi` |  |  | range of CPUs for affinity. Complements --cpu-mask |
| `--cpu-strict` | `<0\|1>` | 0 |  | use strict CPU placement |
| `--prio` | `N` | 0 |  | set process/thread priority : low(-1), normal(0), medium(1), high(2), realtime(3) |
| `--poll` | `<0...100>` | 50 |  | use polling level to wait for work (0 - no polling, default: 50) |
| `-Cb, --cpu-mask-batch` | `M` | same as --cpu-mask |  | CPU affinity mask: arbitrarily long hex. Complements cpu-range-batch |
| `-Crb, --cpu-range-batch` | `lo-hi` |  |  | ranges of CPUs for affinity. Complements --cpu-mask-batch |
| `--cpu-strict-batch` | `<0\|1>` | same as --cpu-strict |  | use strict CPU placement |
| `--prio-batch` | `N` | 0 |  | set process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime |
| `--poll-batch` | `<0\|1>` | same as --poll |  | use polling to wait for work |
| `-c, --ctx-size` | `N` | 0, 0 = loaded from model | `LLAMA_ARG_CTX_SIZE` | size of the prompt context |
| `-n, --predict, --n-predict` | `N` | -1, -1 = infinity | `LLAMA_ARG_N_PREDICT` | number of tokens to predict |
| `-b, --batch-size` | `N` | 2048 | `LLAMA_ARG_BATCH` | logical maximum batch size |
| `-ub, --ubatch-size` | `N` | 512 | `LLAMA_ARG_UBATCH` | physical maximum batch size |
| `--keep` | `N` | 0, -1 = all |  | number of tokens to keep from the initial prompt |
| `--swa-full` |  | false | `LLAMA_ARG_SWA_FULL` | use full-size SWA cache |
| `-fa, --flash-attn` | `[on\|off\|auto]` | 'auto' | `LLAMA_ARG_FLASH_ATTN` | set Flash Attention use ('on', 'off', or 'auto', default: 'auto') |
| `--perf, --no-perf` |  | false | `LLAMA_ARG_PERF` | whether to enable internal libllama performance timings |
| `-e, --escape, --no-escape` |  | true |  | whether to process escapes sequences (\n, \r, \t, \', \", \\) |
| `--rope-scaling` | `{none,linear,yarn}` |  | `LLAMA_ARG_ROPE_SCALING_TYPE` | RoPE frequency scaling method, defaults to linear unless specified by the model |
| `--rope-scale` | `N` |  | `LLAMA_ARG_ROPE_SCALE` | RoPE context scaling factor, expands context by a factor of N |
| `--rope-freq-base` | `N` | loaded from model | `LLAMA_ARG_ROPE_FREQ_BASE` | RoPE base frequency, used by NTK-aware scaling |
| `--rope-freq-scale` | `N` |  | `LLAMA_ARG_ROPE_FREQ_SCALE` | RoPE frequency scaling factor, expands context by a factor of 1/N |
| `--yarn-orig-ctx` | `N` | 0 = model training context size | `LLAMA_ARG_YARN_ORIG_CTX` | YaRN: original context size of model |
| `--yarn-ext-factor` | `N` | -1.00, 0.0 = full interpolation | `LLAMA_ARG_YARN_EXT_FACTOR` | YaRN: extrapolation mix factor |
| `--yarn-attn-factor` | `N` | -1.00 | `LLAMA_ARG_YARN_ATTN_FACTOR` | YaRN: scale sqrt(t) or attention magnitude |
| `--yarn-beta-slow` | `N` | -1.00 | `LLAMA_ARG_YARN_BETA_SLOW` | YaRN: high correction dim or alpha |
| `--yarn-beta-fast` | `N` | -1.00 | `LLAMA_ARG_YARN_BETA_FAST` | YaRN: low correction dim or beta |
| `-kvo, --kv-offload, -nkvo, --no-kv-offload` |  | enabled | `LLAMA_ARG_KV_OFFLOAD` | whether to enable KV cache offloading |
| `--repack, -nr, --no-repack` |  | enabled | `LLAMA_ARG_REPACK` | whether to enable weight repacking |
| `--no-host` |  |  | `LLAMA_ARG_NO_HOST` | bypass host buffer allowing extra buffers to be used |
| `-ctk, --cache-type-k` | `TYPE` | f16 | `LLAMA_ARG_CACHE_TYPE_K` | KV cache data type for K allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 |
| `-ctv, --cache-type-v` | `TYPE` | f16 | `LLAMA_ARG_CACHE_TYPE_V` | KV cache data type for V allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 |
| `-dt, --defrag-thold` | `N` |  | `LLAMA_ARG_DEFRAG_THOLD` | **DEPRECATED** KV cache defragmentation threshold (DEPRECATED) |
| `--rpc` | `SERVERS` |  | `LLAMA_ARG_RPC` | comma-separated list of RPC servers (host:port) |
| `-lm, --load-mode` | `MODE` | auto | `LLAMA_ARG_LOAD_MODE` | model loading mode - auto: mmap, unless a device does not support it - none: no special loading mode - mmap: memory-map model (if mmap disabled,… |
| `-lzm, --lazy-mode` | `MODE` | auto | `LLAMA_ARG_LAZY_MODE` | on-demand reading of certain tensors, for example per-layer embeddings - on: read the rows of such tensors from disk on demand instead of keeping… |
| `--numa` | `TYPE` |  | `LLAMA_ARG_NUMA` | attempt optimizations that help on some NUMA systems - distribute: spread execution evenly over all nodes - isolate: only spawn threads on CPUs on… |
| `-dev, --device` | `<dev1,dev2,..>` |  | `LLAMA_ARG_DEVICE` | comma-separated list of devices to use for offloading (none = don't offload) use --list-devices to see a list of available devices |
| `--list-devices` |  |  |  | print list of available devices and exit |
| `-ot, --override-tensor` | `<tensor name pattern>=<buffer type>,...` |  | `LLAMA_ARG_OVERRIDE_TENSOR` | override tensor buffer type |
| `-cmoe, --cpu-moe` |  |  | `LLAMA_ARG_CPU_MOE` | keep all Mixture of Experts (MoE) weights in the CPU |
| `-ncmoe, --n-cpu-moe` | `N` |  | `LLAMA_ARG_N_CPU_MOE` | keep the Mixture of Experts (MoE) weights of the first N layers in the CPU |
| `--moe-cache-mib` | `N` | 0, disabled | `LLAMA_ARG_MOE_CACHE_MIB` | **NEW (not in DB v0.56)** GPU cache size in MiB for the MoE experts kept in the CPU. with multiple GPUs, it is split among them like the layers (--tensor-split) |
| `-ncffn, --n-cpu-ffn` | `N` |  | `LLAMA_ARG_N_CPU_FFN` | keep the dense FFN weights of the first N layers in the CPU (dense models; for MoE expert weights use --n-cpu-moe) |
| `-ngl, --gpu-layers, --n-gpu-layers` | `N` | auto | `LLAMA_ARG_N_GPU_LAYERS` | max. number of layers to store in VRAM, either an exact number, 'auto', or 'all' |
| `-sm, --split-mode` | `{none,layer,row,tensor}` |  | `LLAMA_ARG_SPLIT_MODE` | how to split the model across multiple GPUs, one of: - none: use one GPU only - layer (default): split layers and KV across GPUs (pipelined) -… |
| `-ts, --tensor-split` | `N0,N1,N2,...` |  | `LLAMA_ARG_TENSOR_SPLIT` | fraction of the model to offload to each GPU, comma-separated list of proportions, e.g. 3,1 |
| `-mg, --main-gpu` | `INDEX` | 0 | `LLAMA_ARG_MAIN_GPU` | the GPU to use for the model (with split-mode = none), or for intermediate results and KV (with split-mode = row) |
| `-fit, --fit` | `[on\|off]` | 'on' | `LLAMA_ARG_FIT` | whether to adjust unset arguments to fit in device memory ('on' or 'off', default: 'on') |
| `-fitt, --fit-target` | `MiB0,MiB1,MiB2,...` | 1024 | `LLAMA_ARG_FIT_TARGET` | target margin per device for --fit, comma-separated list of values, single value is broadcast across all devices, default: 1024 |
| `-fitc, --fit-ctx` | `N` | 4096 | `LLAMA_ARG_FIT_CTX` | minimum ctx size that can be set by --fit option, default: 4096 |
| `--check-tensors` |  | false |  | check model tensor data for invalid values |
| `--override-kv` | `KEY=TYPE:VALUE,...` |  |  | advanced option to override model metadata by key. to specify multiple overrides, either use comma-separated values. types: int, float, bool, str.… |
| `--op-offload, --no-op-offload` |  | true |  | whether to offload host tensor operations to device |
| `--lora` | `FNAME` |  |  | path to LoRA adapter (use comma-separated values to load multiple adapters) |
| `--lora-scaled` | `FNAME:SCALE,...` |  |  | path to LoRA adapter with user defined scaling (format: FNAME:SCALE,...) note: use comma-separated values |
| `--control-vector` | `FNAME` |  |  | add a control vector note: use comma-separated values to add multiple control vectors |
| `--control-vector-scaled` | `FNAME:SCALE,...` |  |  | add a control vector with user defined scaling SCALE note: use comma-separated values (format: FNAME:SCALE,...) |
| `--control-vector-layer-range` | `START END` |  |  | layer range to apply the control vector(s) to, start and end inclusive |
| `-m, --model` | `FNAME` |  | `LLAMA_ARG_MODEL` | model path to load |
| `-mu, --model-url` | `MODEL_URL` | unused | `LLAMA_ARG_MODEL_URL` | model download url |
| `-dr, --docker-repo` | `[<repo>/]<model>[:quant]` | unused | `LLAMA_ARG_DOCKER_REPO` | Docker Hub model repository. repo is optional, default to ai/. quant is optional, default to :latest. example: gemma3 |
| `-hf, -hfr, --hf-repo` | `<user>/<model>[:quant]` | unused | `LLAMA_ARG_HF_REPO` | Hugging Face model repository; quant is optional, case-insensitive, default to Q4_K_M, or falls back to the first file in the repo if Q4_K_M… |
| `-hff, --hf-file` | `FILE` | unused | `LLAMA_ARG_HF_FILE` | Hugging Face model file. If specified, it will override the quant in --hf-repo |
| `-hft, --hf-token` | `TOKEN` | value from HF_TOKEN environment variable | `HF_TOKEN` | Hugging Face access token |
| `--log-disable` |  |  |  | Log disable |
| `--log-file` | `FNAME` |  | `LLAMA_ARG_LOG_FILE` | Log to file |
| `--log-jsonl, --no-log-jsonl` |  | disabled | `LLAMA_ARG_LOG_JSONL` | Log as JSONL (one JSON object per line) to stdout, this also disables colored logging |
| `--log-colors` | `[on\|off\|auto]` | 'auto' | `LLAMA_ARG_LOG_COLORS` | Set colored logging ('on', 'off', or 'auto', default: 'auto') 'auto' enables colors when output is to a terminal |
| `-v, --verbose, --log-verbose` |  |  |  | Set verbosity level to infinity (i.e. log all messages, useful for debugging) |
| `--offline` |  |  | `LLAMA_ARG_OFFLINE` | Offline mode: forces use of cache, prevents network access |
| `-lv, --verbosity, --log-verbosity` | `N` | 3 | `LLAMA_ARG_LOG_VERBOSITY` | Set the verbosity threshold. Messages with a higher verbosity will be ignored. Values: - 0: generic output - 1: error - 2: warning - 3: info - 4:… |
| `--log-prefix, --no-log-prefix` |  |  | `LLAMA_ARG_LOG_PREFIX` | Enable prefix in log messages |
| `--log-timestamps, --no-log-timestamps` |  |  | `LLAMA_ARG_LOG_TIMESTAMPS` | Enable timestamps in log messages |
| `--spec-draft-type-k, -ctkd, --cache-type-k-draft` | `TYPE` | f16 | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` | KV cache data type for K for the draft model allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 |
| `--spec-draft-type-v, -ctvd, --cache-type-v-draft` | `TYPE` | f16 | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V` | KV cache data type for V for the draft model allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1 |

#### sampling params

| Flags | Value | Default | Env | Notes |
|---|---|---|---|---|
| `--samplers` | `SAMPLERS` | penalties;dry;top_n_sigma;top_k;typ_p;to |  | samplers that will be used for generation in the order, separated by ';' |
| `-s, --seed` | `SEED` | -1, use random seed for -1 |  | RNG seed |
| `--sampler-seq, --sampling-seq` | `SEQUENCE` | edskypmxt |  | simplified sequence for samplers that will be used |
| `--ignore-eos` |  |  |  | ignore end of stream token and continue generating (implies --logit-bias EOS-inf) |
| `--temp, --temperature` | `N` | 0.80 | `LLAMA_ARG_TEMPERATURE` | temperature |
| `--top-k` | `N` | 40, 0 = disabled | `LLAMA_ARG_TOP_K` | top-k sampling |
| `--top-p` | `N` | 0.95, 1.0 = disabled | `LLAMA_ARG_TOP_P` | top-p sampling |
| `--min-p` | `N` | 0.05, 0.0 = disabled | `LLAMA_ARG_MIN_P` | min-p sampling |
| `--top-nsigma, --top-n-sigma` | `N` | -1.00, -1.0 = disabled |  | top-n-sigma sampling |
| `--xtc-probability` | `N` | 0.00, 0.0 = disabled |  | xtc probability |
| `--xtc-threshold` | `N` | 0.10, 1.0 = disabled |  | xtc threshold |
| `--typical, --typical-p` | `N` | 1.00, 1.0 = disabled |  | locally typical sampling, parameter p |
| `--repeat-last-n` | `N` | 64, 0 = disabled |  | last n tokens to consider for penalize |
| `--repeat-penalty` | `N` | 1.00, 1.0 = disabled | `LLAMA_ARG_REPEAT_PENALTY` | penalize repeat sequence of tokens |
| `--presence-penalty` | `N` | 0.00, 0.0 = disabled | `LLAMA_ARG_PRESENCE_PENALTY` | repeat alpha presence penalty |
| `--frequency-penalty` | `N` | 0.00, 0.0 = disabled | `LLAMA_ARG_FREQUENCY_PENALTY` | repeat alpha frequency penalty |
| `--dry-multiplier` | `N` | 0.00, 0.0 = disabled |  | set DRY sampling multiplier |
| `--dry-base` | `N` | 1.75 |  | set DRY sampling base value |
| `--dry-allowed-length` | `N` | 2 |  | set allowed length for DRY sampling |
| `--dry-penalty-last-n` | `N` | 64, 0 = disable |  | set DRY penalty for the last n tokens |
| `--dry-sequence-breaker` | `STRING` |  |  | add sequence breaker for DRY sampling, clearing out default breakers ('\n', ':', '"', '*') in the process; use "none" to not use any sequence breakers |
| `--adaptive-target` | `N` | -1.00 |  | adaptive-p: select tokens near this probability (valid range 0.0 to 1.0; negative = disabled) |
| `--adaptive-decay` | `N` | 0.90 |  | adaptive-p: decay rate for target adaptation over time. lower values are more reactive, higher values are more stable. (valid range 0.0 to 0.99) |
| `--dynatemp-range` | `N` | 0.00, 0.0 = disabled |  | dynamic temperature range |
| `--dynatemp-exp` | `N` | 1.00 |  | dynamic temperature exponent |
| `--mirostat` | `N` | 0, 0 = disabled, 1 = Mirostat, 2 = Miros |  | use Mirostat sampling. Top K, Nucleus and Locally Typical samplers are ignored if used. |
| `--mirostat-lr` | `N` | 0.10 |  | Mirostat learning rate, parameter eta |
| `--mirostat-ent` | `N` | 5.00 |  | Mirostat target entropy, parameter tau |
| `-l, --logit-bias` | `TOKEN_ID(+/-)BIAS` |  |  | modifies the likelihood of token appearing in the completion, i.e. `--logit-bias 15043+1` to increase likelihood of token ' Hello', or… |
| `--grammar` | `GRAMMAR` |  |  | BNF-like grammar to constrain generations (see samples in grammars/ dir) |
| `--grammar-file` | `FNAME` |  |  | file to read grammar from |
| `-j, --json-schema` | `SCHEMA` |  |  | JSON schema to constrain generations (https://json-schema.org/), e.g. `{"type": "object"}` for any JSON object |
| `-jf, --json-schema-file` | `FILE` |  |  | File containing a JSON schema to constrain generations (https://json-schema.org/), e.g. `{"type": "object"}` for any JSON object |
| `-bs, --backend-sampling` |  | disabled | `LLAMA_ARG_BACKEND_SAMPLING` | enable backend sampling (experimental) |

#### speculative params

| Flags | Value | Default | Env | Notes |
|---|---|---|---|---|
| `--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft` | `<user>/<model>[:quant]` | unused | `LLAMA_ARG_SPEC_DRAFT_HF_REPO` | Same as --hf-repo, but for the draft model |
| `--spec-draft-threads, -td, --threads-draft` | `N` | same as --threads |  | number of threads to use during generation |
| `--spec-draft-threads-batch, -tbd, --threads-batch-draft` | `N` | same as --threads-draft |  | number of threads to use during batch and prompt processing |
| `--spec-draft-cpu-mask, -Cd, --cpu-mask-draft` | `M` | same as --cpu-mask |  | **NEW (not in DB v0.56)** Draft model CPU affinity mask. Complements cpu-range-draft |
| `--spec-draft-cpu-range, -Crd, --cpu-range-draft` | `lo-hi` |  |  | **NEW (not in DB v0.56)** Ranges of CPUs for affinity. Complements --cpu-mask-draft |
| `--spec-draft-cpu-strict, --cpu-strict-draft` | `<0\|1>` | same as --cpu-strict |  | **NEW (not in DB v0.56)** Use strict CPU placement for draft model |
| `--spec-draft-prio, --prio-draft` | `N` | 0 |  | **NEW (not in DB v0.56)** set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime |
| `--spec-draft-poll, --poll-draft` | `<0\|1>` | same as --poll |  | **NEW (not in DB v0.56)** Use polling to wait for draft model work |
| `--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft` | `M` | same as --cpu-mask |  | **NEW (not in DB v0.56)** Draft model CPU affinity mask. Complements cpu-range-draft |
| `--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft` | `<0\|1>` | --cpu-strict-draft |  | **NEW (not in DB v0.56)** Use strict CPU placement for draft model |
| `--spec-draft-prio-batch, --prio-batch-draft` | `N` | 0 |  | **NEW (not in DB v0.56)** set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime |
| `--spec-draft-poll-batch, --poll-batch-draft` | `<0\|1>` | --poll-draft |  | **NEW (not in DB v0.56)** Use polling to wait for draft model work |
| `--spec-draft-override-tensor, -otd, --override-tensor-draft` | `<tensor name pattern>=<buffer type>,...` |  |  | override tensor buffer type for draft model |
| `--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft` |  |  | `LLAMA_ARG_SPEC_DRAFT_CPU_MOE` | keep all Mixture of Experts (MoE) weights in the CPU for the draft model |
| `--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft` | `N` |  | `LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE` | keep the Mixture of Experts (MoE) weights of the first N layers in the CPU for the draft model |
| `--spec-draft-n-max` | `N` | 3 | `LLAMA_ARG_SPEC_DRAFT_N_MAX` | number of tokens to draft for speculative decoding |
| `--spec-draft-n-min` | `N` | 0 | `LLAMA_ARG_SPEC_DRAFT_N_MIN` | minimum number of draft tokens to use for speculative decoding |
| `--spec-draft-n-ubatch` | `N` | 0 - same as --n-ubatch | `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` | **NEW (not in DB v0.56)** physical maximum batch size of the draft context, use a smaller value to spare VRAM |
| `--spec-synth-len` | `L` |  | `LLAMA_ARG_SPEC_SYNTH_LEN` | **NEW (not in DB v0.56)** target mean synthetic acceptance length, including the target token (benchmarking only) |
| `--spec-synth-rates` | `P0,P1,...` |  | `LLAMA_ARG_SPEC_SYNTH_RATES` | **NEW (not in DB v0.56)** comma-separated unconditional per-position synthetic acceptance probabilities (benchmarking only) |
| `--spec-draft-p-split, --draft-p-split` | `P` | 0.10 | `LLAMA_ARG_SPEC_DRAFT_P_SPLIT` | speculative decoding split probability |
| `--spec-draft-p-min, --draft-p-min` | `P` | 0.00 | `LLAMA_ARG_SPEC_DRAFT_P_MIN` | minimum speculative decoding probability (greedy) |
| `--spec-draft-backend-sampling, --no-spec-draft-backend-sampling` |  | enabled | `LLAMA_ARG_SPEC_DRAFT_BACKEND_SAMPLING` | offload draft sampling to the backend |
| `--spec-draft-sampling` | `{greedy,probabilistic}` | greedy | `LLAMA_ARG_SPEC_DRAFT_SAMPLING` | **NEW (not in DB v0.56)** how the draft is sampled: greedy takes its argmax, probabilistic samples it and has the target verify by rejection sampling |
| `--spec-draft-device, -devd, --device-draft` | `<dev1,dev2,..>` | follows |  | comma-separated list of devices to use for offloading the draft model (none = don't offload, default: follows --device) use --list-devices to see… |
| `--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft` | `N` | auto | `LLAMA_ARG_N_GPU_LAYERS_DRAFT` | max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' |
| `--spec-draft-model, -md, --model-draft` | `FNAME` | unused | `LLAMA_ARG_SPEC_DRAFT_MODEL` | draft model for speculative decoding |
| `--spec-type` | `none,draft-simple,draft-eagle3,draft-mtp,draft-dflash,draft-dspark,ngram-simple,ngram-map-k,ngram-map-k4v,ngram-mod,ngram-cache` | none | `LLAMA_ARG_SPEC_TYPE` | comma-separated list of types of speculative decoding to use |
| `--spec-ngram-mod-n-min` | `N` | 48 |  | minimum number of ngram tokens to use for ngram-based speculative decoding |
| `--spec-ngram-mod-n-max` | `N` | 64 |  | maximum number of ngram tokens to use for ngram-based speculative decoding |
| `--spec-ngram-mod-n-match` | `N` | 24 |  | ngram-mod lookup length |
| `--spec-ngram-simple-size-n` | `N` | 12 |  | ngram size N for ngram-simple speculative decoding, length of lookup n-gram |
| `--spec-ngram-simple-size-m` | `N` | 48 |  | ngram size M for ngram-simple speculative decoding, length of draft m-gram |
| `--spec-ngram-simple-min-hits` | `N` | 1 |  | minimum hits for ngram-simple speculative decoding |
| `--spec-ngram-map-k-size-n` | `N` | 12 |  | **NEW (not in DB v0.56)** ngram size N for ngram-map-k speculative decoding, length of lookup n-gram |
| `--spec-ngram-map-k-size-m` | `N` | 48 |  | **NEW (not in DB v0.56)** ngram size M for ngram-map-k speculative decoding, length of draft m-gram |
| `--spec-ngram-map-k-min-hits` | `N` | 1 |  | **NEW (not in DB v0.56)** minimum hits for ngram-map-k speculative decoding |
| `--spec-ngram-map-k4v-size-n` | `N` | 12 |  | **NEW (not in DB v0.56)** ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram |
| `--spec-ngram-map-k4v-size-m` | `N` | 48 |  | **NEW (not in DB v0.56)** ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram |
| `--spec-ngram-map-k4v-min-hits` | `N` | 1 |  | **NEW (not in DB v0.56)** minimum hits for ngram-map-k4v speculative decoding |
| `--draft, --draft-n, --draft-max` | `N` |  | `LLAMA_ARG_DRAFT_MAX` | **REMOVED** the argument has been removed. use --spec-draft-n-max or --spec-ngram-mod-n-max |
| `--draft-min, --draft-n-min` | `N` |  | `LLAMA_ARG_DRAFT_MIN` | **REMOVED** the argument has been removed. use --spec-draft-n-min or --spec-ngram-mod-n-min |
| `--spec-ngram-size-n` | `N` |  |  | **REMOVED** the argument has been removed. use the respective --spec-ngram-*-size-n or --spec-ngram-mod-n-match |
| `--spec-ngram-size-m` | `N` |  |  | **REMOVED** the argument has been removed. use the respective --spec-ngram-*-size-m |
| `--spec-ngram-min-hits` | `N` |  |  | **REMOVED** the argument has been removed. use the respective --spec-ngram-*-min-hits |

#### example-specific params

| Flags | Value | Default | Env | Notes |
|---|---|---|---|---|
| `-lcs, --lookup-cache-static` | `FNAME` |  |  | path to static lookup cache to use for lookup decoding (not updated by generation) |
| `-lcd, --lookup-cache-dynamic` | `FNAME` |  |  | path to dynamic lookup cache to use for lookup decoding (updated by generation) |
| `--kv-unified-per-slot` | `N` | unset, behavior unchanged | `LLAMA_ARG_KV_UNIFIED_PER_SLOT` | context limit per parallel slot. when set without -c/--ctx-size, the shared KV pool is sized to n_parallel*N |
| `-ctxcp, --ctx-checkpoints, --swa-checkpoints` | `N` | 32 | `LLAMA_ARG_CTX_CHECKPOINTS` | max number of context checkpoints to create per slot |
| `-cms, --checkpoint-min-step` | `N` | 8192, 0 = no minimum | `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT` | minimum spacing between context checkpoints in tokens |
| `-cram, --cache-ram` | `N` | 8192, 0 for decision models, -1 - no lim | `LLAMA_ARG_CACHE_RAM` | set the maximum cache size in MiB |
| `-kvu, --kv-unified, -no-kvu, --no-kv-unified` |  | enabled if number of slots is auto | `LLAMA_ARG_KV_UNIFIED` | use single unified KV buffer shared across all sequences |
| `--cache-idle-slots, --no-cache-idle-slots` |  | enabled, requires cache-ram | `LLAMA_ARG_CACHE_IDLE_SLOTS` | save idle slots to the prompt cache on new task, and clear them when using unified KV |
| `--context-shift, --no-context-shift` |  | disabled | `LLAMA_ARG_CONTEXT_SHIFT` | whether to use context shift on infinite text generation |
| `-r, --reverse-prompt` | `PROMPT` |  |  | halt generation at PROMPT, return control in interactive mode |
| `-sp, --special` |  | false |  | special tokens output enabled |
| `--warmup, --no-warmup` |  | enabled |  | whether to perform warmup with an empty run |
| `--spm-infill` |  | disabled |  | use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this. |
| `--pooling` | `{none,mean,cls,last,rank}` |  | `LLAMA_ARG_POOLING` | pooling type for embeddings, use model default if unspecified |
| `-np, --parallel` | `N` | -1, -1 = auto | `LLAMA_ARG_N_PARALLEL` | number of server slots |
| `-cb, --cont-batching, -nocb, --no-cont-batching` |  | enabled | `LLAMA_ARG_CONT_BATCHING` | whether to enable continuous batching (a.k.a dynamic batching) |
| `-mm, --mmproj` | `FILE` |  | `LLAMA_ARG_MMPROJ` | path to a multimodal projector file. see tools/mtmd/README.md note: if -hf is used, this argument can be omitted |
| `-mmu, --mmproj-url` | `URL` |  | `LLAMA_ARG_MMPROJ_URL` | URL to a multimodal projector file. see tools/mtmd/README.md |
| `--mmproj-auto, --no-mmproj, --no-mmproj-auto` |  | enabled | `LLAMA_ARG_MMPROJ_AUTO` | whether to use multimodal projector file (if available), useful when using -hf |
| `--mmproj-offload, --no-mmproj-offload` |  | enabled | `LLAMA_ARG_MMPROJ_OFFLOAD` | whether to enable GPU offloading for multimodal projector |
| `-mmdev, --mmproj-device` | `DEVICE` | follows | `MTMD_BACKEND_DEVICE` | device to use for multimodal projector (none = don't offload, default: follows --device) use --list-devices to see a list of available devices |
| `--image-min-tokens` | `N` | read from model | `LLAMA_ARG_IMAGE_MIN_TOKENS` | minimum number of tokens each image can take, only used by vision models with dynamic resolution |
| `--image-max-tokens` | `N` | read from model | `LLAMA_ARG_IMAGE_MAX_TOKENS` | maximum number of tokens each image can take, only used by vision models with dynamic resolution |
| `--mtmd-batch-max-tokens` | `N` | 1024 | `LLAMA_ARG_MTMD_BATCH_MAX_TOKENS` | maximum number of image tokens per batch when encoding images |
| `--video-fps` | `N` | 4.0 | `LLAMA_ARG_VIDEO_FPS` | target video frame rate |
| `--video-timestamp-interval` | `N` | 5000 | `LLAMA_ARG_VIDEO_TIMESTAMP_INTERVAL` | interval in milliseconds between text timestamps |
| `--video-ffmpeg-dir` | `DIR` | search in PATH | `LLAMA_ARG_VIDEO_FFMPEG_DIR` | path to the directory containing ffmpeg and ffprobe |
| `-a, --alias` | `STRING` |  | `LLAMA_ARG_ALIAS` | set model name aliases, comma-separated (to be used by API) |
| `--tags` | `STRING` |  | `LLAMA_ARG_TAGS` | set model tags, comma-separated (informational, not used for routing) |
| `--embd-normalize` | `N` | 2 |  | normalisation for embeddings (-1=none, 0=max absolute int16, 1=taxicab, 2=euclidean, >2=p-norm) |
| `--host` | `HOST` | 127.0.0.1 | `LLAMA_ARG_HOST` | IP addresses to listen on, comma-separated, or UNIX socket paths ending in .sock; with multiple TCP addresses, :: binds IPv6 only; overlapping… |
| `--port` | `PORT` | 9931 | `LLAMA_ARG_PORT` | port to listen |
| `--reuse-port` |  | disabled | `LLAMA_ARG_REUSE_PORT` | allow multiple sockets to bind to the same port |
| `--path` | `PATH` |  | `LLAMA_ARG_STATIC_PATH` | path to serve static files from |
| `--cors-origins` | `ORIGINS` | * | `LLAMA_ARG_CORS_ORIGINS` | comma-separated list of allowed origins for CORS if set to special value 'localhost', reflect the Origin header only if it is localhost |
| `--cors-methods` | `METHODS` | GET, POST, DELETE, OPTIONS | `LLAMA_ARG_CORS_METHODS` | **NEW (not in DB v0.56)** comma-separated list of allowed methods for CORS |
| `--cors-headers` | `HEADERS` | * | `LLAMA_ARG_CORS_HEADERS` | **NEW (not in DB v0.56)** comma-separated list of allowed headers for CORS |
| `--cors-credentials, --no-cors-credentials` |  | enabled | `LLAMA_ARG_CORS_CREDENTIALS` | **NEW (not in DB v0.56)** whether to allow credentials for CORS note: if this is enabled and --cors-origins is set to * (default), the Origin header will be echoed back,… |
| `--api-prefix` | `PREFIX` |  | `LLAMA_ARG_API_PREFIX` | prefix path the server serves from, without the trailing slash |
| `--ui-config, --webui-config` | `JSON` |  | `LLAMA_ARG_UI_CONFIG` | JSON that provides default UI settings (overrides UI defaults) |
| `--ui-config-file, --webui-config-file` | `PATH` |  | `LLAMA_ARG_UI_CONFIG_FILE` | JSON file that provides default UI settings (overrides UI defaults) |
| `--ui-mcp-proxy, --webui-mcp-proxy, --no-ui-mcp-proxy, --no-webui-mcp-proxy` |  | disabled | `LLAMA_ARG_UI_MCP_PROXY` | experimental: whether to enable MCP CORS proxy - do not enable in untrusted environments |
| `--tools` | `TOOL1,TOOL2,...` | no tools | `LLAMA_ARG_TOOLS` | experimental: whether to enable built-in tools for AI agents - do not enable in untrusted environments specify "all" to enable all tools available… |
| `--tools-runtime` | `OPTION` | none, use host environment | `LLAMA_ARG_TOOLS_RUNTIME` | experimental: run tools in a separate runtime environment available options: 'docker:<image>', 'podman:<image>': spin up a new container and reuse… |
| `--mcp-servers-config` | `PATH` | none | `LLAMA_ARG_MCP_SERVERS_CONFIG` | experimental: path to JSON file with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments note: for… |
| `--mcp-servers-json` | `JSON` | none | `LLAMA_ARG_MCP_SERVERS_JSON` | experimental: inline JSON with MCP server definitions (Cursor-compatible format) - do not enable in untrusted environments note: for security… |
| `-ag, --agent, -no-ag, --no-agent` |  | disabled | `LLAMA_ARG_AGENT` | whether to enable CORS proxy and all built-in tools - do not enable in untrusted environments note: for security reasons, this will limit… |
| `--ui, --webui, --no-ui, --no-webui` |  | enabled | `LLAMA_ARG_UI` | whether to enable the Web UI |
| `--embedding, --embeddings` |  | disabled | `LLAMA_ARG_EMBEDDINGS` | restrict to only support embedding use case; use only with dedicated embedding models |
| `--rerank, --reranking` |  | disabled | `LLAMA_ARG_RERANKING` | enable reranking endpoint on server |
| `--api-key` | `KEY` | none | `LLAMA_API_KEY` | API key to use for authentication, multiple keys can be provided as a comma-separated list |
| `--api-key-file` | `FNAME` | none | `LLAMA_ARG_API_KEY_FILE` | path to file containing API keys, one per line; lines starting with a hash are treated as comments |
| `--ssl-key-file` | `FNAME` |  | `LLAMA_ARG_SSL_KEY_FILE` | path to file a PEM-encoded SSL private key |
| `--ssl-cert-file` | `FNAME` |  | `LLAMA_ARG_SSL_CERT_FILE` | path to file a PEM-encoded SSL certificate |
| `--chat-template-kwargs` | `STRING` |  | `LLAMA_ARG_CHAT_TEMPLATE_KWARGS` | sets additional params for the json template parser, must be a valid json object string, e.g. '{"key1":"value1","key2":"value2"}' |
| `-to, --timeout` | `N` | 3600 | `LLAMA_ARG_TIMEOUT` | server read/write timeout in seconds |
| `--sse-ping-interval` | `N` | 30 | `LLAMA_ARG_SSE_PING_INTERVAL` | server SSE ping interval in seconds (-1 = disabled, default: 30) |
| `--threads-http` | `N` | -1 | `LLAMA_ARG_THREADS_HTTP` | number of threads used to process HTTP requests |
| `--cache-prompt, --no-cache-prompt` |  | enabled | `LLAMA_ARG_CACHE_PROMPT` | whether to enable prompt caching |
| `--cache-reuse` | `N` | 0 | `LLAMA_ARG_CACHE_REUSE` | min chunk size to attempt reusing from the cache via KV shifting, requires prompt caching to be enabled |
| `--metrics` |  | disabled | `LLAMA_ARG_ENDPOINT_METRICS` | enable prometheus compatible metrics endpoint |
| `--props` |  | disabled | `LLAMA_ARG_ENDPOINT_PROPS` | enable changing global properties via POST /props |
| `--slots, --no-slots` |  | enabled | `LLAMA_ARG_ENDPOINT_SLOTS` | expose slots monitoring endpoint |
| `--slot-save-path` | `PATH` | disabled | `LLAMA_ARG_SLOT_SAVE_PATH` | path to save slot kv cache |
| `--media-path` | `PATH` | disabled |  | directory for loading local media files; files can be accessed via file:// URLs using relative paths |
| `--models-dir` | `PATH` | disabled | `LLAMA_ARG_MODELS_DIR` | directory containing models for the router server |
| `--models-preset` | `PATH` | disabled | `LLAMA_ARG_MODELS_PRESET` | path to INI file containing model presets for the router server |
| `--models-max` | `N` | 4, 0 = unlimited | `LLAMA_ARG_MODELS_MAX` | for router server, maximum number of models to load simultaneously |
| `--models-autoload, --no-models-autoload` |  | enabled | `LLAMA_ARG_MODELS_AUTOLOAD` | for router server, whether to automatically load models |
| `--jinja, --no-jinja` |  | enabled | `LLAMA_ARG_JINJA` | whether to use jinja template engine for chat |
| `--reasoning-format` | `FORMAT` | auto | `LLAMA_ARG_THINK` | controls whether thought tags are allowed and/or extracted from the response, and in which format they're returned; one of: - none: leaves… |
| `-rea, --reasoning` | `[on\|off\|auto]` | 'auto' | `LLAMA_ARG_REASONING` | Use reasoning/thinking in the chat ('on', 'off', or 'auto', default: 'auto' (detect from template)) |
| `--reasoning-effort` | `LEVEL` | default | `LLAMA_ARG_REASONING_EFFORT` | reasoning effort level given to the chat template: 'default' to keep the template default, or a level such as 'minimal', 'low', 'medium', 'high',… |
| `--reasoning-budget` | `N` | -1 | `LLAMA_ARG_THINK_BUDGET` | token budget for thinking: -1 for unrestricted, 0 for immediate end, N>0 for token budget |
| `--reasoning-budget-message` | `MESSAGE` | none | `LLAMA_ARG_THINK_BUDGET_MESSAGE` | message injected before the end-of-thinking tag when reasoning budget is exhausted |
| `--reasoning-preserve, --no-reasoning-preserve` |  | enabled | `LLAMA_ARG_REASONING_PRESERVE` | preserve reasoning trace in the full history, not just the last assistant message compatible with certain templates having… |
| `--chat-template` | `JINJA_TEMPLATE` | template taken from model's metadata | `LLAMA_ARG_CHAT_TEMPLATE` | set custom jinja chat template if suffix/prefix are specified, template will be disabled only commonly used templates are accepted (unless --jinja… |
| `--chat-template-file` | `JINJA_TEMPLATE_FILE` | template taken from model's metadata | `LLAMA_ARG_CHAT_TEMPLATE_FILE` | set custom jinja chat template file if suffix/prefix are specified, template will be disabled only commonly used templates are accepted (unless… |
| `--skip-chat-parsing, --no-skip-chat-parsing` |  | disabled | `LLAMA_ARG_SKIP_CHAT_PARSING` | force a pure content parser, even if a Jinja template is specified; model will output everything in the content section, including any reasoning… |
| `--prefill-assistant, --no-prefill-assistant` |  | prefill enabled | `LLAMA_ARG_PREFILL_ASSISTANT` | whether to prefill the assistant's response if the last message is an assistant message when this flag is set, if the last message is an assistant… |
| `-sps, --slot-prompt-similarity` | `SIMILARITY` | 0.10, 0.0 = disabled |  | how much the prompt of a request must match the prompt of a slot in order to use that slot |
| `--lora-init-without-apply` |  | disabled |  | load LoRA adapters without applying them (apply later via POST /lora-adapters) |
| `--sleep-idle-seconds` | `SECONDS` | -1; -1 = disabled |  | number of seconds of idleness after which the server will sleep |
| `--log-prompts-dir` | `PATH` | disabled |  | Log prompts to directory (auto-created if not present; only used for debugging, default: disabled) |
| `--embd-gemma-default` |  |  |  | use default EmbeddingGemma model (note: can download weights from the internet) |
| `--fim-qwen-1.5b-default` |  |  |  | use default Qwen 2.5 Coder 1.5B (note: can download weights from the internet) |
| `--fim-qwen-3b-default` |  |  |  | use default Qwen 2.5 Coder 3B (note: can download weights from the internet) |
| `--fim-qwen-7b-default` |  |  |  | use default Qwen 2.5 Coder 7B (note: can download weights from the internet) |
| `--fim-qwen-7b-spec` |  |  |  | use Qwen 2.5 Coder 7B + 0.5B draft for speculative decoding (note: can download weights from the internet) |
| `--fim-qwen-14b-spec` |  |  |  | use Qwen 2.5 Coder 14B + 0.5B draft for speculative decoding (note: can download weights from the internet) |
| `--fim-qwen-30b-default` |  |  |  | use default Qwen 3 Coder 30B A3B Instruct (note: can download weights from the internet) |
| `--gpt-oss-20b-default` |  |  |  | use gpt-oss-20b (note: can download weights from the internet) |
| `--gpt-oss-120b-default` |  |  |  | use gpt-oss-120b (note: can download weights from the internet) |
| `--vision-gemma-4b-default` |  |  |  | use Gemma 3 4B QAT (note: can download weights from the internet) |
| `--vision-gemma-12b-default` |  |  |  | use Gemma 3 12B QAT (note: can download weights from the internet) |
| `--spec-default` |  |  |  | enable default speculative decoding config |

