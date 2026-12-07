# llama.cpp v1.1.1 (b12977) – Sync Notes

Reference document for keeping **Llama.cpp Model Launcher** in sync with llama.cpp.
Written for the v0.58 sync (2026-12-05). Previous sync: **b11723** (launcher v0.57, see [llama.cpp-b11723.md](llama.cpp-b11723.md)).

> Use this file as the starting point for the next sync: section 8 lists the exact steps to repeat the analysis.

---

## 1. Build info

```
> llama-server --version
version: 1.1.1-dev (build 12977, commit 1579b0254)
built with Clang 22.1.8 for Windows x86_64
```

Verified with the official `llama-b12977-bin-win-cpu-x64.zip` (help text, `llama-fit-params`, log formats, one chat request with Qwen4-35B-A3B) and with `llama-b12977-bin-win-cuda-13.5-x64.zip` + `cudart-llama-bin-win-cuda-13.5-x64.zip` on 2× RTX 5060 Ti (driver 617.42, CUDA UMD 13.4: the 13.5 runtime works through CUDA minor-version compatibility). The CUDA 12.4 package has no native sm_120 (RTX 50) code. CUDA lines verified: `using device CUDA0 (...) (0000:01:00.0)`, `CUDA0 model buffer size`, the memory-breakdown table. OOM messages were not reproduced.

Qwen4 UD-Q4_K_XL on 2× 16 GB per `llama-fit-params -fitp`: CUDA0 10.9 GB + CUDA1 11.8 GB of weights, PLE table on Host. Loading from a SATA QLC SSD (ADATA SU630) took 3 min 38 s with the file partly in the Windows cache and more than 10 min cold, 20 s when fully cached (see section 4b). With `-lzm on` the PLE rows are also read from disk on every token: keep Qwen4 on an NVMe drive.

### Releases between the two syncs

| Version | Nightly build | Date | Highlights |
|---|---|---|---|
| (sync v0.57) | b11723 | 2026-10-19 | Previous launcher baseline |
| v0.8.0 | b11960 | 2026-10-28 | `--model`/`-hf` required; `--connect` P2P tunnel; router `--models-memory-margin`; `/v1/realtime`, `POST /tts`; MoE host experts use a 50/50 SLRU cache; `-sm tensor` refused on MoE-amax-rescaling archs; tensor parallel for 4–10 GPUs |
| v0.9.0 | b12110 | 2026-11-04 | FP8 E4M3 quant type; `flash_attn_ext_rows` (faster unified KV with several sequences); NCCL multi-node tensor parallelism; MTP hidden state saved in context checkpoints; Mistral Large 4 |
| v1.0.0 | b12359 | 2026-11-13 | **`-dt/--defrag-thold` deleted**; `-ctk/-ctv f8_e4m3`; `--shard`/`--ple` (external PLE/engram shards); `--allow-unauthenticated-tools`, `--media-allow-private-urls`; `--moe-cache-cpu-share`; Windows unbuffered model load; reference-counted context checkpoints; `/v1/audio/speech` |
| v1.1.0 | b12774 | 2026-11-26 | `--ui-agent`, `--ui-mcp-proxy-allow-private-urls`, `--tts-lang`, `--tts-voice`; `-ts`/`-fitt` accept up to `llama_max_devices()` entries; DFlash split into `draft-dflash`/`draft-dflash2`/`draft-dspark`/`draft-lilicorr`; GDN replay instead of rollback; Llama Chat Web UI moved to `ui/apps/chat` |
| **v1.1.1** | **b12977** | 2026-12-04 | **Qwen4-35B-A3B** (`qwen4exp`, PR #33626); shell-tool background tasks (`/tools/tasks`); SWA cells shared by several sequences are reused; checkpoint replay at temperature 0 always makes progress; KV rotation fits quantized K/V; `-sm tensor` refused for Hadamard-folded GGUFs; ggml v1.2.0 |

Sources: [releases](https://github.com/ggml-org/llama.cpp/releases) ·
[v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) ·
[v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0) ·
[v1.0.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0) ·
[v0.9.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.9.0) ·
[v0.8.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.8.0) ·
[Qwen4 PR #33626](https://github.com/ggml-org/llama.cpp/pull/33626) ·
source files at tag `v1.1.1`: `common/arg.cpp`, `common/fit.cpp`, `src/llama-arch.cpp`, `src/llama-model.cpp`, `src/llama-model-loader.cpp`, `src/models/*.cpp`

---

## 2. Breaking / behaviour changes that affect the launcher

| Change | Since | Impact on the launcher |
|---|---|---|
| `-dt/--defrag-thold` **deleted** (no "argument has been removed" stub: the server refuses to start) | v1.0.0 | **Fixed**: `llama_cli._DELETED_FLAGS` drops it when the build does not know it |
| `-c 0` now means "full trained context, never reduce it" (`fit_params_min_ctx = UINT32_MAX`, `common/arg.cpp`) | ≤ v1.1.1 | `fit_params.fit_suggestion()` passed `-c 0`: with Qwen4 (1M context) llama.cpp kept 1M tokens and offloaded layers instead. **Fixed**: no `-c`, so fit starts from the trained context and reduces it |
| PLE tables can be read lazily (`TENSOR_READ_LAZY`) for `qwen4exp`, `gemma4`, `deepseek41`, `hy_v4_flash`; they get their own `CPU_Mapped` buffer | ≤ v1.1.1 | Resource Guard counted the 10–22 GB table as RAM. **Fixed** (subtracts `lazy read enabled` sizes) |
| `per_layer_token_embd` is a layer-**input** tensor: always CPU (or disk), never VRAM | – | The wizard sized VRAM with the whole file (34 GB for a 23 GB GPU footprint). **Fixed**: `model_size_gb` excludes it |
| Several KV caches per model (Qwen4: attention + QSA indexer keys) | ≤ v1.1.1 | The fallback KV probe stopped at the first `llama_kv_cache: size =` line (≈ -20 %). **Fixed**: stops at the compute-buffer line |
| With `-fit on` (default) and `-lv 4`, the fit pass logs `common_params_fit_impl: id=0, n_layer= 0, ...` and memory-breakdown tables **before** the model's `print_info: n_layer = 40` | ≤ v1.1.1 | Phase 1 read `n_layer = 0`. **Fixed**: regex needs whitespace before `=`; Phase 1/2 probes run with `-fit off` |
| `-sm tensor` refused for 46 architectures and Hadamard-folded GGUFs | v0.8.0 / v1.1.1 | The sweep wasted a full load on it. **Fixed**: skipped from the GGUF header |
| `--model` or `-hf` required | v0.8.0 | No change (the launcher always passes `-m`) |
| `--json-schema` passed into chat parsing (grammar accounts for reasoning) | v1.1.1 | No change |
| `/v1/chat/completions` `message.content` | – | Still a string (verified) |

---

## 3. New llama-server options (diff of `--help`, b11723 → b12977)

| Flag | Notes | In parameter DB |
|---|---|---|
| `--moe-cache-cpu-share F` | Share (0–1) of MoE-cache misses the CPU computes from RAM once the cache is full (default 0) | ✅ + wizard sweep |
| `--ple`, `--shard FNAME,...` | Extra GGUF shards, e.g. an engram file of another precision | ✅ |
| `--connect`, `--connect-code CODE` | Experimental P2P tunnel (llama-connect) | ✅ |
| `--models-memory-margin N` | Router: MiB to keep free per device, LRU unload | ✅ |
| `--allow-unauthenticated-tools` | Tools/MCP on a non-loopback address without API key | ✅ |
| `--media-allow-private-urls` | Media URLs to private addresses | ✅ |
| `--ui-agent` | Llama Chat agent mode with nothing enabled on the server | ✅ |
| `--ui-mcp-proxy-allow-private-urls` | MCP proxy may reach LAN/localhost | ✅ |
| `--tts-lang`, `--tts-voice` | Audio generation language / voice | ✅ |
| `-ctk/-ctv f8_e4m3` | New KV cache type | ✅ (`_KV_TYPES`) |
| `--spec-type draft-dflash2`, `draft-lilicorr` | New speculative types | ✅ (`_SPEC_TYPES`) |

Removed: `-dt, --defrag-thold`. Defaults unchanged for `--port` (9931), `-fit` (on), `-fitt` (1024), `-np` (-1), `-fa` (auto), `-lm` (auto), `-lzm` (auto), `-sm` (layer), `-ctxcp` (32), `-cram` (8192).
`llama-bench --help` is unchanged.
`--mtp`, `--dflash`, `--eagle3` exist in `arg.cpp` but only for the download tool (fetch a model's sidecar).

---

## 4. Log formats verified against b12977 (Qwen4, CPU build)

```
I add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled
I load_tensors: enabling prefetch for 'per_layer_token_embd.weight'
I load_tensors:   CPU_Mapped model buffer size = 22326.44 MiB
I load_tensors:   CPU_Mapped model buffer size =   670.66 MiB
I load_tensors:   CPU_Mapped model buffer size = 10986.57 MiB      <- the lazy table
I llama_kv_cache:        CPU KV buffer size =    80.00 MiB
I llama_kv_cache: size =   80.00 MiB (  4096 cells,  10 layers,  1/1 seqs), K (f16):   40.00 MiB, V (f16):   40.00 MiB
I llama_memory_recurrent:        CPU RS buffer size =    63.09 MiB
I llama_kv_cache:        CPU KV buffer size =    20.00 MiB      <- QSA indexer keys
I sched_reserve:        CPU compute buffer size =   160.12 MiB
I srv  server_on_li: listening on http://127.0.0.1:39931
```

Every `MainWindow` regex was run against this log: `tps`, `idle`, `n_layer` (40), `context_length` (1048576), `kv_cache` (2 matches, summed), `buffer_cpu`, `listening` match. The `timings` keys of a chat reply are unchanged (`predicted_per_second`, `prompt_per_second`, …).
`llama-fit-params -fitp on` still prints `Host 27071 263 533` (device, model, context, compute MiB).

The CUDA run (2× RTX 5060 Ti, `-fit on --device CUDA0,CUDA1 -lzm on --spec-type draft-mtp`) was checked the same way. It adds two buffer lines per GPU (`CUDA0 13586.48`, `CUDA1 9704.22` MiB summed), the fit pass's memory-breakdown tables and `id=0, n_layer= 0` lines (see section 2), and `draft acceptance` / `draft_n` / `draft_n_accepted` in the timings.

### 4b. Silent load phases (why the wizard no longer uses fixed load timeouts)

llama-server writes nothing while it reads the weights. Gaps measured with Qwen4 on a SATA QLC SSD:

| Phase (last line before the gap) | File partly cached | Cold |
|---|---|---|
| `enabling prefetch for 'per_layer_token_embd.weight'` → `offloading output layer to GPU` (PLE prefetch, 10.7 GB) | 53 s | 133 s |
| last `model buffer size` line → `model loaded` (21 GB copied to the GPUs) | 156 s | > 460 s (killed at the 600 s test limit) |
| Fully cached (RAM standby list) | 20 s in total | – |

An mmap load reads through page faults: on Windows psutil's `io_counters().read_bytes` stays at 0 while `memory_info().num_page_faults` grows (~1 fault per 4 KiB page; a cached load showed 1.5–3.7 M faults per 5 s sample). `core/load_watchdog.py` therefore samples page faults, read bytes, CPU time and RSS of the server process tree (on Windows QProcess runs `cmd.exe`, the server is its child) and log output every 5 s. A load is stalled only after 120 s without any of them, or after 30 min in total. Each test's own timeout starts at `model loaded`.

---

## 5. Qwen4-35B-A3B in llama.cpp

Facts read from a UD-Q4_K_XL GGUF (`general.architecture = qwen4exp`) and `src/models/qwen4exp.cpp`:

| Item | Value | What the launcher does |
|---|---|---|
| Layers | `block_count` 41 = 40 + 1 MTP layer (`blk.40.nextn.*`), `nextn_predict_layers = 1` | MTP proposed at depth **2** (sweep tests 1–5) |
| Attention | 3 Gated-DeltaNet (recurrent) + 1 Qwen Sparse Attention layer per block: only **10 layers hold KV** | KV ≈ 0.024 MiB/token f16 (+63 MiB recurrent state), measured by `llama-fit-params` |
| Experts | 256 routed + shared, 8 active, `expert_feed_forward_length` 512 | MoE strategies, `-ncmoe`, MoE cache + CPU share sweep |
| PLE / engram | `per_layer_token_embd.weight` 10.7 GB (IQ4_NL) in shard 2, lazy-readable | Excluded from VRAM sizing; `-lzm off` proposed when free RAM ≥ table + 8 GB, else `-lzm on`; sweep measures both |
| Context | 1,048,576 | Phase 4 can go very high: 262K costs ~3.5 GB with q8_0 KV |
| `-sm tensor` | Supported (not in the refusal list) unless `prism.hadamard.version` is set. With an uneven `-ts` it puts most weights on one GPU and aborts | Tested in the multi-GPU sweep, without `-ts` |
| Sampling | `general.sampling.temp 1.0, top_p 0.95, top_k 20` in the GGUF | Applied by llama.cpp unless overridden; nothing added |
| Minimum build | b12969 (bartowski quantized with it); verified on b12977 | – |

Recommended by Unsloth / Qwen: thinking `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`; non-thinking `-rea off --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`. MTP acceptance ≈ 0.89 / 0.68 / 0.5 at depth 1 / 2 / 3. Unsloth reports ~70 → ~130 t/s on 16–24 GB cards with `--moe-cache-mib` when experts are in RAM.
Sources: [HF blog](https://huggingface.co/blog/qwen4) · [Unsloth guide](https://unsloth.ai/docs/models/qwen4) · [Unsloth MTP](https://unsloth.ai/docs/models/mtp) · [ggml-org GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) · [bartowski GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) · [computingforgeeks](https://computingforgeeks.com/run-qwen4-35b-a3b-locally/)

### 5b. Tuning findings (measured here + community, 2026-12-06)

Own measurements, Qwen4-35B-A3B-Uncensored-Heretic-v2 UD-Q4_K_XL on 2× RTX 5060 Ti, file on the SATA SSD (`benchmark_history.jsonl`: 208 llama-bench pp512/tg256 pairs, ratios between configurations that differ in one setting only, plus one wizard sweep at `-c 223232 -ncmoe 2 -sm layer`):

| Setting | Effect |
|---|---|
| MTP `--spec-type draft-mtp` | n-max 1 / 2 / 3 / 4 / 5 → 101 / **110** / 103 / 93 / 83 t/s (acceptance 94 / 75 / 58 / 43 / 34 %); off ≈ 78 t/s |
| `--moe-cache-mib` (`-ncmoe 2` = 928 MiB of experts in RAM) | 0 → 512 → 1024: TG 77.7 → 80.6 → 85.1, PP 1185 → 1542 → 1893; 2048 / 4096 same as 1024 |
| `-lzm on` vs `off` | PP ×0.63, TG ×0.93 (rows read from the SATA SSD) |
| `-ncmoe 3` vs `2` | PP ×0.77, TG ×0.97 |
| `-lm none` vs `mmap` | PP ×0.96, TG ×0.94; `dio` ≈ `mmap` |
| `-ub 1024` vs 512 (server, 2027-token prompt) | PP 1185 → 1580, TG same; no effect on pp512 |
| `-t 6` vs `10`, `--no-host`, `--repack` | no effect |
| `-nkvo` | TG ×0.21: never |

Full Tuning Wizard run, 2026-12-07 (Multi-GPU VRAM, `-c 131072`, q8_0 KV, `-lzm off`, `-lm none`, `-ub 1024`; median of 3 API runs on the wizard's 2K-token prompt). Phase 3 found the whole model in VRAM: `-ngl 99 -ts 0.532,0.468`, no `-ncmoe` (the user's command had `-ncmoe 3`), ~1 GB free per GPU when loaded:

| Candidate | TG t/s | PP t/s | Draft acceptance | Outcome |
|---|---|---|---|---|
| **Baseline: MTP n-max 2** | **107.1** | 2290 | 74 % | **best** |
| Speculative off | 81.8 | 2414 | – | slower |
| MTP n-max 1 / 3 / 4 / 5 | 93.6 / 97.4 / 85.9 / 79.1 | – | 93 / 53 / 39 / 32 % | slower |
| `-sm tensor` (with `-ts`) | – | – | – | crashed: 17.2 GB on one GPU (fixed: tensor drops `-ts`) |
| `-sm tensor --no-mmproj-offload`, no `-ts` (re-measured by hand, same harness as a layer run at 102.9 / 2315) | 85.1 | 1313 | 55 % | slower; with the projector on GPU it does not fit |
| `-ctk/-ctv f16` | – | – | – | crashed on the first request (VRAM) |
| `-ctk/-ctv f8_e4m3` | – | – | – | crashed while loading |
| `-ctkd/-ctvd q8_0` (MTP KV) | 82.1 | 1617 | 74 % | slower |
| `-ctkd/-ctvd f8_e4m3` | – | – | – | crashed while loading |
| `-ub 256` / `2048` | 96.7 / crash | 1855 / – | 68 % | slower / out of VRAM |
| `-lzm on` | 91.4 | 1926 | 74 % | slower (×0.85 / ×0.84) |

Result: the run's best is the starting point, which already applied the wizard's proposals (MTP depth 2, `-lzm off`, whole model in VRAM): 107 t/s against 81.8 t/s without MTP in the same run (+31 % TG; the original command, with `-ncmoe 3` and no MTP, is slower still: ~78 t/s in the earlier measurements). Saved as a separate `(Optimized)` entry in the models file.

Follow-up, same day (each configuration loaded fresh; the wizard's API benchmark, median of 3, plus a rewrite test: a 6 KB Python file copied back with one rename, raw `/completion`, temperature 0, 768 tokens, median of 2). The first base run (TG 95) was taken while other GPU programs were busy and is left out:

| Configuration | Wizard TG / PP | Rewrite TG (acceptance) | Free VRAM GPU0 / GPU1 (loaded) |
|---|---|---|---|
| Tuned (MTP 2, `-ub 1024`, 131K) | 110.2 / 2368 | 117 (85 %) | 924 / 986 MiB |
| `-ub 512` | 104.5 / 2373 | 115 (84 %) | 1866 / 1428 MiB |
| `draft-mtp,ngram-mod` | 145.0 / 2320 | 478 (96 %) | 942 / 986 MiB |
| `draft-mtp,ngram-mod -ub 512` | 111.2 / 2316 | 471 (96 %) | 1872 / 1428 MiB |
| … + `-lm mmap` | 111.0 / 2320 | 479 (96 %) | same |
| … + MTP n-max 3 | 99.5 / 2372 | 477 (95 %) | same |
| `draft-mtp,ngram-mod -ub 512 -c 196608` | 124.5 / 2223 | 480 (96 %) | 823 / 704 MiB |
| `-ctk/-ctv f8_e4m3` | refused after the load: "FP8 cache is not supported for architecture 'qwen4exp'" | | |

* N-gram drafting: ×4 on rewrites. On the wizard prompt it depends on whether the sampled answer copies the prompt's table (145 once, 111 otherwise), so the sweep keeps it when it is not slower.
* `-ub 512` vs 1024 with everything in VRAM: same speed, ~0.9 / 0.4 GB freed, enough for 196K context instead of 131K above the 600 MiB floor.
* `-lm mmap` vs `none`: no difference once the model is in VRAM (the earlier ×0.94 was with experts in RAM). Not a sweep dimension.
* Models file entry `(Optimized)` updated to `--spec-type draft-mtp,ngram-mod -ub 512 -c 196608`.

Community (same model; numbers not verified here):

* **Same hardware, 2× RTX 5060 Ti 16 GB** ([gshell.dev](https://gshell.dev/blog/qwen4-35b-rtx-5060-ti/)): everything in VRAM, no expert offload. `-sm tensor` 108 t/s vs `-sm layer` 91 (+18 %); tensor + MTP 1: 123 prose / 135 JSON; tensor + MTP 2: 114 / 141. Context with tensor + MTP 1: f16 KV up to 128K, q8_0 up to 192K, **q4_0 up to 262K with no measured speed cost**. The vision projector must run on the CPU (`--no-mmproj-offload`) to keep that context. `--fit` does not work with `-sm tensor`. `-b/-ub 4096` gives nothing and costs 1.6 GiB per card. `--spec-type draft-mtp,ngram-mod` (MTP + n-gram drafting): prose 117 → 121, JSON 133 → 151, rewriting a 4K-token file 142 → 605 t/s; greedy answers then differ between runs. Reasoning effort `medium` returns HTTP 400 with the stock template.
* **MoE cache** ([ibockowsky/qwen4-llama-bench](https://github.com/ibockowsky/qwen4-llama-bench), RTX 5090, Q8_0, `--cpu-moe`): +7.5–10 t/s per extra GB of cache; `--moe-cache-cpu-share 1.0` + `-t 8` fastest (+10 t/s), 0.25/0.5 slower than 0 (single runs); MTP n-max 2 best (+17.5 %), 3–4 collapse; `--spec-draft-n-ubatch 512` to save VRAM. [udero.io](https://udero.io/blog/running-qwen4-35b-a3b-with-384k-context-on-dual-rtx-3060-12gb-gpus) (2× RTX 3060): a cache that is too small is slower than none; upstream refuses `-sm tensor` together with `--moe-cache-mib`.
* **MTP depth**: Unsloth recommends 2; on 2× 5060 Ti with tensor split, 1 wins prose and 2 wins JSON. The wizard's benchmark prompt builds a table from given data (closer to JSON), so its winner can favour depth 2 and n-gram drafting.
* **Unsloth commands** ([docs](https://unsloth.ai/docs/models/qwen4)): `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU` (with NVMe), sampling thinking `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`, non-thinking `--reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --presence-penalty 1.5`. A Q8_0 engram (`--ple`) lowers KLD of UD-Q4_K_XL by ~6 %.
* `--fit on` + a large `--moe-cache-mib` crashed on Vulkan (fit fills VRAM first, then the cache is allocated on top): keep `-fit off` when setting the cache ([HF discussion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/8)).

Expected placement on **2× RTX 5060 Ti 16 GB**: Q4 (~23 GB GPU weights) fits fully in VRAM across both cards with a long context (Multi-GPU VRAM strategy; the sweep compares `-sm layer` and `-sm tensor`). On **one 16 GB card**: about 20 layers of experts in RAM (`-ncmoe`) plus `--moe-cache-mib` / `--moe-cache-cpu-share`.

---

## 6. Other models / features worth knowing

* Gemma 4, DeepSeek 4.1 and Hunyuan V4 Flash also read their PLE table lazily: same VRAM sizing and `-lzm on` proposal.
* New architectures since v0.7.0 include Mistral Large 4, Kimi-K3.1, MiniMax-M3.1, Inkling 2 (+ Mini, DSpark), Hy4 flash, RAON-1-mini, Amazon-FMR/Ergo, MiniCPM5 MoE, Apertus v1.5.
* MTP sidecar GGUFs (MTP head shipped separately, e.g. ggml-org Qwen4 repo): the trunk file declares `nextn_predict_layers` but has no NextN tensors, and `--spec-type draft-mtp` aborts. The launcher now detects this from the tensor table and tells you to add the sidecar with `-md`.

---

## 7. Impact on this project (v0.58)

* `core/gguf_reader.py`: reads the tensor table of every shard (`read_tensor_sizes`, `shard_paths`); new `ModelFeatures` fields `ple_bytes`, `ple_lazy_capable`, `mtp_in_sidecar`, `supports_sm_tensor`, `sampling_defaults`.
* `system_analyzer.py`: `model_size_gb` = GPU-offloadable weights; adds `model_file_size_gb`, `model_ple_gb`, `model_ple_lazy`.
* `tuning_wizard.py`: RAM-aware `-lzm off/on` proposal and `-lzm` sweep dimension; sweep starts from base optimizations + tuned values (MTP was lost after the first dimension); `-sm tensor` also tried with `--no-mmproj-offload`; MoE cache sizes capped at the experts kept in RAM; KV type sweeps (`-ctk/-ctv`, `-ctkd/-ctvd`: f16 / q8_0 / f8_e4m3); sweep candidates rejected below the per-GPU VRAM floor (VRAM captured in `MainWindow._on_api_benchmark_result`); per-arch MTP depth; KV size table per cache type (`_kv_cost_factor`, incl. `f8_e4m3`); `-sm tensor` skipped when unsupported; `--moe-cache-cpu-share` sweep dimension; dimensions built dynamically.
* `core/fit_params.py`: no `-c 0`; forwards `-lm`, `-lzm`, `--shard/--ple`, `--moe-cache-cpu-share`, `-nr`.
* `core/llama_cli.py`: drops `-dt/--defrag-thold`.
* `ui/main_window.py`: Resource Guard recomputes (no double counting) and ignores lazy tensors; KV probe waits for all caches; `n_layer` regex ignores the fit pass; wizard loads run under the load watchdog (`_start_wizard_load_phase` / `_end_wizard_load_phase`, failures through `_fail_wizard_step`).
* `core/load_watchdog.py` (new): `ProcessActivityProbe`, `LoadWatchdog`; the wizard treats `load_stalled` / `load_timeout` as a failed test, never as a VRAM verdict (`TuningWizard.LOAD_FAILURE_TYPES`).
* `parameters_db.py`: 11 new options (12 flags with the `--ple` alias), `f8_e4m3`, `draft-dflash2`, `draft-lilicorr`; help text.

---

## 8. How to repeat this sync next time

1. Download the CPU build of the target nightly into an empty folder (no install needed):
   `https://github.com/ggml-org/llama.cpp/releases/download/bNNNNN/llama-bNNNNN-bin-win-cpu-x64.zip`
2. `llama-server --version`, `llama-server --help > server_help.txt`, `llama-bench --help > bench_help.txt`.
3. Diff the help against the parameter DB with the script in section 9 of [llama.cpp-b11723.md](llama.cpp-b11723.md) (also compare `options` of every `select` row), and against the previous build's help for removed flags (watch for flags that vanish without a "removed" stub).
4. Check the log regexes: start a small model with `-lv 4 -np 1 -fit off -lm mmap -nr --no-warmup` on an unused port, wait for `/health`, POST one `/v1/chat/completions`, then run every `re.compile` of `MainWindow.__init__` against the captured log. Extract them with `ast` (`ast.parse` + `ast.literal_eval` of the first argument), not `eval` on source slices: several calls span multiple lines and the slice fails with `IndentationError`. Give the health wait at least 25 min on a slow drive.
5. Grep the tagged sources for behaviour the help does not show: `TENSOR_READ_LAZY` in `src/models/*.cpp`, `llm_arch_supports_sm_tensor` in `src/llama-arch.cpp`, `-c`/fit semantics in `common/arg.cpp` and `common/fit.cpp`.
6. Read the release notes of every `vX.Y.Z` tag between the two builds (the nightly number is in "Assets").
