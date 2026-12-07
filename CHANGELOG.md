# Changelog

All notable changes to this project will be documented in this file.

## [0.58] - 2026-12-05

Sync with llama.cpp **v1.1.1 (b12977)** and Qwen4 support. Reference: [`docs/llama.cpp-b12977.md`](docs/llama.cpp-b12977.md).

### Fixed
- **Tune Model took ~2 h up to the final benchmark on Qwen4 from a SATA SSD**: every test is a full model load (2.5–7.5 min), and the wizard ran far more of them than needed. In a simulation (2× 16 GB GPUs, Qwen4-like model, 131K target) a run now takes 10 loads up to Phase 5; the back-fill fix alone saved 26 loads with Multi-GPU VRAM, and the eviction and bisection fixes took MoE CPU offload at a 1M target from 126 to 33
  - **Fit tests leave the per-layer embedding table on disk** (`-lzm on`; Phases 1–4.5 and Phase 7). The table lives in system RAM, never in VRAM, so the test measures the same thing; with `-lzm off` every load read the 10.7 GB Qwen4 table and kept it in RAM, which also evicted the model from the file cache. The Resource Guard keeps the table's RAM free during those tests, and Phase 4.6, the benchmarks and the sweep run with the chosen `-lzm`
  - **Phase 1/2 probes load with `-lm mmap`**: with `-ngl 1` and `-lm none` the probe copied the whole model into RAM only to read the load log. The user's load mode is restored afterwards
  - **Phase 4 goes straight to the context the measured free VRAM can hold** (KV cost × the room above the per-GPU floor of the last passing load, ×0.9), instead of doubling from 4096: 128K of q8_0 KV on Qwen4 is ~1.7 GB, so 8K/16K/32K/64K were loads that could not fail. With a multi-GPU `-ts` the room of all GPUs adds up. Without a prediction (no telemetry or KV cost) it doubles as before; with CPU offload, layers only move to RAM when the prediction says the step does not fit (they were moved and then moved back by Phase 4.5)
  - **Phase 4 binary search stops within 5 % of the limit** (was 1024 tokens: ~3 extra loads at 128K)
  - **Phase 4 no longer retests contexts that already failed**: after a failure was resolved by moving the split, the search resumed by doubling from the passing context and loaded sizes above the lowest failure again (one wasted round, ~2 min on Qwen4). The next step is now capped at the midpoint below the lowest failure, and the search stops when that gap is within the 5 % resolution
  - **Phase 4.5 TS back-fill always ran 10 steps**: each new split went through the balancing helper, which moved a failing split back to the known-good one and reported success, so the loop never stopped (~20 loads that changed nothing). Each split is now tested once
  - **Tensor-split balancing between two GPUs bisects**: a failure on the primary bounds its share from above, one on the other GPU from below; once both are known the split is bisected, and it gives up when the bracket is under 0.01. The old step-and-midpoint logic re-widened the gap with each size-based step and took up to 18 loads per context level to give up on a context that fits on neither GPU
  - **Sweep: speculative depth is climbed, not tested in full**. Speed rises then falls with depth (MTP on Qwen4: 101 / 110 / 103 / 93 / 83 t/s at 1–5), so from the current depth the sweep tries the next depth up while it gets faster, and only goes down when going up did not help; the first slower depth ends a direction. With MTP at depth 2 that is n-max 3 and 1 (plus "speculative off") instead of 1, 3, 4 and 5: two fewer benchmark loads. When speculative decoding is off, the climb starts from the default depth. Draft-model depths (2–12) use the same climb
  - **Phase 4.6 reuses the last passing load test** when it ran exactly the tuned configuration (VRAM and RAM are captured at the same idle point after an inference), instead of loading the model again
- **Performance sweep dropped the chosen optimizations (MTP!) after its first dimension, and saved the result without them.** Options picked in the summary (`--spec-type draft-mtp`, KV type, `-lzm`...) were not part of the sweep's starting parameters, so once the speculative dimension had touched `--spec-type`, every later test ran with it reset, and so did the saved configuration. On Qwen4 (2× RTX 5060 Ti) this made every later candidate run at ~78 t/s against a 109 t/s MTP baseline, so none could win (MoE cache 1024 MiB: +9% TG / +60% PP lost), and the saved command had no MTP. The speculative dimension also re-tested the current depth and never offered "speculative off". The sweep now starts from the optimizations plus the tuned values
- **JSON values in the models file broke the launch and grew on every save**: an unquoted `--chat-template-kwargs {\"reasoning_effort\":\"high\"}` kept its backslashes when read, was escaped again when the command was built (`{\\\"...`), and llama-server refused to start ("parse error ... invalid literal"). Saving wrote the extra escaping back, so it grew with each save. The command parser now follows the Windows command-line rules for backslashes before a quote (the inverse of the `list2cmdline` used to build commands), so read → build → read gives the same values. Backslashes in paths and `-ot` regexes are unchanged. Lines already damaged by earlier saves keep their extra backslashes and need fixing once by hand
- **Tensor-split balancing moved 0.02 per attempt even when the OOM size was known**: each attempt is a full model load (Qwen4 from a SATA SSD: ~2.5 min), and a 1.2 GB OOM took 6 attempts (~19 min). The known allocation size now sets the first step, as it already did for a missed VRAM floor
- **`-lzm on` proposed even when it slows the model down**: reading the Qwen4 per-layer embedding table from a SATA SSD on every token cost 37% prompt processing and 7% generation speed (90 controlled llama-bench pairs). The wizard now proposes `-lzm off` (table resident) when free RAM holds the table plus 8 GB, `-lzm on` only otherwise
- **`-dt/--defrag-thold` made llama-server refuse to start** on llama.cpp v1.0.0+ (deleted without a "removed" stub). It is now dropped automatically when the build does not know it (`llama_cli._DELETED_FLAGS`)
- **llama.cpp fit suggestion with `-c 0`**: since v1.1.1 an explicit `-c 0` means "full trained context, never reduce it". For Qwen4 (1M context) the suggestion kept 1M tokens and offloaded layers instead. The probe no longer passes `-c`
- **Resource Guard counted model buffers again on every stdout read** during a load, so the detected RAM grew with each log chunk and could kill a load that fitted. Buffers are now recomputed from the log
- **Resource Guard counted lazily read tensors as RAM** (the 10–22 GB Qwen4 / Gemma 4 per-layer embedding table, read from disk on demand). Their size (`lazy read enabled` log line) is subtracted
- **KV probe fallback stopped at the first KV cache line**: models with several caches (Qwen4: attention + QSA indexer keys) were under-measured by ~20%. The probe now stops at the compute-buffer line, after every cache
- **Phase 1 found `n_layer = 0`** when the model command had no `-fit off`: llama-server's fit pass (on by default) logs `id=0, n_layer= 0, ...` before the model's own `print_info: n_layer = 40`, and the first match was used. The regex now only matches the model line, and the Phase 1/2 probes run with `-fit off` (the user's `-fit` is restored afterwards), which also keeps the fit pass's memory tables out of the KV measurement
- **Slow drives made the Tuning Wizard drop GPU layers**: every test ran on a wall-clock timeout that also covered the model load, and a timed-out NGL test was read as "did not fit". llama-server is silent while it copies weights to the GPUs: Qwen4 from a SATA QLC SSD took 3.5 min to load with a partly cached file and more than 10 min cold, past the 275 s test timeout (and the 60 s KV probe). The load is now watched by `core/load_watchdog.py`, which samples page faults (mmap loads are invisible to the read-byte counters on Windows), read bytes, CPU time and resident memory of the server and its children every 5 s. A load fails only after 120 s with no activity or 30 min in total, as `load_stalled` / `load_timeout`, which the wizard does not treat as a VRAM failure. Step timeouts start once the model has loaded, and "Still loading" is logged every minute
- **Sweep: `-sm tensor` always crashed when a `-ts` was set**: with the tuned `-ts 0.532,0.468`, llama.cpp b12977 tried to put 17.2 GB of Qwen4 on one 16 GB GPU and aborted (`cudaMalloc failed: out of memory`, `GGML_ASSERT` in `ggml-backend-meta.cpp`); the same command without `-ts` loads with an even split. Tensor candidates now drop `-ts`
- **Sweep wasted two full loads on FP8 KV for Qwen4**: llama.cpp refuses it ("FP8 cache is not supported for architecture 'qwen4exp'") only after the model has loaded (~3 min each on a SATA SSD), for `-ctk/-ctv` and again for `-ctkd/-ctvd`. f8_e4m3 is skipped for Qwen4, and on other models a KV type that fails although it needs no more memory than the working one is not offered again (draft KV included)
- **Sweep re-tested the user's own values** (`-ub 1024`, `-t 10` in the model command) as candidates and never offered the default they replace (`-ub 512`): dimensions were built from the sweep parameters only, without the command being tuned
- KV memory estimates only knew `q8_0`: every cache type now has its own size (`f8_e4m3`, `q4_0`, `q5_1`..., K and V separately, long aliases included), and the user's own `-ctk/-ctv` is taken into account

### Added
- **Qwen4 (`qwen4exp`) optimization**
  - The per-layer embedding ("engram") table, `per_layer_token_embd`, is excluded from every VRAM calculation: llama.cpp never offloads it. A 34 GB Qwen4 Q4 file is sized as 23 GB of GPU weights, so it fits in VRAM across 2× 16 GB GPUs instead of falling back to CPU offload
  - Tuning Wizard chooses the residency of the table for Qwen4, Gemma 4, DeepSeek 4.1 and Hunyuan V4 Flash when it is above 4 GiB: `-lzm off` (in RAM, faster) when free RAM allows it, `-lzm on` (read from disk on demand) otherwise
  - **Sweep dimension "Per-layer embeddings (-lzm)"**: measures RAM vs disk for the table (the cost depends on the drive: large on SATA, small on NVMe)
  - **Sweep: `-sm tensor` with the vision encoder on the CPU** (`--no-mmproj-offload`) when a `--mmproj` is set. Tensor split divides weights evenly, so the projector on the main GPU is often what makes it miss VRAM. On 2× RTX 5060 Ti, Qwen4 decodes 18% faster with `-sm tensor` than with `-sm layer` in a community measurement, but measured here (same GPUs, MTP 2, 131K q8_0 KV) it was slower (TG 85 vs 103, PP 1313 vs 2315): it depends on the PCIe link, so the sweep measures it; images take a few seconds longer
  - **Sweep dimensions "KV cache type" (`-ctk/-ctv`) and "Draft KV cache type" (`-ctkd/-ctvd`)**: f16 / q8_0 / f8_e4m3 (those the build lists as allowed), K and V together, at the tuned context. The draft dimension only runs while speculative decoding uses a draft context (MTP head, EAGLE3, `-md`), not with n-gram drafting alone. 4/5-bit types are left out: the sweep ranks speed and cannot see their quality cost
  - **Sweep candidates must keep the per-GPU free-VRAM floor**: VRAM is measured after each sweep benchmark, while the server is loaded, and a candidate that leaves a GPU under the floor is rejected (shown as "below the VRAM floor"). After a 2K-token benchmark llama.cpp's CUDA pools have grown past the idle reading of Phase 4.6, so a GPU only counts when the candidate also uses more VRAM than the current best measured the same way (128 MiB tolerance). Before, a candidate that used more memory (f16 KV, `-ub 2048`, a larger MoE cache) could win even if it left a GPU with almost no free VRAM
  - **Sweep dimension "N-gram drafting"** (`--spec-type draft-mtp,ngram-mod`, or `ngram-mod` alone without MTP / draft model), built on the winning depth. It drafts tokens copied from the context and needs no VRAM. Qwen4 on 2× RTX 5060 Ti: rewriting a 6 KB file 117 → ~475 t/s (acceptance 96 %), the wizard benchmark 110 → 111 t/s. The 256-token benchmark answer rarely repeats the prompt, so n-gram drafting is kept when it is not slower. The speculative depth candidates keep it
  - **Sweep uses every resource**: a candidate as fast as the best (within the 2 % noise margin) that frees ≥512 MiB of VRAM without taking any from a GPU wins. On Qwen4, `-ub 512` instead of 1024 runs at the same speed and frees ~0.9 / 0.4 GB. The micro-batch dimension now runs before the KV cache types, so a type that needs more memory can use what it freed
  - **Phase 7 – context after the sweep**: with "Maximize context", when the sweep freed VRAM the context search runs again from the tuned size (not from 4096), limited to the freed VRAM ×0.9 so the free VRAM left by Phase 4.6 is kept, without the Phase 4.5 back-fill, then a final benchmark. An unstable result keeps the sweep's configuration
  - Sweep: MoE cache sizes larger than the experts kept in RAM are skipped (with `-ncmoe 2`, Qwen4 keeps 928 MiB of experts in RAM: 2048 and 4096 MiB measured the same as 1024)
  - MTP speculative decoding starts at depth 2 for Qwen4 (acceptance drops fast beyond it); the sweep still tests 1–5
  - Model summary shows GPU weights, the per-layer embedding size and the file size
- **GGUF tensor table reader** (`core/gguf_reader.py`): reads every shard of split models; detects the PLE table, MTP heads shipped as a separate sidecar (`--spec-type draft-mtp` would abort: the wizard says to add it with `-md`), Hadamard-folded weights and embedded sampling defaults
- **Multi-GPU**: the sweep skips `-sm tensor` for the 46 architectures where llama.cpp refuses it and for Hadamard-folded GGUFs (one full model load saved); Qwen4 supports it
- **Sweep dimension "MoE cache CPU share"** (`--moe-cache-cpu-share` 0.5 / 1.0, llama.cpp v1.0.0+; a community sweep found 0.25/0.5 slower than 0 and 1.0 the fastest), tested after a MoE cache size wins. Sweep dimensions are now rebuilt after each winner, so dependent dimensions run
- `llama-fit-params` receives `-lm`, `-lzm`, `--shard/--ple`, `--moe-cache-cpu-share` and `-nr`
- Parameter database synced with b12977: `--moe-cache-cpu-share`, `--ple/--shard`, `--connect`, `--connect-code`, `--models-memory-margin`, `--allow-unauthenticated-tools`, `--media-allow-private-urls`, `--ui-agent`, `--ui-mcp-proxy-allow-private-urls`, `--tts-lang`, `--tts-voice`; KV type `f8_e4m3`; spec types `draft-dflash2`, `draft-lilicorr`
- Qwen4 single-GPU, multi-GPU and non-thinking examples in `model_file_examples.txt`
- **`docs/llama.cpp-b12977.md`**: releases v0.8.0→v1.1.1, breaking changes, new flags, verified log formats, Qwen4 notes, sync procedure

> 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

## [0.57] - 2026-10-19

Sync with llama.cpp **b11723** (0.7.0-dev). Reference: [`docs/llama.cpp-b11723.md`](docs/llama.cpp-b11723.md).

### Fixed
- **Wrong server port**: llama-server's default port changed from 8080 to **9931** (llama.cpp v0.7.0). Without `--port`, Auto-Open Web UI and all Tuning Wizard benchmarks targeted 8080. The default is now read from the build's `--help` (`llama_cli.default_port`, 8080 for older builds), and the real address from the `listening on http://…` log line
- **Resource Guard RAM detection**: host model buffers are logged as `CPU_Mapped` / `CPU_REPACK`; `buffer_cpu_regex` now matches them
- `--no-webui` is a deprecated alias: the launcher appends `--no-ui` when supported, and migrates `--webui`/`--no-webui` in saved commands
- KV memory-table fallback divided by 4 slots; the probe runs with `-np 1`
- `--host` with several comma-separated addresses (llama.cpp v0.5.0) is handled when building the Web UI URL
- **Tune Model saved probe values**: Phase 1/2 probe settings (`-c 4096`, `-np 1`, `-ctk/-ctv f16`, `--no-warmup`) leaked into the saved configuration when the matching optimization was unchecked. The user's own values are now restored before Phase 3 (`TuningWizard._probe_value_resets`)
- **Tune Model without "Maximize Context" saved `-c 4096`** instead of the user's context. The user's `-c` is now kept; CPU-offload strategies (which test at 4096) grow back to it, and Phase 4.6 uses the real value
- The *Disable Server Warmup* optimization also removes a user's `--warmup`, so the two switches are not saved together
- **Endless context search**: after the binary-search refinement, Phase 4 resumed doubling forever when VRAM telemetry was missing (macOS, no NVML/nvidia-smi) or a larger context failed for a non-VRAM reason. It now stops without telemetry, and resumes at most `MAX_REFINEMENT_RESUMES` (2) times
- **Tune Model "Min VRAM" was not kept on each GPU** with several GPUs: a load was accepted as soon as it did not OOM, the Phase 4 stop check added up the surplus of all GPUs against a hard-coded 600 MB, and Phase 4.6 fixed only the worst GPU and sized the context cut with the KV cost of all GPUs (on two GPUs it freed about half of what was needed). The floor now applies to **each** GPU: a load that leaves any GPU under it is rebalanced through `-ts` like an OOM, every check uses the user's value, and the Phase 4.6 cut divides each GPU's deficit by its `-ts` share
- **Tune Model with `--device` in a custom order** (e.g. `--device CUDA1,CUDA0`): llama.cpp indexes `-ts` and `-mg` by the position in the `--device` list, but the wizard used the CUDA id as the position. The initial split gave the larger share to the wrong GPU, `-mg` pointed at the other GPU, and OOM / VRAM-floor rebalancing moved load *onto* the GPU that was already full. The wizard now maps CUDA ids to `--device` positions (`_device_order`, `_ts_pos`) everywhere it reads or writes `-ts`/`-mg`
- **Commands with a quoted model path (spaces in the path) lost every flag after it** on parse: the closing quote stayed in the suffix and swallowed the following flags. This affected loading `models.txt` and saving the Tune Model result

### Added
- **`core/fit_params.py`**: wrapper for `llama-fit-params` (fitted `-c/-ngl/-ts`, `-fitp` memory estimates, KV cost from two context sizes)
- **Wizard Phase 2 via llama-fit-params**: KV cost per token + fixed state in ~1 s without launching the server (falls back to the server probe); llama.cpp's fit suggestion and KV cost shown in the summary
- **Phase 6 "MoE expert cache" dimension**: `--moe-cache-mib` 512/1024/2048/4096 for MoE models with CPU experts; stops at the first OOM
- **Benchmark dialog**: `-lzm`, `-nkvo`, `--no-host`, `-nopo`, `--repack` fields; `repack` result applied as `-nr`
- **`docs/llama.cpp-b11723.md`**: release history b10903→b11723, breaking changes, full parameter reference, verified log formats, API notes and the procedure for the next sync

### Changed
- `parameters_db.py` synced with build 11723: `--moe-cache-mib`, `--spec-draft-n-ubatch`, `--spec-draft-sampling`, `--spec-ngram-map-k*`, `--spec-ngram-map-k4v*`, `--spec-synth-len/-rates`, new "Draft CPU Affinity" group, `--cors-methods`, `--cors-headers`, `--no-cors-credentials`; port default 9931; "No Web UI" uses `--no-ui`; `-cram` description
- Help documentation updated (port, fit-params probe, MoE cache sweep, alias migration)

> 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

## [0.56] - 2026-10-14

### Fixed
- **Server refused to start after tuning**: the wizard's default `--no-mmap` optimization is rejected by current llama-server builds (`--no-mmap`/`--mmap`/`--mlock` were merged into `-lm/--load-mode`). Now uses `-lm none` or keeps the user's `-lm`
- **Final benchmark always timed out**: log lines are now timestamp-prefixed, so the anchored `eval time` regex never matched. Benchmarks now read the server API `timings` object
- **Removed `-cd 4096` draft optimization**: the flag no longer exists
- **Sweep candidates no longer leak flags** into later tests (losing candidates' keys are restored to the user's original values)
- **Wizard result is now saved**: the final dialog offers *Save to Models File* (default), *Apply to Editor Only* or *Discard*. Previously the result was only put in the editor and lost unless the user pressed Save
- **Editor restored after a failed, cancelled or discarded run** instead of being left with probe values (`-ngl 1`, `-c 4096`...)
- **Stale result from a previous run** (possibly of another model) could be offered again; the snapshot is now reset at the start of every run
- Saved configuration keeps the user's own `-lv` verbosity instead of the wizard's probe value
- **Primary GPU selector with identical GPUs**: GPUs were matched to llama.cpp devices by name, so two identical cards both mapped to the same GPU (the selector showed the same GPU twice and either choice gave the same id). Matching now uses the PCI bus id; the selector shows `GPU n (CUDAn)`, PCI bus, free/used VRAM, and recommends the GPU with the most free VRAM on ties
- **Without pynvml** (nvidia-smi fallback) the analyzer now reads compute capability, PCI bus and display state, and live VRAM telemetry works (it returned nothing before, disabling the wizard's VRAM safety checks)
- **llama-bench "Apply Best" now applies `-lm`** (and `-lzm`, `-dev`, `-ot`, `-nkvo`, `--no-host`, `--no-op-offload`), replacing any `--load-mode` alias; also applies a single tested value that differs from the model's (e.g. `-lm dio` typed in the dialog)

### Added
- **Build introspection** (`core/llama_cli.py`): parses `llama-server --help`/`--version`; migrates obsolete flags on load, warns about unrecognised ones, collapses duplicated aliases, and feeds a "Detected in your llama.cpp build" group to the Commands browser
- **GGUF metadata reader** (`core/gguf_reader.py`): detects MTP layers, MoE experts and draft-model type without launching the server
- **Tuning Wizard Phase 6 – Performance Sweep**: coordinate-descent benchmark of split mode, speculative depth, `-ub`, threads and backend sampling, ranked by TG, PP or balanced
- **llama-bench dialog** (`ui/bench_dialog.py`) with sortable results and "Apply Best to Editor"
- **Benchmark history** (`core/benchmark_history.py`): every result appended to `benchmark_history.jsonl`

### Changed
- `parameters_db.py` rewritten for llama.cpp build 10903 (14 invalid flags removed, new performance groups, corrected defaults)
- Benchmark: 1 warm-up + 3 runs, prompt cache disabled, medians of TG/PP and draft acceptance
- Architecture detection uses GGUF metadata instead of the file name; KV probe forces `-np 1`
- Templates/examples use `-lm none` instead of `--no-mmap`

> 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

## [Unreleased]

### Fixed
- **Multi-GPU "Maximize Context" early stop**: Binary search refinement no longer resets `-ts` to stale baseline on every iteration; carries a running `-ts` value seeded from the failed doubling attempt and persisted across all refinement iterations
- **Doubling loop premature exit**: After binary search refinement, checks system-wide VRAM surplus before stopping; resumes doubling if headroom remains
- **Ping-pong saturation too aggressive**: Replaced instant "saturation" with real midpoint refinement (up to 8 bisection rounds); only declares saturation when gap < 0.005
- **Adaptive `-ts` step size**: Step size now scales with smaller GPU's VRAM fraction, reducing overshoot on asymmetric setups (e.g., 24+8 GB)
- **VRAM Back-Fill for multi_vram**: Added TS Back-Fill pass that fine-tunes `-ts` at final context to squeeze leftover headroom
- **Env vars / llama.cpp dir wiped during tuning**: `RightPanel.populate()` now uses `None` sentinels instead of `""` defaults; wizard snapshots and threads these values through all `populate()` calls
- **Per-GPU VRAM visibility**: Resting VRAM log now shows all GPUs' free VRAM, not just the primary

### Technical Details
- `tuning_wizard.py` — `_run_test_with_ts_balancing`: Added diagnostic logging (TS values, OOM device, per-GPU VRAM on saturation), midpoint refinement with ping-pong count and gap tolerance, adaptive step size based on GPU asymmetry
- `tuning_wizard.py` — `_tune_context_size_adaptive`: Added `running_ts` persistence across binary-search iterations, surplus check after refinement to resume doubling, TS Back-Fill for `multi_vram` strategy
- `right_panel.py` — `populate()`: Changed `env_vars` and `llamacpp_dir` defaults from `""` to `None`; fields only overwritten when explicit value passed
- `main_window.py` — `start_tuning_wizard()`: Captures `_wizard_env_vars` and `_wizard_llamacpp_dir` before wizard starts
- `main_window.py` — `_update_editor_params()` / `_restore_params_from_snapshot()`: Pass snapped values through to `populate()`
- `main_window.py` — `_finish_tuning_wizard()` / `_cancel_tuning_wizard()`: Clean up snapshot attributes
- `main_window.py` — idle-signal VRAM logging: Logs all GPUs' free VRAM on single line

> 🤖 All changes implemented by [pi](https://github.com/earendil-works/pi-coding-agent) with Qwen 3.6 27B UD Q5K XL

## [Unreleased]

### Added
- **Per-model Llama.cpp directory override**: Associate a specific llama.cpp build (CUDA, Vulkan, etc.) with each model via `llamacppdir:` line in `models.txt`
- **Llama.cpp Directory field in Right Panel**: Text input with **Browse...** button and **× clear** button for per-model directory management
- **First-run welcome dialog**: On startup with no models file, offers to create a default template or browse to an existing file
- **Template auto-creation**: Generates a ready-to-edit `models.txt` in Documents folder with real-world examples showcasing all features
- **Missing file detection**: Prompts user to browse to models file if configured path no longer exists
- **Config get/set API**: Added `get_config(key)` and `set_config(key, value)` methods for individual key access

### Fixed
- **Path labels on startup**: "Models File" label now correctly displays the resolved path after template creation
- **PyQt6 ButtonRole**: Fixed `QMessageBox.Role` → `QMessageBox.ButtonRole` for PyQt6 compatibility

### Technical Details
- `model_manager.py`: Added `model_llamacppdirs` dict, `_get_model_llamacppdirs()`, `create_default_template()`, and `DEFAULT_TEMPLATE` constant
- `config_manager.py`: Added `get_config()` and `set_config()` methods
- `right_panel.py`: Added Llama.cpp directory frame with input, browse, and clear buttons; `get_llamacpp_dir()`, `set_llamacpp_dir()`, `_browse_directory()`, `_clear_llamacpp_dir()`; `llamacpp_dir_changed` signal
- `main_window.py`: Added `_handle_startup_models_file()`, `_show_first_run_dialog()`, `_show_missing_file_dialog()`, `_create_and_set_template()`, `_browse_and_set_models_file()`, `_on_llamacpp_dir_changed()`; updated `populate_model_dropdown()` to accept resolved path; updated `load_model()` to use per-model directory

> 🤖 All changes implemented by [pi](https://github.com/earendil-works/pi-coding-agent) with Qwen 3.6 27B

## [Unreleased]

### Fixed
- **Windows path handling**: `shlex.split` now uses non-POSIX mode on Windows to properly preserve backslashes in file paths
- **f-string backslash escaping**: Extracted Windows example paths into dedicated variables, avoiding backslash issues in f-strings (Python < 3.12 limitation)

### Added
- **Chat template file browser**: Added "Browse..." button for chat template file parameter with Jinja/text file filter
- **Flexible file filters**: Refactored `_browse_file` helper to accept custom file type filters

### Changed
- Added `.idea/` to `.gitignore` (PyCharm IDE config)

> 🤖 All changes implemented by [pi](https://github.com/earendil-works/pi-coding-agent) with Qwen 3.6 27B

## [0.1.0] - 2026-04-03

### Added
- macOS Apple Silicon support
- Platform-specific setup instructions in README

### Changed
- Updated README with cross-platform documentation
