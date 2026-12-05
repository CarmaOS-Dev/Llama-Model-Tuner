# Changelog

All notable changes to this project will be documented in this file.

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
