Llamacpp-Model-Launcher

The Llamacpp-Model-Launcher is a desktop application designed to simplify the process of managing and running your language models. It replaces the need for typing lengthy and complex commands into a terminal with an intuitive, point-and-click interface. You can easily manage, edit, delete, duplicate, and run all your language models.

**Supported Platforms:** Windows (NVIDIA CUDA) and macOS (Apple Silicon with Metal).

![alt text](https://github.com/Kaspur2012/Llamacpp-Model-Launcher/blob/main/Main_UI.PNG)

Features
<details>
<summary><strong>✅ Core Functionality & Model Management</strong></summary>


*   Graphical Front-End: A robust and intuitive GUI for managing and launching llama-server.exe instances.

*   One-Click Model Loading: Load and unload models with a single click, eliminating manual command-line work.

*   Centralized Dashboard: Manage all your model configurations from a single, organized interface.

*   Add, Duplicate, Delete: Easily create new configurations from a template, duplicate existing ones to experiment, or delete them safely with a confirmation prompt.

*   Save to File: All changes are saved to your models.txt file, keeping your configurations portable and easy to back up.

*   Reset Changes: Instantly discard any unsaved modifications and revert to the last saved state.

</details>

<details>
<summary><strong>⚙️ Powerful Parameter Editing & Discovery</strong></summary>



*   Interactive Parameter Browser: A built-in, searchable library of Llama.cpp parameters, complete with descriptions and organized into collapsible categories (e.g., Sampling, GPU, Context).
	*   thanks https://x.com/unmortan for the info/code/design inspiration
	*   https://www.reddit.com/r/LocalLLaMA/comments/1opx9k2/comment/nnf2gr9/?context=1

*   One-Click Parameter Addition: Add parameters from the browser to your model with a single click.

*   Live Search & Filtering: Instantly find parameters by name, description, or command-line flag (e.g., --top-k).

*   Dynamic Parameter Editor: The editor automatically provides the right tool for each parameter, including text fields, checkboxes, and dropdown menus.

*   Integrated File Browsers: Convenient "Browse..." buttons for path-based parameters like --model and --mmproj.

*   Smart Duplicate Handling: The app intelligently handles parameters that can be used multiple times (like -ot) by asking for confirmation first.

</details>

<details>
<summary><strong>🖥️ Process Management & User Experience</strong></summary>


*   Responsive, Non-Blocking UI: The application remains fully responsive while models are loading or running.

*   Real-Time Server Output: View the live, scrolling output from the llama-server.exe process directly within the app.

*   Clear Status Indicator: A color-coded status indicator shows the server's state at a glance (Loaded, Unloaded, Loading, or Error).

*   Auto-Open Web UI: Optionally, automatically launch the Llama.cpp web interface in your browser once the server is ready.

*   Unsaved Changes Prompts: Prevents accidental data loss by prompting you to save changes before switching models or exiting.

*   Persistent Path Configuration: Your Llama.cpp directory and models file paths are saved and loaded automatically on startup.

*   Path Validation: The UI gives instant visual feedback if configured paths are invalid.

*   Clean and Modern UI: A dark-themed, user-friendly interface designed for clarity and ease of use.

</details>

<details>
<summary><strong>⚙️ Automated Performance Tuning Wizard - WIP</strong></summary>


*   Intelligent System Analysis: Automatically scans your unique hardware configuration (NVIDIA GPUs, CPU, System RAM) to understand its capabilities.

*   Deep Model Inspection: Performs a quick, minimal load to extract critical metadata directly from your GGUF model, like total layer count, max context, and correct GPU device order.

*   Optimal Offload Strategy: Determines the best way to distribute the model's layers across your GPU(s) and CPU.
    *   Features tailored strategies for Single-GPU, Multi-GPU (VRAM Only), and Multi-GPU with CPU Offload.
    *   Includes specialized logic to handle the unique requirements of both Dense and Mixture of Experts (MoE) architectures.

*   Context Size Maximization: After finding the best offload configuration, it runs an adaptive search to discover the largest possible context size (-c) your system can handle without running out of memory.

*   Final Benchmark & Results: Once all parameters are optimized, it runs a final performance test to measure the average tokens per second, giving you a concrete measure of the final performance.

*   Ready-to-Use Output: The result is a single, optimized command line, benchmarked and ready to be saved for immediate use.

*   All files are under Experimental folder.

</details>

<details>
<summary><strong>⚙️ Tuning Overall Process - WIP</strong></summary>

```mermaid
flowchart TD
    %% --- STYLING ---
    classDef process fill:#2b2b2b,stroke:#fff,stroke-width:2px,color:#fff;
    classDef decision fill:#5e3a00,stroke:#ff9e16,stroke-width:2px,color:#fff;
    classDef success fill:#1b4d1b,stroke:#4caf50,stroke-width:2px,color:#fff;
    classDef failure fill:#4d1b1b,stroke:#ff4c4c,stroke-width:2px,color:#fff;
    classDef logic fill:#0e3a5e,stroke:#4a9eff,stroke-width:2px,color:#fff,stroke-dasharray: 5 5;

    %% --- START ---
    Start([Start Tuning Wizard]):::process --> Phase1
    
    %% --- PHASE 1 & 2: SETUP ---
    subgraph Phase1_2 [Phase 1 & 2: Analysis & Probe]
        direction TB
        Phase1[Extract Metadata]:::process -->|Get Layers & Max Ctx| P2_Probe
        P2_Probe[Probe KV Cache Cost]:::process -->|Test -ngl 1, -c 4096| CalcCost
        CalcCost[Calculate MB per Token]:::logic --> UserUI
        UserUI[/User Selects Strategy & Goal/]:::process
    end

    UserUI --> Phase3_Decision

    %% --- THE CORE ENGINE (REUSABLE) ---
    subgraph TSEngine [The Core: TS Balancing Engine]
        direction TB
        desc_ts[Used by all strategies to run a test]
        RunTest[Run Server & Load Model]:::process
        RunTest --> IsSuccess{Success?}:::decision
        
        IsSuccess -- Yes --> ReturnSuccess([Return Params]):::success
        IsSuccess -- No --> ErrorType{Error Type?}:::decision
        
        ErrorType -- Resource Guard --> ReturnFail([Fail: System RAM Full]):::failure
        ErrorType -- Generic/Timeout --> ReturnFail
        ErrorType -- OOM --> CheckDevice{Failing Device?}:::decision
        
        CheckDevice -->|Primary GPU| ShiftLoadSec[Shift 0.02 Load to Secondary]:::logic
        CheckDevice -->|Secondary GPU| ShiftLoadPri[Shift 0.02 Load to Primary]:::logic
        
        ShiftLoadSec --> CheckPingPong{Ping-Pong detected?}:::decision
        ShiftLoadPri --> CheckPingPong
        
        CheckPingPong -- No --> RunTest
        CheckPingPong -- Yes --> Midpoint[Attempt Midpoint Refinement]:::logic
        Midpoint --> RunTestMid[Run One-Shot Test]:::process
        RunTestMid --> FinalCheck{Success?}:::decision
        FinalCheck -- Yes --> ReturnSuccess
        FinalCheck -- No --> ReturnFail
    end

    %% --- PHASE 3: OFFLOAD STRATEGY ---
    Phase3_Decision{Offload Strategy?}:::decision
    
    %% 3A: Single GPU
    Phase3_Decision -- Single GPU --> StratSingle
    StratSingle[Set -ngl 99, -sm none]:::process --> TSEngine
    
    %% 3B: Multi VRAM
    Phase3_Decision -- Multi VRAM --> StratMultiVRAM
    StratMultiVRAM[Calc 'Primary First' Split]:::logic --> SetSplit[Set -ngl 99, -ts calc]:::process
    SetSplit --> TSEngine
    
    %% 3C: Multi CPU (Dense)
    Phase3_Decision -- Multi CPU (Dense) --> StratDense
    subgraph Strategy_Dense [Strategy: Dense w/ CPU Offload]
        StratDense --> PredictNGL[Predict Optimal NGL based on VRAM]:::logic
        PredictNGL --> TestPred[Test Predicted NGL]:::process
        TestPred --> TSEngine
        
        TSEngine -- Success --> GreedyFill[Greedy Fill: +2 Layers Loop]:::logic
        GreedyFill -->|Until Fail| BestGreedy([Found Max NGL]):::success
        
        TSEngine -- Fail --> Recovery[Recovery: Drop Layers Loop]:::logic
        Recovery -->|Until Stable| Climb[Recovery Climb: +1 Layer]:::logic
        Climb --> BestRec([Found Max NGL]):::success
    end

    %% 3D: Multi CPU (MoE)
    Phase3_Decision -- Multi CPU (MoE) --> StratMoE
    subgraph Strategy_MoE [Strategy: MoE w/ CPU Offload]
        StratMoE --> CoarseSearch[Coarse Search: Test -ncmoe 0, 5, 10...]:::process
        CoarseSearch -->|Fail on GPU X| Crossover[Found Crossover Point]:::logic
        Crossover --> FineTune[Fine Tune Loop]:::process
        FineTune -->|Incr -ncmoe| TSEngine
        TSEngine -->|Success| FoundMoE([Optimal -ncmoe & -ts]):::success
    end

    %% --- PHASE 4: CONTEXT ---
    BestGreedy --> Phase4_Check
    BestRec --> Phase4_Check
    FoundMoE --> Phase4_Check
    ReturnSuccess --> Phase4_Check
    
    subgraph Phase4 [Phase 4: Maximize Context]
        Phase4_Check{Maximize Context?}:::decision
        Phase4_Check -- No --> Phase5
        Phase4_Check -- Yes --> DoubleLoop[Doubling Loop: 4k, 8k, 16k...]:::process
        
        DoubleLoop --> PredictDrop[Predictive Layer Drop]:::logic
        PredictDrop -->|Reduce -ngl / Incr -ncmoe| RunCtxTest
        RunCtxTest --> TSEngine
        
        TSEngine -- Success --> DoubleLoop
        TSEngine -- Fail --> BinSearch[Binary Search Refinement]:::process
        BinSearch --> FinalCtx([Final Context Params]):::success
    end

    %% --- PHASE 5: BENCHMARK ---
    FinalCtx --> Phase5
    Phase5[Phase 5: Benchmark]:::process --> RunBench[Run 3x API Requests]:::process
    RunBench --> CalcTPS[Calculate Avg TPS]:::logic
    CalcTPS --> End([Save & Finish]):::success
```
</details>


## Running the Application

There are three ways to run this application:

<details>
<summary><strong>Method 1: Run from Python Source (macOS)</strong></summary>

1.  **Install llama.cpp** (if not already installed):
    ```bash
    brew install llama.cpp
    ```
2.  **Clone the repo and set up the environment**:
    ```bash
    git clone https://github.com/NeshaLe/Llamacpp-Model-Launcher.git
    cd Llamacpp-Model-Launcher
    python3 -m venv venv
    source venv/bin/activate
    pip install PyQt6 psutil requests
    ```
3.  **Run the app**:
    ```bash
    python run_app.py
    ```
4.  **First-time setup in the UI**:
    *   Set **Llama.cpp Directory** to `/opt/homebrew/bin`
    *   Set **Models File** to a `.txt` file with your model configs (see `model_file_examples.txt` for macOS examples)

**Optional:** Add a shell alias to launch from anywhere:
```bash
echo 'alias llama-launcher='"'"'cd "/path/to/Llamacpp-Model-Launcher" && source venv/bin/activate && python run_app.py'"'"'' >> ~/.zshrc
```
</details>

<details>
<summary><strong>Method 2: Run from Python Source (Windows)</strong></summary>

1.  **Install Dependencies**: The application requires the PyQt6 library. Install it using pip:
    ```bash
    pip install PyQt6 psutil requests pynvml
    ```
2.  **Run the Script**: Save the application code as a Python file (e.g., Llama_Model_Loader.py, parameters_db.py, model_file_examples.txt in the same directory) and run it from your terminal or preferred code editor.
</details>

<details>
<summary><strong>Method 3: Compile to a Standalone Executable (.exe) (Windows)</strong></summary>

I have uploaded the latest exe file but it is highly recommended you build it yourself.

This method packages the application into a single `.exe` file that can be run on any Windows machine without needing Python installed.

1.  **Install PyInstaller**: This module handles the compilation process. Install it using pip:
    ```bash
    pip install pyinstaller
    ```
2.  **Run the Command**: Open a terminal in the directory where you saved the Python script. Run the following command:
    ```bash
    pyinstaller --onefile --windowed --icon=C:\path\to\your\icon.ico your_script_name.py
    ```
    *   `--onefile`: Packages everything into a single executable file.
    *   `--windowed`: Prevents a console window from appearing when you run the app.
    *   `--icon`: (Optional) Sets a custom icon for the executable. You can omit this flag if you don't have an `.ico` file.

After the command completes, you will find your standalone `.exe` file inside a new `dist` folder.
You can create your own model_file.txt from scratch or save the model_file_examples.txt from this repo as a reference for edit/duplication, you can alway delete any unwanted model out from it.
</details>


##   Change Log

*   12/05/2026 - **llama.cpp v1.1.1 (b12977) sync + Qwen4 (v0.58)** — full notes in [docs/llama.cpp-b12977.md](docs/llama.cpp-b12977.md)
    *   **Qwen4-35B-A3B ready** (needs llama.cpp b12977 or newer). Its 10–22 GB per-layer "engram" table never goes to the GPU, so the wizard now sizes VRAM without it: a 34 GB Q4 file needs ~23 GB of VRAM and fits on 2× 16 GB GPUs. It keeps the table in RAM (`-lzm off`, faster) when there is room and reads it from disk (`-lzm on`) otherwise, proposes MTP at depth 2, and tests `-sm tensor` on several GPUs (also with the vision projector on the CPU)
    *   **Performance Sweep fix**: the chosen optimizations (MTP included) were dropped after the first sweep dimension and missing from the saved result. On Qwen4 this cost ~30% generation speed
    *   **New sweep tests**: KV cache type (`-ctk/-ctv`) and draft/MTP KV cache type (`-ctkd/-ctvd`), f16 / q8_0 / f8_e4m3; engram table in RAM vs disk (`-lzm`). Candidates that leave a GPU under your free-VRAM floor are rejected
    *   **N-gram drafting in the sweep** (`--spec-type draft-mtp,ngram-mod`): no VRAM, and on Qwen4 rewriting a file goes from 117 to ~475 t/s. Kept when it is not slower
    *   **Every resource used**: a sweep candidate as fast as the best that frees ≥512 MiB of VRAM wins (Qwen4: `-ub 512` frees ~0.9 / 0.4 GB at the same speed), `-ub` is tested before the KV types so they can use that memory, and with "Maximize context" the new **Phase 7** grows the context again with the VRAM the sweep freed
    *   `-sm tensor` no longer crashes with a `-ts` set; f8_e4m3 KV is skipped for Qwen4 (llama.cpp refuses it after a full load)
    *   **One 16 GB GPU**: the MoE sweep now also tests `--moe-cache-cpu-share` after picking the expert cache size, and skips cache sizes larger than the experts kept in RAM
    *   `-dt/--defrag-thold` is dropped automatically (llama.cpp v1.0.0 deleted it and refused to start)
    *   **Resource Guard** no longer counts buffers twice while a model loads, nor lazily read tables as RAM
    *   **Slow drives no longer fool the Tuning Wizard**: a model that took minutes to load from a SATA SSD or HDD timed out and was read as "does not fit", so GPU layers were dropped. Loads are now watched for disk/CPU activity (up to 30 min) and each test's timeout starts after the model has loaded
    *   `-sm tensor` is skipped in the sweep for architectures that do not support it
    *   KV estimates for every cache type, including the new **FP8 `f8_e4m3`**
    *   Fixed llama.cpp's fit suggestion for long-context models (`-c 0` changed meaning in v1.1.1)
    *   11 new options in the parameter browser (`--moe-cache-cpu-share`, `--ple/--shard`, `--connect`, `--ui-agent`, `--tts-voice`...)
    *   MTP heads shipped as a separate file are detected; the wizard tells you to add them with `-md`

    > 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

*   10/19/2026 - **llama.cpp b11723 sync (v0.57)** — full notes in [docs/llama.cpp-b11723.md](docs/llama.cpp-b11723.md)
    *   **llama-server now listens on port 9931 by default** (8080 before llama.cpp v0.7.0). Models without `--port` opened the Web UI on the wrong port and every Tuning Wizard benchmark failed. The launcher now reads the default from your build and the real address from the server log
    *   **Resource Guard counts RAM again** — host buffers are now logged as `CPU_Mapped` / `CPU_REPACK`, which the old pattern did not match
    *   `--no-webui` is a deprecated alias: the launcher appends `--no-ui` (older builds keep `--no-webui`) and migrates saved commands
    *   **Instant KV probe with `llama-fit-params`** — the wizard's Phase 2 no longer loads the model into a server (≈1 s instead of a full load) and the summary shows llama.cpp's own fit suggestion (`-c`/`-ngl`/`-ts`). Falls back to the old probe on builds without the tool
    *   **MoE expert cache in the Performance Sweep** — for MoE models with experts in RAM (`-cmoe`/`-ncmoe`), tests `--moe-cache-mib` 512–4096 (up to ~2x faster generation), stopping at the first out-of-memory
    *   **Benchmark dialog**: new fields `-lzm`, `-nkvo`, `--no-host`, `-nopo`, `--repack`; *Apply Best* maps `repack` to `-nr`
    *   **Parameter database for build 11723** — 25 new flags: `--moe-cache-mib`, `--spec-draft-n-ubatch`, `--spec-draft-sampling`, `--spec-ngram-map-k*`/`-k4v*`, `--spec-synth-*`, draft CPU affinity group, `--cors-methods/-headers/-credentials`
    *   New `docs/` reference with every llama-server parameter, verified log formats, API notes and the exact steps to repeat the sync
    *   **Tune Model saves exactly the winning configuration** — probe values (`-c 4096`, `-np 1`, f16 KV, `--no-warmup`) no longer leak into the saved command when you uncheck an optimization; without *Maximize Context* your own `-c` is kept (it was saved as 4096)
    *   Fixed an endless Phase 4 context search when VRAM telemetry is unavailable (e.g. macOS)
    *   Fixed model paths with spaces: every flag after a quoted path was lost when loading/saving a command

    > 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

*   10/14/2026 - **llama.cpp b10903 sync + performance testing tools (v0.56)**
    *   **Critical fixes for current llama.cpp builds**
        *   The Tuning Wizard proposed `--no-mmap` by default — recent llama-server builds **refuse to start** with it (`--no-mmap`/`--mmap`/`--mlock` were merged into `-lm/--load-mode`). Now proposes `-lm none`, or keeps your own `-lm` (e.g. `dio`)
        *   The final benchmark never collected a speed value: log lines now start with a timestamp, so the old `^eval time` regex never matched and the benchmark always timed out. Speed is now read from the exact `timings` object returned by the server API
        *   The draft-model optimization `-cd 4096` no longer exists (server refused to start); removed
    *   **Automatic compatibility with your llama.cpp build** — the launcher reads `llama-server --help` from your llama.cpp folder:
        *   Obsolete flags are migrated on load (`--no-mmap` → `-lm none`, `--mlock` → `-lm mlock`, `--draft` → `--spec-draft-n-max`, `--draft-min` → `--spec-draft-n-min`, `--context-shift disabled` → `--no-context-shift`, ...) and the editor is updated so you can Save the fixed command
        *   Warning for any flag your build does not recognise; duplicated aliases (`-sm` + `--split-mode`) are collapsed
        *   The Commands browser shows a **"Detected in your llama.cpp build"** group with every flag the built-in database does not know yet, so future llama.cpp features appear without updating the launcher
    *   **Parameter database rewritten for build 10903** — 14 invalid flags removed, new groups for the performance features: `-sm tensor`, `-fit`/`-fitt`/`-fitc`, `-ngl auto|all`, `-ncffn`, `--no-host`, `-lm`/`-lzm`, `--spec-type` (MTP, draft, EAGLE3, DFlash, n-gram), `-bs` backend sampling, `-cram`/`-ctxcp`/`-cms` prompt cache & checkpoints, `-rea`/`--reasoning-effort`, `-mmdev`, `--image-max-tokens`, router mode, agent tools/MCP, and corrected defaults
    *   **Tuning Wizard Phase 6 — Performance Sweep**: after offload and context are found, benchmarks `-sm layer` vs `tensor`, MTP/draft depth (`--spec-draft-n-max`), micro-batch `-ub`, CPU threads (with CPU offload) and backend sampling, keeping the fastest by your chosen metric (generation, prompt processing or balanced). Out-of-memory candidates are skipped safely
    *   **Better measurements** — 1 warm-up + 3 runs with prompt cache disabled, median of generation (TG) and prompt processing (PP) t/s plus draft acceptance rate. Every result is appended to `benchmark_history.jsonl`
    *   **MTP detection from GGUF metadata** — a tiny GGUF header reader detects Multi-Token-Prediction layers (`--spec-type draft-mtp` crashes the server on models without them), MoE experts and the right `--spec-type` for draft models (DFlash, EAGLE3, MTP assistant). Model architecture no longer guessed from the file name
    *   **New Benchmark button (llama-bench)** — sweep dialog pre-filled from the selected model: comma lists/ranges for `-sm`, `-ub`, `-fa`, `-ctk/-ctv`, `-t`, `-ncmoe`, `-d` (context depth)... with a sortable pp/tg table and **Apply Best to Editor**
    *   **Tune Model saves the best configuration** — the final dialog offers *Save to Models File* (default), *Apply to Editor Only* or *Discard*; failed/cancelled/discarded runs restore the original configuration instead of leaving probe values (`-ngl 1`, `-c 4096`) in the editor, and a previous run's result can no longer be offered again
    *   **Primary GPU selector fixed for identical GPUs** — shows `GPU 0 (CUDA0)` / `GPU 1 (CUDA1)` with PCI bus and free VRAM; GPUs are matched to llama.cpp devices by PCI bus instead of name (two identical cards used to collapse into one). Live VRAM telemetry now also works without pynvml
    *   **Benchmark "Apply Best" saves the best `-lm`** (plus `-lzm`, `-dev`, `-ot`, `-nkvo`, `--no-host`); note that `-lm` mostly changes loading time, so its t/s differences are usually noise
    *   Tuning Assistant panel is now scrollable; KV probe uses `-np 1` (llama-server now defaults to automatic slots)

    > 🤖 All changes implemented by Claude Code (Claude Opus 5.5)

*   08/18/2026 -
    *   **Critical fix: deleting a profile wiped the env vars of other profiles** — after deleting any profile, most of the *other* profiles lost their environment variables and had to be re-added/saved manually.
        *   Root cause: `delete_model()` kept a `found` flag true for the rest of the file and skipped **every** `env:`/`llamacppdir:` line appearing after the deleted profile — including the ones belonging to unrelated profiles below it
        *   Fix: delete only the target model's own block (name line + command line + the env/dir lines immediately following that command); nothing else in the file is touched
    *   **NInfer: Image Max Tokens parameter** — the NInfer parameter editor gained a **Vision Parameters** section with `--image-max-tokens`. Once you upgrade to a NInfer build that supports the flag (0.6.2), set it to cap vision tokens per image so large screenshots are downscaled server-side (like llama.cpp) instead of tripping the attention-pairs budget with a 413. Recommended: 1024. The current 0.6.1 binary rejects the flag, so don't add it until the new binary is in place
    *   Release EXE is `run_app_v055.exe` (versioned name so the running `run_app.exe` could keep working during the upgrade)

    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.8 27B Q5 K XL

*   08/16/2026 -
    *   **Critical fix: per-model Environment Variables lost on save** — typed an env var (e.g. `MTMD_BACKEND_DEVICE=cuda1`), saved, exited, and it was gone on reopen. Affected every profile.
        *   Root cause: `save_model()` located the write position for the `env:` line with `lines.index(new_command)`, which finds the *first* matching command in the file. Whenever two profiles shared an identical command (what happens after **Duplicate** + rename), the env line was written into the *other* profile's block and yours never received it.
        *   Fix: use the index of the model block that was actually found instead of re-searching the file
    *   **Environment variables now work on all platforms** — previously injected via raw `set KEY=value` lines in a temp `.bat` file (Windows-only, and unsanitized user text = command-injection risk). Now applied via `QProcessEnvironment` on both platforms, with a validator that rejects lines whose key is not a valid env variable identifier
    *   **Tuning Wizard benchmarks the right server** — the wizard's API requests were hardcoded to `127.0.0.1:8080`; now reads the model's actual `--host`/`--port` from its command
    *   **More robust parameter row reading** — `get_parameters()` no longer assumes the input widget is at layout index 0; input widgets are tagged with an `is_param_input` property instead

    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.8 27B Q5 K XL

*   07/28/2026 -
    *   **NInfer inference engine support** — full integration of `ninfer-serve.exe` alongside Llama.cpp models
        *   Dual-engine support: recognizes both `llama-server.exe` and `ninfer-serve.exe` as valid executables
        *   Positional model path for NInfer (no `-m` flag) — correctly handled in parse/build round-trips
        *   Dedicated NInfer parameter set (5 groups: File Paths, Server, Context & Memory, Threading & GPU, Logging)
        *   Parameter browser auto-switches between Llama.cpp and NInfer parameter sets per model
        *   Tuning Wizard blocked for NInfer models with informative message
        *   `--no-webui` auto-append excluded for NInfer (Llama.cpp-only flag)
        *   Browse button for NInfer model paths with `.ninfer` file filter
        *   Default template includes NInfer example entry
    *   **Bug fixes**
        *   `-m` flag leaking into NInfer commands — fixed `get_parameters()` to use stored original key
        *   `UnboundLocalError` on model switch — moved `import os` to top of `_is_file_path()`
        *   `--no-webui` appended to NInfer commands — now checks engine type before modifying
        *   `delete_model` now properly removes associated `env:` and `llamacppdir:` lines

    *   **NInfer engine references**: https://github.com/Don-Chad/ninfer-3090 · https://github.com/Neroued/ninfer

    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.6 27B

*   07/18/2026 -
    *   **Auto Browse buttons for path parameters** — parameters with file or directory paths now automatically get a **Browse...** button
        *   Detects Windows paths (`D:\path\to\file`), Unix paths (`/usr/local/bin`), and relative paths with known extensions
        *   Context-aware file filters (GGUF, JSON, TXT, YAML, etc.) based on file extension
        *   Non-path parameters remain clean — no unnecessary buttons
    *   **Configurable safe resource overhead in Tuning Assistant** — safety margins are now user-adjustable instead of hardcoded
        *   New **Min VRAM (MB)** input (default: `600`) — minimum VRAM kept free during tuning
        *   New **Min RAM (MB)** input (default: `1024`) — minimum RAM kept free during tuning
        *   Inputs toggle on/off with the **"Ensure Safe Resource Overhead"** checkbox under *Additional Optimization*
        *   Allows power users to tighten or relax safety floors based on their system

    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.6 27B

*   07/14/2026 -
    *   **Per-model Llama.cpp directory override** — associate a specific llama.cpp build (CUDA, Vulkan, etc.) with each model, so switching models automatically uses the right build without manual directory changes
        *   New `llamacppdir:` line in `models.txt` (same pattern as `env:`)
        *   New "Llama.cpp Directory" field in the Right Panel with **Browse...** and **× clear** buttons
        *   Falls back to global directory from `config.ini` if not set per-model
        *   Carried over on duplicate, cleared on new model
    *   **First-run welcome dialog** — on startup with no models file configured, the app offers:
        *   **[Create Template]** — auto-creates a ready-to-edit `models.txt` in your Documents folder with real-world examples (including `llamacppdir:` and `env:` usage)
        *   **[Browse...]** — pick your own existing models file
        *   If template already exists: offers **Open Existing** / **Overwrite** / **Browse**
    *   **Missing file detection** — if the configured models file is deleted/moved, the app prompts to browse to it on startup
    *   **Config API improvements** — added `get_config()` and `set_config()` methods for individual key access
    *   **Path labels update on startup** — "Models File" label now correctly reflects the resolved path after template creation
    
    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.6 27B

*   07/11/2026 -
    *   **Added optional Environment Variables field** — discovered I can load the 27B model on my 3090 and offload mmproj to my 2070 instead of CPU for some boost reading image. optional.
    
    > 🤖 Created/pushed with pi + Qwen 3.6 27B UD Q5K XL

*   07/07/2026 -
    *   **llama.cpp b9870 compatibility — Tuning Wizard log parsing fix**:
        *   **Root cause**: llama.cpp build 9870 hides critical model metadata (layer count, context length, GPU info, KV cache stats) at default verbosity (`-lv 3`). Trace verbosity (`-lv 4`) is now required.
        *   **`tuning_wizard.py`**: Added `-lv 4` flag to Phase 1 (metadata extraction) and Phase 2 (KV cache probe) parameter sets.
        *   **`main_window.py` — `cuda_device_regex` rewrite**: Old format `Device 0: NVIDIA GeForce RTX 3090,` → New format `CUDA0   : NVIDIA GeForce RTX 3090 (24575 MiB, ...)`. Regex updated with backward compatibility for older builds.
        *   **`main_window.py` — New `kv_memory_table_regex`**: The old `llama_kv_cache: size = X MiB (Y cells)` line was removed in b9870. Added fallback parser for the new `| memory breakdown [MiB] |` table, extracting context (KV cache) MiB per GPU. MB/token derived from `context_mib / (n_ctx_slot × n_slots)`.
        *   **`main_window.py` — `n_expert` regex fix**: Adjusted `\s+` → `\s*` to handle extra whitespace in `print_info: n_expert              = 32`.
        *   **`main_window.py` — GPU parsing loop**: Updated to handle both old (2 capture groups) and new (3 capture groups) CUDA device regex formats.
        *   **`main_window.py` — KV cache `handle_stdout`**: New section "1b" parses memory table rows as fallback when old-format KV line is absent.
        *   **`command_builder.py`**: Custom `_parse_args()` replaces `shlex.split()` to avoid backslash mangling on Windows (preserves paths and JSON values).
    *   **Windows path handling fix**: `shlex.split` now uses non-POSIX mode on Windows to properly preserve backslashes in file paths
    *   **f-string backslash fix**: Extracted Windows example paths into dedicated variables (avoids backslash escaping issues in f-strings on Python < 3.12)
    *   **Chat template file browser**: Added "Browse..." button for `--chat-template-file` parameter with Jinja/text file filter
    *   **Refactored `_browse_file`**: Now accepts custom file type filters for flexible reuse
    *   **Added `.idea/` to `.gitignore`** (PyCharm IDE config)
    *   **Initialized `CHANGELOG.md`**
    
    > 🤖 All changes implemented by [pi](https://pi.dev) with Qwen 3.6 27B

*   04/03/2026 - 
    * ## Merged PR from NeshaLe for Add macOS Apple Silicon support, summary below, Thank You NeshaLe: 

		* Adds full macOS Apple Silicon support while keeping all Windows code paths untouched.

		* **Cross-platform process lifecycle**: Direct QProcess launch on macOS (no .bat files), SIGKILL for unload
		* **Apple Silicon GPU detection**: Detects Metal GPU via sysctl, reports unified memory as VRAM
		* **Cross-platform command building**: POSIX shlex parsing and `shlex.join()` on macOS
		* **Platform utilities module**: Centralized `IS_WINDOWS`/`IS_MACOS` checks, `get_executable_name()`, `kill_process_tree()`
		* **Model file parsing**: Accepts both `llama-server` and `llama-server.exe`
		* **Tuning wizard**: Skips CUDA device pinning on macOS, Metal OOM detection
		* **Help docs**: Updated with Apple Silicon guidance (unified memory, mmap, setup instructions)
		* **QoL fixes**: Button state fix for macOS, font fix (Menlo), SyntaxWarning fix, `config.ini.example` with auto-copy on first launch

	## Tested on
	* Apple M4 Max, 128GB unified memory
	* llama.cpp installed via Homebrew (`brew install llama.cpp`)
	* Qwen3.5-27B and Qwen3.5-35B models with 262K context
	* Load, unload, vision (--mmproj), and web UI all working
	
	> As you mentioned in your Reddit post: "if you clone the repository and throw it in Gemini or similar sota, you can easily get it to work with Mac" — that's exactly what we did here. Great app, thanks for building it!
	
	🤖 Generated with [Claude Code](https://claude.com/claude-code)


*   01/01/2026 - 
    *  Due to recent changes to llamacpp, the following parameters are added as default: 
		*  -np 1(this refer to concurrent parallelism, before it was default 1 now 4 which seem to require more vram/ram, turn this off if you require multiple concurrent chats)
		*  -fit off(this is a new feature that auto configure llm, seem not quite as good as manual tuning atm)
		*  -cd 4096(draft context, used to be 4096, now 0 which is the model max context which takes more vram, only required if draft model is present)
		*  refer to https://github.com/ggml-org/llama.cpp/issues/18258 to why thee changes are made
*   12/21/2025 - 
    *  llamacpp build b7410 introduced -fit parameter. This default to be on and have noticed it cause major slowdown/OOM on previous working models. If you must use later llamacpp builds, add -fit off if you run into these issues. I will update this as needed. check https://github.com/ggml-org/llama.cpp/issues/18258 for further progress.
*   12/18/2025 - 
    *   Attempts to remove unnecessary test runs.
	*	Added stability test to pahe 4.6 for more acurate reading
*   12/13/2025 - 
    *   prediction on amount of layers to offload tp ram is a bit smarter as well as predicting ctx cost.
*   12/10/2025 - 
    *   Safety Guard is only enable if Ensure Safe Overhead is checked in tuning assistant. Ensure Safe Overhead is checked by default, if unchecked on model that > RAM+VRAM, prepare for disk paging...
	*	updated help documentation
*   12/05/2025 - 
    *   Moved diagnostic log to the main tuning window
	*	fixed browse button
	*	qwen3 vision dense model can only have draft or vision, not both, popup added for user to choose if they added both.
*   12/03/2025 - 
    *   Added new option to Tuning Assistant window:
		*	Ensure Safe System Overhead:
			*	checked by default
			*	will check on best configuration found whether system reources(VRAM or RAM) are dangerously close to limit, if so will reduced desired/best context down accordingly
			*	ensure there are at least 600MB of vram or 1GB of RAM avai
			*	added this feature because the current tuning process will squeeze every last drop of your gpu vram and sometime it will OOM if you pass a very long input context or interact with model for a long time.
*   12/01/2025 - 
    *   significant changes to offload to cpu strategy, minor changes to the other 2 strategies
    *   user has option to enter desired context in Tuning Assistant window, whether it will me met is another question. Auto is set to max or achievable context.
*   11/20/2025 - 
    *   added --mmproj parameter popup for qwen3 VL model during the initial starting of tuning
    *   minor refactoring, trying to make main_window.py smaller
    *   minor bug fix to command window not trigger dirty flag
*   11/18/2025 - 
    *   Add recommendation for tuning strategy
    *   A way to cancel the tuning process
*   11/17/2025 - 
    *   New ui for Tuning Model, display system and model info alongside of Tuning Configuration and recommended parameters
    *   Tuning process now auto adjust context value alongside with tensor split and layer offload.
    *   User has a choice to offload stragety(Single gpu only, multi gpu(vram only), or multi-gpu + cpu offload)
    *   User also has option to maximize context size after offload. Which if you have left over vram, it will fill them with context up to max context. This option will work with single and multi gpu.   	*      I'm currently testing multi-gpu+cpu offload but there some issues..


##   Limitations and Scope
<details>
<summary><strong>🖥️ Known Limitations and Scope</strong></summary>

The Llama.cpp Model Launcher is a powerful tool designed to automate and simplify the process of finding optimal settings for your models. However, like any software, it has boundaries and design considerations. Please review these known limitations to understand the wizard's current behavior and whether it's the right fit for your specific hardware and goals.

#### **1. Understanding the "CPU Offload" Strategies**

This is the most important nuance in the wizard's current logic. You might select a "with CPU Offload" strategy with the goal of maximizing your context window by using system RAM, even at the cost of speed.

However, the wizard's primary goal is **always to maximize performance (tokens/second) first.**

Here’s how it works:
1.  The wizard first finds the absolute maximum number of model layers (`-ngl`) that can fit into your GPU VRAM while remaining stable.
2.  It then takes that configuration and finds the largest context size (`-c`) that can fit within that **VRAM-only limit.**

**What this means for you:** If your model and a basic context window can fit entirely into your GPU's VRAM, the wizard **will not** intentionally offload layers to the CPU to enable an even larger context size. It prioritizes the speed gain from keeping everything in VRAM.

*   **Example:** You have a 30B model and a GPU with enough VRAM to hold all of its layers. You select the "Multi-GPU with CPU Offload" strategy, hoping to get a 128k context. The wizard will instead determine that a full GPU offload is possible and will find the maximum context that fits in VRAM (e.g., 32k), ignoring the CPU offload part of your request because it wasn't needed for the initial load.

This is a deliberate design choice to favor speed, but we recognize that some users prioritize context length above all else. Future versions may include a dedicated "Context First" tuning mode.

#### **2. Platform Support**

*   **Windows + NVIDIA**: Full support with CUDA GPU detection, `.bat` process execution, and `taskkill` process management.
*   **macOS Apple Silicon**: Full support with Metal GPU detection, unified memory reporting, and direct process management. Tested on M4 Max with 128GB unified memory.
*   **macOS Intel / Linux**: Not tested. The app may work but GPU detection will be limited.

#### **3. GPU Support**

*   **Windows**: NVIDIA GPUs only (via `pynvml` / `nvidia-smi`). AMD and Intel GPUs are not supported.
*   **macOS**: Apple Silicon Metal GPU with unified memory. The app reports system RAM as GPU memory since they share the same pool. Multi-GPU strategies do not apply — Apple Silicon has a single GPU.

#### **4. Hardware Testing Scope**

*   **Primary Testbed:** The majority of testing was performed on a system with a **dual NVIDIA GPU setup**.
*   **Single GPU:** The "Single GPU" strategies are considered stable and are expected to work reliably.
*   **3+ GPUs:** Configurations with three or more GPUs have not been tested and may produce unexpected results with the tensor split (`-ts`) logic.

#### **5. Limited Testing on Very Large Models (>70B)**

The development and testing system is equipped with **32 GB of DDR4 RAM**. This is sufficient for tuning models up to the 70B class, which often require partial CPU offloading. However, extremely large models (>100B) that would be almost entirely reliant on system RAM have not been thoroughly validated. The wizard's dynamic timeouts and memory calculations may not be perfectly calibrated for the performance characteristics of these huge models.
Some large models technically will able to run if manually configured which the wizard will fail on auto tune due to the back of system resources.
Currently the wizard does not take into consideration of hard disk paging as an option to load model so if the wizard find itself running out of RAM, it will abort the tuning.
Current safety guard is 1GB RAM and 0.6 VRAM. Abort/Stop if < 1GB RAM, shave context if < 0.6GB VRAM

#### **6. Agressive context tuning **

Currently the context tuning is super aggressive, it will squeeze all your vram for the most context. The app is sending a ~2k token for stability test so if you and sending very large context to the llm, you WILL see it running out of memory. In this case you need to either manually lower the context to compensate for this or use your own stability long prompt(located in the parameters_db.py -> BENCHMARK_PROMPT, just use your super lomg prompt here so the model can adjust tuning context properly to your long prompt).
Updated- Added overhead feature in tunung assistant ui



</details>

  

