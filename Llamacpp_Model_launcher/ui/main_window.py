# ui/main_window.py

import os
import shlex
import subprocess
import tempfile
import webbrowser
import re
from PyQt6.QtWidgets import (QWidget, QHBoxLayout, QSplitter, QFileDialog,
                             QMessageBox, QCheckBox, QComboBox, QLineEdit, QApplication)
from PyQt6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, QObject, QThread, pyqtSignal

from Llamacpp_Model_launcher.core import (
    ServerStatus,
    ConfigManager,
    ModelManager,
    CommandBuilder,
    Parameter
)
from Llamacpp_Model_launcher.core.platform_utils import IS_WINDOWS, IS_MACOS, get_executable_name, get_default_model_path_example, kill_process_tree, is_ninfer_command, is_ninfer_params
from Llamacpp_Model_launcher.core.workers import ApiRequestWorker, StabilityRequestWorker
from Llamacpp_Model_launcher.core import llama_cli, benchmark_history, load_watchdog

from Llamacpp_Model_launcher.system_analyzer import SystemAnalyzer, normalize_pci_bus_id
from Llamacpp_Model_launcher.tuning_wizard import TuningWizard

from .left_panel import LeftPanel
from .right_panel import RightPanel


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.process = None
        self.config_file = 'config.ini'
        self.llamacpp_dir = ''
        self.models_file = ''
        self.temp_batch_file = ''
        self.is_editing_new_model = False
        self.is_dirty = False
        self.previous_model_index = -1
        self.current_model_env_vars = ""  # env vars for the currently selected model
        self.current_model_llamacppdir = ""  # per-model llamacpp directory override

        self.config_manager = ConfigManager(self.config_file)
        self.model_manager = ModelManager(self.models_file)
        self.command_builder = CommandBuilder()

        self.analysis_results = None
        self.wizard_generator = None
        self.wizard_timer = QTimer(self)
        self.wizard_is_benchmarking = False
        self.output_buffer = ""
        self.output_update_timer = QTimer(self)
        self.wizard_current_timeout = 300000

        # Load phase of a wizard step: the step timeout starts only once the model is loaded; until
        # then a progress watchdog decides whether the (silent) load is still alive.
        self.load_watchdog_timer = QTimer(self)
        self.load_watchdog_timer.setInterval(load_watchdog.POLL_INTERVAL_MS)
        self._load_watchdog = None
        self._activity_probe = None
        self._wizard_step_timeout_ms = None
        self._wizard_output_count = 0

        # Track KV cache entries for the current run
        self.captured_kv_entries = []
        self.kv_probe_stopped = False

        # Track Resource Usage for Resource Guard
        self.detected_cpu_usage_mib = 0.0
        self.detected_gpu_usage_mib = {}

        # REGEX DEFINITIONS
        # Recent builds prefix every log line with a timestamp and "slot print_timing: ... |",
        # so the line can no longer be anchored at its start. "prompt eval time" must not match.
        self.tps_regex = re.compile(
            r"(?<!prompt )\beval time\s*=\s*[\d.]+\s*ms\s*/\s*\d+\s*tokens\s*\([\s\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second\)"
        )
        self.idle_regex = re.compile(r"all slots are idle", re.IGNORECASE)
        # "print_info: n_layer               = 40". With -fit on (llama-server's default) the fit pass logs
        # "id=0, n_layer= 0, ..." and "ngl_per_device[1].n_layer=42" first: require whitespace before '='.
        self.layer_count_regex = re.compile(r"(?<![.\w])n_layer\s+=\s*(\d+)", re.IGNORECASE)
        self.context_length_regex = re.compile(r"[a-zA-Z0-9_.-]+\.context_length\s+u32\s+=\s+(\d+)", re.IGNORECASE)

        # Capture KV Cache stats (old format)
        self.kv_cache_regex = re.compile(r"llama_kv_cache:\s+size\s+=\s+([\d.]+)\s+MiB\s+\(\s*(\d+)\s+cells")
        # Capture KV Cache from new memory breakdown table (llama.cpp b9870+)
        # Format: |   - CUDA0 (RTX 3090)       | 24575 = 23300 + ( 1139 =   586 +       0 +     552) +         135 |
        # Groups: device_id, context_mib, compute_mib
        self.kv_memory_table_regex = re.compile(r"\|\s*-\s*(CUDA\d+)\s*\([^)]+\)\s+\|\s*[\d.]+\s*=\s*[\d.]+\s*\+\s*\([^)]*\+\s+([\d.]+)\s*\+\s+([\d.]+)\)\s*\+")

        # Capture Model Load Buffers (Resource Guard)
        # b11723 logs host buffers as "CPU_Mapped" (mmap) or "CPU_REPACK" (repacked weights); older builds "CPU".
        self.buffer_cpu_regex = re.compile(r"load_tensors:\s+CPU(?:_Mapped|_REPACK)?\s+model buffer size\s+=\s+([\d.]+)\s+MiB",
                                           re.IGNORECASE)
        self.buffer_cuda_regex = re.compile(r"load_tensors:\s+CUDA(\d+) model buffer size\s+=\s+([\d.]+)\s+MiB",
                                            re.IGNORECASE)
        # Printed after every KV / recurrent-state allocation ("sched_reserve:  CUDA0 compute buffer size = ...")
        self.compute_buffer_regex = re.compile(r"compute buffer size\s*=")
        # llama.cpp v1.1+: "add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled"
        self.lazy_tensor_regex = re.compile(r"tensor\s+\S+\s+\(size\s*=\s*(\d+)\s+MiB\)\s+lazy read enabled")

        self.cuda_oom_regex_alloc = re.compile(
            r"allocating\s+([\d.]+)\s+MiB\s+on\s+device\s+(\d+):\s+cudaMalloc\s+failed:\s+out\s+of\s+memory",
            re.IGNORECASE
        )
        self.cuda_oom_regex_generic = re.compile(r"CUDA error: out of memory\s+current device: (\d+)", re.IGNORECASE)
        self.cuda_oom_regex_resource = re.compile(
            r"CUDA error:\s+the\s+resource\s+allocation\s+failed\s+current\s+device:\s+(\d+)",
            re.IGNORECASE
        )
        self.cuda_oom_regex_ggml = re.compile(
            r"ggml-cuda\.cu:\d+:\s+CUDA\s+error.*out\s+of\s+memory.*current\s+device:\s+(\d+)",
            re.IGNORECASE | re.DOTALL
        )
        # Match new format: "CUDA0   : NVIDIA GeForce RTX 3090 (24575 MiB, ..."
        # Requires the CUDA prefix and stays on one line, so metadata lines ("kv   6: ...") can't
        # be mistaken for devices.
        self.cuda_device_regex = re.compile(r"(CUDA)(\d+)\s*:\s+([^,(\n]+?)\s*\(", re.IGNORECASE)
        # "using device CUDA0 (NVIDIA GeForce RTX 5060 Ti) (0000:01:00.0) - 15172 MiB free"
        self.cuda_pci_regex = re.compile(r"using device CUDA(\d+) \(([^)\n]*)\) \(([0-9A-Fa-f]+:[0-9A-Fa-f]+:[0-9A-Fa-f.]+)\)")
        self.metal_oom_regex = re.compile(r"ggml_metal.*error|Metal.*allocation.*fail|newBufferWithLength.*failed", re.IGNORECASE)
        self.soft_failure_regex = re.compile(r"eval time\s*=\s*0\.00\s*ms\s*/\s*1\s*tokens", re.IGNORECASE)
        # "llama_server: listening on http://127.0.0.1:9931" - the address the server really bound to
        self.listening_regex = re.compile(r"listening on https?://(\[[^\]]+\]|[^\s:/]+):(\d+)")
        self.server_listen_address = None

        self.wizard_found_layers = None
        self.wizard_found_context = None
        self.wizard_error_details = None
        self.wizard_found_expert_count = False
        self.wizard_found_qwen3vl = False
        self.wizard_found_gpus = []
        self.wizard_found_expert_count = False
        self.wizard_found_qwen3vl = False
        self.wizard_tps_results = []
        self.benchmark_timeout_timer = None
        self.wizard = None
        self.wizard_current_is_viability_check = False
        self.wizard_awaiting_idle_signal = False
        self.wizard_idle_signal_received = False
        self.wizard_saw_soft_failure_artifact = False
        self.wizard_last_loaded_vram = None
        self.wizard_last_loaded_ram_free = None
        self.best_params_snapshot = ""

        self._init_ui()
        self._connect_signals()

        self.load_config()
        resolved_models_file = self._handle_startup_models_file()
        if resolved_models_file:
            self.models_file = resolved_models_file
        self.populate_model_dropdown(resolved_models_file)
        if resolved_models_file:
            self.update_path_labels()

    def _init_ui(self):
        self.setWindowTitle('Llama.cpp Model Launcher')
        self.setGeometry(100, 100, 1450, 900)
        main_layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        self.left_panel = LeftPanel()
        self.right_panel = RightPanel()

        splitter.addWidget(self.left_panel)
        splitter.addWidget(self.right_panel)
        splitter.setSizes([1050, 400])

        self.wizard_timer.timeout.connect(self._process_next_wizard_step)
        self.output_update_timer.setInterval(100)
        self.output_update_timer.timeout.connect(self.flush_output_buffer)
        self.load_watchdog_timer.timeout.connect(self._on_load_watchdog_tick)

    def _connect_signals(self):
        # Left Panel Signals
        self.left_panel.dir_browse_clicked.connect(self.browse_llamacpp_directory)
        self.left_panel.file_browse_clicked.connect(self.browse_models_file)
        self.left_panel.model_selected.connect(self.model_selected)
        self.left_panel.load_model_clicked.connect(self.load_model)
        self.left_panel.unload_model_clicked.connect(self.unload_model)
        self.left_panel.tune_model_clicked.connect(self.start_tuning_wizard)
        self.left_panel.tune_model_cancelled.connect(self._cancel_tuning_wizard)
        self.left_panel.benchmark_clicked.connect(self.open_benchmark_dialog)
        self.left_panel.exit_clicked.connect(self.close)
        self.left_panel.webui_toggled.connect(self.update_auto_open_visibility)
        self.left_panel.parameter_browser.parameter_add_requested.connect(self.add_parameter_from_browser)
        self.left_panel.run_tuning_from_summary.connect(self.resume_tuning_wizard)
        self.left_panel.tuning_cancelled.connect(self._cancel_tuning_wizard)

        # Right Panel Signals
        self.right_panel.save_clicked.connect(self.save_parameters)
        self.right_panel.delete_clicked.connect(self.delete_model)
        self.right_panel.add_new_clicked.connect(self.add_new_model)
        self.right_panel.duplicate_clicked.connect(self.duplicate_model)
        self.right_panel.reset_clicked.connect(self._reset_current_model)
        self.right_panel.dirty_state_changed.connect(lambda is_dirty: setattr(self, 'is_dirty', is_dirty))
        self.right_panel.llamacpp_dir_changed.connect(self._on_llamacpp_dir_changed)

    def _cancel_tuning_wizard(self):
        self.left_panel.append_output("\n[WIZARD] Tuning process cancelled by user.")
        self.wizard_timer.stop()
        self.wizard_generator = None
        self.wizard_is_benchmarking = False

        if self.benchmark_timeout_timer and self.benchmark_timeout_timer.isActive():
            self.benchmark_timeout_timer.stop()
        self._stop_load_watchdog()

        self._benchmark_result_pending = False  # ignore a benchmark result arriving after the cancel
        self.unload_model()
        self.left_panel.show_output_view()
        self.left_panel.set_tuning_mode(False)
        self.update_button_states()

        # Undo the probe values the wizard wrote into the editor
        if getattr(self, '_wizard_original_params', None):
            self._restore_original_params()
            self.left_panel.append_output("[WIZARD] Original configuration restored.")

        # Step 4: Clean up snapshot on cancel
        self._cleanup_wizard_snapshots()

    def log_diagnostic(self, message):
        # Print to console for debugging
        print(message)
        # Append to UI for the user to see progress
        if hasattr(self, 'left_panel'):
            self.left_panel.append_output(message)

    def handle_stdout(self):
        try:
            data = self.process.readAllStandardOutput().data().decode('utf-8', errors='ignore');
            self.output_buffer += data
            self._wizard_output_count += len(data)  # log activity counts as load progress
            if not self.output_update_timer.isActive(): self.output_update_timer.start()

            if self.analysis_results is not None:
                # 1. Capture KV Stats (old format: llama_kv_cache line)
                kv_matches = self.kv_cache_regex.finditer(self.output_buffer) if self.wizard_current_is_viability_check == 'kv_probe' else []
                for match in kv_matches:
                    try:
                        size_mib = float(match.group(1))
                        cells = int(match.group(2))
                        entry = (size_mib, cells)
                        if entry not in self.captured_kv_entries:
                            self.captured_kv_entries.append(entry)
                            if cells > 0:
                                total_mib = sum(e[0] for e in self.captured_kv_entries)
                                mb_per_token = total_mib / cells
                                self.analysis_results['kv_mb_per_token'] = mb_per_token
                                print(
                                    f"[DIAGNOSTICS] KV Cache Detected: {size_mib} MiB. Total Unique: {total_mib} MiB. Cost: {mb_per_token:.4f} MB/token")
                    except (ValueError, IndexError):
                        pass

                # 1b. Capture KV Stats from new memory breakdown table (llama.cpp b9870+)
                if self.wizard_current_is_viability_check == 'kv_probe' and self.analysis_results.get('kv_mb_per_token', 0) <= 0:
                    mem_table_matches = self.kv_memory_table_regex.finditer(self.output_buffer)
                    for match in mem_table_matches:
                        try:
                            device_label = match.group(1)  # e.g. "CUDA0"
                            context_mib = float(match.group(2))  # context (KV cache) MiB
                            if context_mib > 0:
                                # Derive total tokens from probe params
                                # Probe uses -c 4096 with -np 1 (tuning_wizard PHASE 2), so the KV holds -c tokens
                                probe_ctx = int(self.initial_params.get('-c', 4096)) if hasattr(self, 'initial_params') else 4096
                                # n_ctx_slot may be capped to n_ctx_train; use the actual context from log
                                actual_ctx = self.wizard_found_context if self.wizard_found_context else probe_ctx
                                total_tokens = actual_ctx
                                entry = (context_mib, device_label)
                                if entry not in self.captured_kv_entries:
                                    self.captured_kv_entries.append(entry)
                                    total_mib = sum(e[0] for e in self.captured_kv_entries if isinstance(e[0], (int, float)))
                                    if total_tokens > 0:
                                        mb_per_token = total_mib / total_tokens
                                        self.analysis_results['kv_mb_per_token'] = mb_per_token
                                        print(f"[DIAGNOSTICS] KV Cache (memory table) {device_label}: {context_mib} MiB context. Cost: {mb_per_token:.4f} MB/token")
                        except (ValueError, IndexError):
                            pass

                # Early Probe Exit. Wait for the compute buffer line: it follows every cache allocation, and
                # some models allocate several KV caches (Qwen4: attention + QSA indexer keys).
                if (self.captured_kv_entries and not self.kv_probe_stopped and self.wizard_is_benchmarking
                        and self.wizard_current_is_viability_check == "kv_probe"
                        and self.compute_buffer_regex.search(self.output_buffer)):
                    self.kv_probe_stopped = True
                    self.left_panel.append_output("[WIZARD] KV Cache stats captured. Stopping probe early.")
                    self.unload_model()

                # 2. Resource Guard: Capture Model Buffers
                # Recomputed from the whole log on every read (the buffer holds the full output of this
                # load), so a buffer line is never counted twice.
                # CPU. Lazily read tensors (Qwen4 / Gemma 4 per-layer embeddings, llama.cpp v1.1+) get their
                # own CPU_Mapped buffer, but their rows are read from disk on demand and take no RAM.
                cpu_mib = sum(float(m.group(1)) for m in self.buffer_cpu_regex.finditer(self.output_buffer))
                lazy_mib = sum(float(m.group(1)) for m in self.lazy_tensor_regex.finditer(self.output_buffer))
                self.detected_cpu_usage_mib = max(0.0, cpu_mib - lazy_mib)

                # CUDA
                gpu_usage = {}
                for match in self.buffer_cuda_regex.finditer(self.output_buffer):
                    dev_id = int(match.group(1))
                    gpu_usage[dev_id] = gpu_usage.get(dev_id, 0.0) + float(match.group(2))
                self.detected_gpu_usage_mib = gpu_usage

                # 3. Resource Guard: Active Protection
                # If CPU usage is dangerously close to Free RAM, abort to prevent freezing
                # MODIFIED: Check user preference 'ensure_safe_overhead'
                should_check_resources = True
                if self.wizard and hasattr(self.wizard, 'ensure_safe_overhead'):
                    should_check_resources = self.wizard.ensure_safe_overhead

                if should_check_resources and self.detected_cpu_usage_mib > 0:
                    # Fit tests leave the per-layer embedding table on disk (-lzm on); keep the RAM it will
                    # take in the tuned configuration free
                    free_ram_mib = (self.analysis_results.get('ram', {}).get('free_gb', 0) * 1024
                                    - self._fit_test_ram_reserve_mib())
                    # 128 MB Safety Buffer for OS response
                    if self.detected_cpu_usage_mib > (free_ram_mib - 16):
                        print(
                            f"[RESOURCE GUARD] RAM Critical: Used {self.detected_cpu_usage_mib:.1f} MiB > Available {free_ram_mib:.1f} MiB")
                        self.left_panel.append_output(
                            f"\n[RESOURCE GUARD] Critical RAM usage detected ({self.detected_cpu_usage_mib / 1024:.1f} GB). Killing process to prevent system freeze.")
                        self.wizard_error_details = {
                            'type': 'resource_guard',
                            'resource': 'ram',
                            'detected_mib': self.detected_cpu_usage_mib,
                            'limit_mib': free_ram_mib
                        }
                        self.unload_model()

            if self.wizard_is_benchmarking and self.wizard_current_is_viability_check == "layer_extraction":
                layer_match = self.layer_count_regex.search(self.output_buffer)
                if layer_match and self.wizard_found_layers is None:
                    try:
                        self.wizard_found_layers = int(layer_match.group(1))
                        self.left_panel.append_output(f"[WIZARD] Found n_layer = {self.wizard_found_layers}")
                    except (ValueError, IndexError):
                        pass

                # --- NEW: Truth-based Architecture Detection ---

                # --- NEW: Truth-based Architecture Detection (Strict Value Check) ---
                moe_match = re.search(r"\.expert_count\s+u32\s+=\s+(\d+)", self.output_buffer)
                if not self.wizard_found_expert_count and moe_match:
                    count = int(moe_match.group(1))
                    if count > 0:
                        self.wizard_found_expert_count = True
                        self.left_panel.append_output(f"[WIZARD] Detected MoE signature (Count: {count}).")

                # --- NEW: Truth-based Architecture Detection (print_info) ---
                n_expert_match = re.search(r"print_info:\s*n_expert\s*=\s*(\d+)", self.output_buffer)
                if not self.wizard_found_expert_count and n_expert_match:
                    count = int(n_expert_match.group(1))
                    if count > 0:
                        self.wizard_found_expert_count = True
                        self.left_panel.append_output(f"[WIZARD] Detected MoE signature (n_expert = {count}).")
                if not self.wizard_found_qwen3vl and "qwen3vl" in self.output_buffer.lower():

                    self.wizard_found_qwen3vl = True

                    self.left_panel.append_output("[WIZARD] Detected Qwen3-VL signature.")

                # -----------------------------------------------

                context_match = self.context_length_regex.search(self.output_buffer)
                if context_match and self.wizard_found_context is None:
                    try:
                        self.wizard_found_context = int(context_match.group(1))
                        self.left_panel.append_output(
                            f"[WIZARD] Found model's max context = {self.wizard_found_context:,}")
                    except (ValueError, IndexError):
                        pass

                gpu_matches = self.cuda_device_regex.finditer(self.output_buffer)
                for match in gpu_matches:
                    try:
                        # New regex: groups = (cuda_prefix, id, name) or (id, name) for old format
                        if match.lastindex >= 3:
                            gpu_id = int(match.group(2))
                            gpu_name = match.group(3).strip()
                        else:
                            gpu_id = int(match.group(1))
                            gpu_name = match.group(2).strip()
                        if not any(g['id'] == gpu_id for g in self.wizard_found_gpus):
                            self.wizard_found_gpus.append({'id': gpu_id, 'name': gpu_name})
                    except (ValueError, IndexError):
                        pass

                # PCI bus of each CUDA device, needed to map identical GPUs to their NVML index
                for match in self.cuda_pci_regex.finditer(self.output_buffer):
                    gpu_id, gpu_name, bus = int(match.group(1)), match.group(2).strip(), match.group(3)
                    entry = next((g for g in self.wizard_found_gpus if g['id'] == gpu_id), None)
                    if entry is None:
                        entry = {'id': gpu_id, 'name': gpu_name}
                        self.wizard_found_gpus.append(entry)
                    entry['pci_bus_id'] = normalize_pci_bus_id(bus)

                if self.wizard_found_layers is not None and len(
                        self.wizard_found_gpus) > 0 and self.wizard_found_context is not None:
                    self.unload_model()

            if self.wizard_is_benchmarking and self.wizard_current_is_viability_check:
                oom_match_alloc = self.cuda_oom_regex_alloc.search(self.output_buffer)
                oom_match_generic = self.cuda_oom_regex_generic.search(self.output_buffer)
                oom_match_resource = self.cuda_oom_regex_resource.search(self.output_buffer)
                oom_match_ggml = self.cuda_oom_regex_ggml.search(self.output_buffer)
                oom_match = oom_match_alloc or oom_match_generic or oom_match_resource or oom_match_ggml

                if oom_match and self.wizard_error_details is None:
                    size_mib, device_id = 0.0, -1
                    if oom_match == oom_match_alloc:
                        size_mib = float(oom_match.group(1))
                        device_id = int(oom_match.group(2))
                    else:
                        device_id = int(oom_match.group(1))

                    self.wizard_error_details = {
                        'type': 'oom',
                        'size_mib': size_mib,
                        'device_id': device_id
                    }
                    self.log_diagnostic(f"[DIAGNOSTICS] Captured OOM error: {self.wizard_error_details}")

        except Exception as e:
            self.output_buffer += f"\n--- Error reading output: {e} ---\n"

    def process_finished(self):
        self.handle_stdout()
        self.flush_output_buffer()

        original_status_label = self.left_panel.status_label.text()
        log_msg = "\n" + "=" * 80 + f"\n--- Process Finished ---"
        self.left_panel.append_output(log_msg)
        self.log_diagnostic(f"[DIAGNOSTICS] QProcess finished signal received. Original status: {original_status_label}")
        if self.temp_batch_file and os.path.exists(self.temp_batch_file):
            try:
                os.remove(self.temp_batch_file);
                self.temp_batch_file = ''
            except OSError:
                pass

        is_error = 'Loading...' in original_status_label
        self.left_panel.set_status(ServerStatus.ERROR if is_error else ServerStatus.UNLOADED)
        self.process = None;
        self.update_button_states()

        self._stop_load_watchdog()

        if self.wizard_is_benchmarking:
            if self.benchmark_timeout_timer and self.benchmark_timeout_timer.isActive():
                self.benchmark_timeout_timer.stop()

            if self.wizard_current_is_viability_check:
                try:
                    if self.wizard_current_is_viability_check == "layer_extraction":
                        result = {
                            'success': self.wizard_found_layers is not None and self.wizard_found_context is not None,
                            'layers': self.wizard_found_layers,
                            'gpus': self.wizard_found_gpus,
                            'max_context': self.wizard_found_context,
                            'is_moe': self.wizard_found_expert_count,
                            'is_qwen3vl': self.wizard_found_qwen3vl,
                            'error': '' if (
                                    self.wizard_found_layers and self.wizard_found_context) else 'Could not find all required metadata'
                        }
                        self.log_diagnostic(f"[DIAGNOSTICS] Layer extraction finished. Result: {result}")
                        
                        # --- NEW: Interactive Prompts based on Truth ---
                        current_params = {p.key: p.value for p in self.right_panel.get_parameters()}

                        # 1. Vision Check (Qwen3-VL specific)
                        if self.wizard_found_qwen3vl and '--mmproj' not in current_params:
                            reply = QMessageBox.question(
                                self, "Vision Model Detected",
                                "This model appears to be a Vision Language Model (Qwen3-VL).\nTo use image inputs, a Multimodal Projector (--mmproj) is required.\n\nDo you want to select one now?",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No
                            )
                            if reply == QMessageBox.StandardButton.Yes:
                                mmproj_file, _ = QFileDialog.getOpenFileName(self, "Select Multimodal Projector", "", "GGUF Files (*.gguf);;All Files (*.*)")
                                if mmproj_file:
                                    self._update_editor_params({'--mmproj': mmproj_file})
                                    self.wizard.initial_params['--mmproj'] = mmproj_file

                        # 2. Draft Model Check (Dense). Skipped when the model brings its own MTP head
                        # or speculative decoding is already configured (--spec-type).
                        has_own_spec = self.analysis_results.get('model_has_mtp') or '--spec-type' in current_params
                        if not self.wizard_found_expert_count and not has_own_spec and '-md' not in current_params and '--model-draft' not in current_params:
                            reply = QMessageBox.question(
                                self, "Speculative Decoding", 
                                "This model appears to be Dense (Non-MoE).\nDo you want to select a Draft Model for Speculative Decoding optimization?",
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No
                            )
                            if reply == QMessageBox.StandardButton.Yes:
                                draft_file, _ = QFileDialog.getOpenFileName(self, "Select Draft Model File", "", "GGUF Files (*.gguf)")
                                if draft_file:
                                    self._update_editor_params({'-md': draft_file})
                                    self.wizard.initial_params['-md'] = draft_file

                        
                        # --- NEW: Conflict Resolution (Vision vs Draft) ---
                        # Re-read params to catch user selections from prompts above
                        current_params_map = {p.key: p.value for p in self.right_panel.get_parameters()}
                        has_vision = '--mmproj' in current_params_map
                        has_draft = '-md' in current_params_map or '--model-draft' in current_params_map

                        if has_vision and has_draft:
                            box = QMessageBox(self)
                            box.setIcon(QMessageBox.Icon.Warning)
                            box.setWindowTitle("Incompatible Features")
                            box.setText("Vision Models (--mmproj) and Speculative Decoding (-md) are generally incompatible or unstable when used together.")
                            box.setInformativeText("Please choose which feature to keep for this tuning session:")

                            btn_vision = box.addButton("Keep Vision Only", QMessageBox.ButtonRole.ActionRole)
                            btn_draft = box.addButton("Keep Draft Only", QMessageBox.ButtonRole.ActionRole)

                            box.exec()

                            if box.clickedButton() == btn_vision:
                                # Remove Draft params
                                self._update_editor_params({
                                    '-md': 'REMOVE', 
                                    '--model-draft': 'REMOVE', 
                                    '-ngld': 'REMOVE', 
                                    '--cache-type-k-draft': 'REMOVE', 
                                    '--cache-type-v-draft': 'REMOVE'
                                })
                                # Update wizard memory
                                if '-md' in self.wizard.initial_params: del self.wizard.initial_params['-md']
                                if '--model-draft' in self.wizard.initial_params: del self.wizard.initial_params['--model-draft']
                                self.left_panel.append_output("[WIZARD] Removed Draft Model to prioritize Vision.")
                            else:
                                # Remove Vision params
                                self._update_editor_params({'--mmproj': 'REMOVE'})
                                # Update wizard memory
                                if '--mmproj' in self.wizard.initial_params: del self.wizard.initial_params['--mmproj']
                                self.left_panel.append_output("[WIZARD] Removed Vision Projector to prioritize Speculative Decoding.")

                        self._advance_wizard(result)

                    elif self.wizard_current_is_viability_check == "ngl_testing":
                        was_successful = (not is_error) and self.wizard_idle_signal_received and \
                                         (not self.wizard_saw_soft_failure_artifact) and (
                                                 self.wizard_error_details is None)

                        if was_successful:
                            print(
                                "[DIAGNOSTICS] Viability test PASSED: Idle signal received, no crash, no OOM, no soft failure.")
                            self.left_panel.append_output("[WIZARD] Inference stability test PASSED.")
                        else:
                            print(
                                f"[DIAGNOSTICS] Viability test FAILED: Idle received: {self.wizard_idle_signal_received}, "
                                f"Server crashed: {is_error}, Soft Failure: {self.wizard_saw_soft_failure_artifact}, "
                                f"OOM Detected: {self.wizard_error_details is not None}")
                            self.left_panel.append_output("[WIZARD] Inference stability test FAILED.")

                        self.wizard_awaiting_idle_signal = False
                        self.wizard_idle_signal_received = False
                        self.wizard_saw_soft_failure_artifact = False

                        # Pass back tracked usage data
                        result = {
                            'success': was_successful,
                            'error_details': self.wizard_error_details or {},
                            'resource_usage': {
                                'cpu_mib': self.detected_cpu_usage_mib,
                                'gpu_mib': self.detected_gpu_usage_mib
                            },
                            'last_loaded_vram': self.wizard_last_loaded_vram,
                            'ram_free_gb': self.wizard_last_loaded_ram_free
                        }
                        self._advance_wizard(result)

                    elif self.wizard_current_is_viability_check == "kv_probe":
                        # Probe is considered successful if we captured any KV data, regardless of clean exit
                        captured_data = self.analysis_results.get('kv_mb_per_token', 0.0) > 0
                        self.log_diagnostic(f"[DIAGNOSTICS] KV Probe finished. Captured data: {captured_data}")
                        self._advance_wizard()  # Just advance, the wizard checks the shared analysis dict

                    elif self.wizard_current_is_viability_check == "resource_probe":
                        result = getattr(self, 'wizard_resource_probe_result', None)
                        if result is None:
                            result = {'success': False, 'error': 'Server crashed or closed before measurement'}
                        self.log_diagnostic(f"[DIAGNOSTICS] Resource probe finished. Result: {result}")
                        self._advance_wizard(result)

                except StopIteration:
                    self._finish_tuning_wizard()

            elif is_error:
                self.wizard_is_benchmarking = False
                result = {'success': False, 'error': 'Server crashed during load'}
                current_params_list = [p._asdict() for p in self.right_panel.get_parameters()]
                result['params_used'] = dict(current_params_list)
                log_msg = f"[WIZARD CRITICAL] Server crashed during load. Aborting this step."
                self.left_panel.append_output(log_msg)
                self.log_diagnostic(f"[DIAGNOSTICS] Server crashed. Sending failure result to wizard generator.")
                self._advance_wizard(result)

    def _fit_test_ram_reserve_mib(self):
        """RAM (MiB) a running fit test does not use but the tuned configuration will (TuningWizard)."""
        if self.wizard is None or self.wizard_current_is_viability_check != "ngl_testing":
            return 0.0
        return float(getattr(self.wizard, 'fit_test_ram_reserve_mib', 0.0) or 0.0)

    def _advance_wizard(self, send_value=None):
        """Sends a value to the wizard generator and processes the next action it yields."""
        try:
            if not self.wizard_generator:
                self.wizard_timer.stop()
                return

            action = self.wizard_generator.send(send_value) if send_value is not None else next(self.wizard_generator)
            self._process_wizard_action(action)

        except StopIteration:
            self._finish_tuning_wizard()

    def _process_next_wizard_step(self):
        """Wrapper to call _advance_wizard without sending a value."""
        self._advance_wizard()

    def _process_wizard_action(self, action):
        """Processes a single action dictionary from the wizard."""
        self.log_diagnostic(f"[DIAGNOSTICS] Wizard action received: {action}")

        action_type = action.get('action')

        if action_type == 'log':
            self.left_panel.append_output(f"[WIZARD] {action['message']}")
            self.wizard_timer.start(100)
        elif action_type == 'update_params':
            self.left_panel.append_output(f"[WIZARD] Applying new parameters: {action['params']}")
            self._update_editor_params(action['params'])
            self.wizard_timer.start(100)
        elif action_type == 'save_best_params':
            self.left_panel.append_output(f"[WIZARD] Saving current configuration as the best so far.")
            current_params = self.right_panel.get_parameters()
            self.best_params_snapshot = self.command_builder.build(current_params)
            self.wizard_timer.start(100)
        elif action_type == 'restore_best_params':
            self.left_panel.append_output(f"[WIZARD] Restoring the best known configuration.")
            self._restore_params_from_snapshot()
            self.wizard_timer.start(100)
        elif action_type == 'show_summary_view':
            self.wizard_timer.stop()
            self.left_panel.display_summary(action['data'])
            self.left_panel.show_summary_view()
        elif action_type == 'confirm_single_gpu_failure':
            self.wizard_timer.stop()
            msg_box = QMessageBox(self)
            msg_box.setIcon(QMessageBox.Icon.Warning)
            msg_box.setWindowTitle("Single GPU Load Failed")
            msg_box.setText(
                "The 'Single GPU Only' strategy failed. This is likely because the current context size (`-c`) requires more VRAM than your primary GPU has available.")
            msg_box.setInformativeText("How would you like to proceed?")
            multi_gpu_button = msg_box.addButton("Try Multi-GPU Instead", QMessageBox.ButtonRole.ActionRole)
            manual_button = msg_box.addButton("Abort & Adjust Manually", QMessageBox.ButtonRole.RejectRole)
            msg_box.exec()
            user_choice = 'abort'
            if msg_box.clickedButton() == multi_gpu_button:
                user_choice = 'try_multi'
            self._advance_wizard(user_choice)

        # --- MODIFIED: Added probe_kv_stats to list of launch actions ---
        elif action_type == 'measure_live_resources':
            self.wizard_timer.stop()
            self.wizard_is_benchmarking = True
            self.wizard_current_is_viability_check = "resource_probe"
            self.wizard_resource_probe_result = None
            self.load_model()
            self._start_wizard_load_phase(action.get('timeout_ms', 60000))

        elif action_type == 'extract_layer_count' or action_type == 'test_ngl_value' or action_type == 'load_and_benchmark' or action_type == 'probe_kv_stats':
            self.wizard_timer.stop()
            self.wizard_is_benchmarking = True

            if action_type == 'extract_layer_count':
                self.wizard_current_is_viability_check = "layer_extraction"
                self.wizard_found_layers = None
                self.wizard_found_context = None
                self.wizard_found_gpus = []
                self.wizard_found_expert_count = False
                self.wizard_found_qwen3vl = False
            elif action_type == 'test_ngl_value':
                self.wizard_current_is_viability_check = "ngl_testing"
                self.wizard_error_details = None
                self.wizard_awaiting_idle_signal = False
                self.wizard_idle_signal_received = False
                self.wizard_saw_soft_failure_artifact = False
            elif action_type == 'probe_kv_stats':
                self.wizard_current_is_viability_check = "kv_probe"
                self.wizard_error_details = None
            else:  # load_and_benchmark
                self.wizard_current_is_viability_check = False
                self.wizard_current_timeout = action.get('timeout_ms', 300000)
                self.wizard_benchmark_label = action.get('label', '')
                self._benchmark_result_pending = False

            self.load_model()
            self._start_wizard_load_phase(action.get('timeout_ms', 120000))
        else:
            self.wizard_timer.start(100)

    def resume_tuning_wizard(self, user_choices):
        """Receives user choices from the summary view and continues the wizard."""
        self.left_panel.show_output_view()
        self.left_panel.append_output(f"\n[WIZARD] User has confirmed settings. Resuming tuning process...")
        self._advance_wizard(user_choices)

    def _reload_editor_for_model(self, index):
        if index == -1: self.right_panel.populate([], ""); return
        self.is_editing_new_model = False
        current_name = self.left_panel.model_dropdown.itemText(index)
        if not current_name: self.right_panel.populate([], ""); return
        command_str = self.model_manager.models.get(current_name, "")
        command_parts = self.command_builder.parse(command_str)
        llamacpp_dirs = self.model_manager._get_model_llamacppdirs()
        model_dir = llamacpp_dirs.get(current_name, "")
        is_ninfer = is_ninfer_command(command_str)
        self.right_panel.populate(command_parts, current_name, self.current_model_env_vars, model_dir, is_ninfer=is_ninfer)
        # Update parameter browser for NInfer vs Llama.cpp
        self._update_parameter_browser_for_model(command_parts)

    def model_selected(self, index):
        self.analysis_results = None
        self.current_model_llamacppdir = ""
        if index == -1 or index == self.previous_model_index: return
        if self.is_dirty:
            reply = QMessageBox.question(self, 'Unsaved Changes', "Save unsaved changes before switching?",
                                         QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                                         QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Save:
                self.save_parameters();
                return
            elif reply == QMessageBox.StandardButton.Cancel:
                self.left_panel.set_dropdown_index(self.previous_model_index);
                return
        self._reload_editor_for_model(index)
        self.previous_model_index = index
        # Load env vars for the selected model
        model_name = self.left_panel.model_dropdown.currentText()
        env_vars_dict = self.model_manager._get_model_env_vars()
        self.current_model_env_vars = env_vars_dict.get(model_name, "")
        self.right_panel.set_env_vars(self.current_model_env_vars)
        llamacpp_dirs = self.model_manager._get_model_llamacppdirs()
        self.current_model_llamacppdir = llamacpp_dirs.get(model_name, "")
        self.right_panel.set_llamacpp_dir(self.current_model_llamacppdir)
        self._refresh_parameter_browser_extras()

    def _on_llamacpp_dir_changed(self, new_dir):
        """Track the per-model directory as the user types/browses."""
        self.current_model_llamacppdir = new_dir

    def _reset_current_model(self):
        self._reload_editor_for_model(self.left_panel.model_dropdown.currentIndex())
        model_name = self.left_panel.model_dropdown.currentText()
        env_vars_dict = self.model_manager._get_model_env_vars()
        self.current_model_env_vars = env_vars_dict.get(model_name, "")
        self.right_panel.set_env_vars(self.current_model_env_vars)
        llamacpp_dirs = self.model_manager._get_model_llamacppdirs()
        self.current_model_llamacppdir = llamacpp_dirs.get(model_name, "")
        self.right_panel.set_llamacpp_dir(self.current_model_llamacppdir)

    def _update_parameter_browser_for_model(self, command_parts):
        """Switch the parameter browser between Llama.cpp and NInfer parameter sets."""
        is_ninfer = is_ninfer_params(command_parts)
        self.left_panel.parameter_browser.set_mode(is_ninfer)
        # Enable/disable tuning wizard button based on model type
        if is_ninfer:
            self.left_panel.tuning_wizard_button.setEnabled(False)
            self.left_panel.tuning_wizard_button.setToolTip("Tuning Wizard is not available for NInfer models")
        else:
            self.left_panel.tuning_wizard_button.setEnabled(True)
            self.left_panel.tuning_wizard_button.setToolTip("")

    def _is_current_ninfer(self) -> bool:
        """Check if the currently loaded model is an NInfer model."""
        params = self.right_panel.get_parameters()
        return is_ninfer_params(params)

    def add_parameter_from_browser(self, param_data, input_widget):
        value = None
        if isinstance(input_widget, QCheckBox):
            if not input_widget.isChecked(): return
            value = None
        elif isinstance(input_widget, QComboBox):
            value = input_widget.currentText()
        elif isinstance(input_widget, QLineEdit):
            value = input_widget.text().strip()
        self.right_panel.add_parameter_row(param_data['prefix'], value)
        # --- FIX: Trigger dirty state so the asterisk appears ---
        self.right_panel._mark_as_dirty()

    def add_new_model(self):
        if self.is_dirty and QMessageBox.question(self, 'Unsaved Changes', "Save unsaved changes first?",
                                                  QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Save:
            self.save_parameters();
            return
        self.is_editing_new_model = True
        base_name, new_name, count = "New Model", "New Model", 1
        while new_name in self.model_manager.models:
            count += 1;
            new_name = f"{base_name} {count}"
        default_params = [
            Parameter('Executable', get_executable_name()), Parameter('-m', get_default_model_path_example()),
            Parameter('-c', '4096'), Parameter('--jinja', None), Parameter('--temp', '0.7'),
            Parameter('--top-k', '40'), Parameter('--top-p', '0.95'), Parameter('--min-p', '0.05'),
        ]
        self.left_panel.set_dropdown_index(-1)
        self.right_panel.populate(default_params, new_name, "", "")
        self.current_model_env_vars = ""
        QMessageBox.information(self, "Pro Tip",
                                "For best output quality, find recommended sampling parameters from the model's creator.")

    def delete_model(self):
        model_to_delete = self.left_panel.model_dropdown.currentText()
        if not model_to_delete: QMessageBox.warning(self, "Warning", "No model selected."); return
        reply = QMessageBox.question(self, 'Confirm Deletion', f"Permanently delete '{model_to_delete}'?",
                                     QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                     QMessageBox.StandardButton.No)
        if reply == QMessageBox.StandardButton.Yes:
            success, message = self.model_manager.delete_model(model_to_delete)
            if success:
                QMessageBox.information(self, "Success", message);
                self.populate_model_dropdown()
            else:
                QMessageBox.critical(self, "File Error", message)

    def save_parameters(self):
        new_name = self.right_panel.get_model_name()
        if not new_name: QMessageBox.warning(self, "Input Error", "Model name cannot be empty."); return
        params_from_editor = self.right_panel.get_parameters()
        is_ninfer = is_ninfer_params(params_from_editor)
        new_command = self.command_builder.build(params_from_editor, is_ninfer=is_ninfer)
        env_vars_text = self.right_panel.get_env_vars()
        old_name = ""
        if not self.is_editing_new_model and self.previous_model_index != -1:
            old_name = self.left_panel.model_dropdown.itemText(self.previous_model_index)
        self.model_manager.env_vars_to_save = env_vars_text
        self.model_manager.llamacppdir_to_save = self.right_panel.get_llamacpp_dir()
        success, message = self.model_manager.save_model(old_name, new_name, new_command, self.is_editing_new_model)
        if success:
            QMessageBox.information(self, "Success", message)
            self.is_editing_new_model = False
            self.right_panel.clear_dirty_state()
            self.current_model_env_vars = env_vars_text
            current_selection = self.populate_model_dropdown()
            if new_name in current_selection: self.left_panel.model_dropdown.setCurrentText(new_name)
            self.previous_model_index = self.left_panel.model_dropdown.currentIndex()
        else:
            QMessageBox.critical(self, "Error", message)

    def duplicate_model(self):
        if self.is_dirty and QMessageBox.question(self, 'Unsaved Changes', "Save changes first?",
                                                  QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Save:
            self.save_parameters();
            return
        current_name = self.left_panel.model_dropdown.currentText()
        if not current_name: QMessageBox.warning(self, "Action Failed", "Please select a model to duplicate."); return
        base_name, new_name, count = f"{current_name} (Copy)", f"{current_name} (Copy)", 1
        while new_name in self.model_manager.models:
            count += 1;
            new_name = f"{base_name} {count}"
        self.is_editing_new_model = True
        self.left_panel.set_dropdown_index(-1)
        current_params = self.right_panel.get_parameters()
        is_ninfer = is_ninfer_params(current_params)
        self.right_panel.populate(current_params, new_name, self.current_model_env_vars, self.current_model_llamacppdir, is_ninfer=is_ninfer)
        # env vars carried over automatically

    def update_auto_open_visibility(self):
        is_webui_enabled = self.left_panel.webui_checkbox.isChecked()
        self.left_panel.open_on_load_checkbox.setVisible(is_webui_enabled)
        if not is_webui_enabled: self.left_panel.open_on_load_checkbox.setChecked(False)

    def update_button_states(self):
        is_running = self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning
        can_load = not is_running and bool(self.llamacpp_dir) and bool(self.model_manager.models)
        self.left_panel.update_button_states(can_load, is_running)

    def browse_llamacpp_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Llama.cpp Directory")
        if directory:
            self.llamacpp_dir = directory
            self.config_manager.save_config(self.llamacpp_dir, self.models_file)
            self.update_path_labels();
            self.update_button_states()
            self._refresh_parameter_browser_extras()

    def browse_models_file(self):
        file, _ = QFileDialog.getOpenFileName(self, "Select Models Command File", "", "Text Files (*.txt)")
        if file:
            self.models_file = file
            self.config_manager.save_config(self.llamacpp_dir, self.models_file)
            self.model_manager.set_models_file(file)
            self.populate_model_dropdown();
            self.update_path_labels()

    def _handle_startup_models_file(self):
        """Handle the case where no models file is configured or found.
        Returns the resolved models file path, or None to use config as-is."""
        models_file = self.config_manager.get_config('modelsfile')

        if not models_file:
            return self._show_first_run_dialog()
        elif not os.path.exists(models_file):
            return self._show_missing_file_dialog(models_file)

        return None

    def _show_first_run_dialog(self):
        """Dialog shown on first run when no models file is configured."""
        default_path = os.path.join(os.path.expanduser('~'), 'Documents', 'models.txt')
        template_exists = os.path.exists(default_path)

        if template_exists:
            msg = QMessageBox(self)
            msg.setWindowTitle('No Models File Configured')
            msg.setText(f'A models file already exists:\n{default_path}')
            msg.setInformativeText('Would you like to open it or create a new template?')
            open_btn = msg.addButton('Open Existing', QMessageBox.ButtonRole.AcceptRole)
            overwrite_btn = msg.addButton('Create Template', QMessageBox.ButtonRole.ActionRole)
            browse_btn = msg.addButton('Browse...', QMessageBox.ButtonRole.ActionRole)
            msg.setDefaultButton(open_btn)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == open_btn:
                self.config_manager.set_config('modelsfile', default_path)
                return default_path
            elif clicked == overwrite_btn:
                return self._create_and_set_template(default_path)
            elif clicked == browse_btn:
                return self._browse_and_set_models_file()
        else:
            msg = QMessageBox(self)
            msg.setWindowTitle('Welcome to Llama.cpp Model Launcher')
            msg.setText('No models file configured yet.')
            msg.setInformativeText('Would you like to create a default template or browse to your own file?')
            create_btn = msg.addButton('Create Template', QMessageBox.ButtonRole.AcceptRole)
            browse_btn = msg.addButton('Browse...', QMessageBox.ButtonRole.ActionRole)
            msg.setDefaultButton(create_btn)
            msg.exec()
            clicked = msg.clickedButton()
            if clicked == create_btn:
                return self._create_and_set_template(default_path)
            elif clicked == browse_btn:
                return self._browse_and_set_models_file()
        return None

    def _show_missing_file_dialog(self, missing_path):
        """Dialog shown when the configured models file no longer exists."""
        msg = QMessageBox(self)
        msg.setWindowTitle('Models File Not Found')
        msg.setText(f'The models file was not found:\n{missing_path}')
        msg.setInformativeText('Please browse to your models file.')
        msg.addButton('Browse...', QMessageBox.ButtonRole.AcceptRole)
        msg.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
        msg.setDefaultButton(0)
        result = msg.exec()
        if result == QMessageBox.StandardButton(0):
            return self._browse_and_set_models_file()
        return None

    def _create_and_set_template(self, path):
        """Create a default template file and set it as the models file.
        Returns the created path, or None on failure."""
        directory = os.path.dirname(path)
        created_path = ModelManager.create_default_template(directory)
        if created_path:
            self.config_manager.set_config('modelsfile', created_path)
            return created_path
        else:
            QMessageBox.warning(self, 'Error', f'Could not create template file:\n{path}')
            return None

    def _browse_and_set_models_file(self):
        """Let the user browse to a models file and set it in config.
        Returns the selected path, or None if cancelled."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, 'Select Models File', '', 'Text Files (*.txt);;All Files (*)'
        )
        if filepath:
            self.config_manager.set_config('modelsfile', filepath)
            return filepath
        return None

    def populate_model_dropdown(self, models_file=None):
        self.previous_model_index = -1
        if models_file is None:
            models_file = self.config_manager.get_config('modelsfile')
        if not models_file or not os.path.exists(models_file):
            return
        self.model_manager.models_file_path = models_file
        models = self.model_manager.load_models()
        model_names = list(models.keys())
        self.left_panel.populate_dropdown(model_names)
        self.update_button_states()
        if self.left_panel.model_dropdown.count() > 0:
            self.left_panel.set_dropdown_index(0);
            self.model_selected(0)
        else:
            self.model_selected(-1)
            self.current_model_env_vars = ""
            self.right_panel.set_env_vars("")
        return model_names

    def load_config(self):
        self.llamacpp_dir, self.models_file = self.config_manager.load_config()
        self.model_manager.set_models_file(self.models_file)
        self.update_path_labels()

    def update_path_labels(self):
        dir_valid = os.path.isdir(self.llamacpp_dir)
        models_valid = os.path.isfile(self.models_file)
        self.left_panel.update_path_labels(self.llamacpp_dir, self.models_file, dir_valid, models_valid)

    def closeEvent(self, event):
        if self.is_dirty:
            reply = QMessageBox.question(self, 'Unsaved Changes', "Save unsaved changes before exiting?",
                                         QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                                         QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Save:
                self.save_parameters()
            elif reply == QMessageBox.StandardButton.Cancel:
                event.ignore();
                return
        self.unload_model()
        event.accept()

    def get_server_address_from_command(self):
        params_from_editor = self.right_panel.get_parameters()
        params_dict = {p.key: p.value for p in params_from_editor}
        # --host may list several addresses (comma-separated) since llama.cpp v0.5.0; use the first one
        host = (params_dict.get('--host') or '127.0.0.1').split(',')[0].strip()
        port = params_dict.get('--port')
        if not port:
            # The default changed from 8080 to 9931 in llama.cpp v0.7.0: ask the installed build
            port = '8080' if is_ninfer_params(params_from_editor) else llama_cli.default_port(self.get_cli_info())
        return self._browser_host(host), str(port)

    @staticmethod
    def _browser_host(host):
        """Loopback/wildcard bind addresses are reached through localhost."""
        return 'localhost' if host in ('127.0.0.1', '0.0.0.0', '::', '[::]', '::1', '[::1]') else host

    def load_model(self):
        self.wizard_last_loaded_vram = None  # Reset VRAM snapshot
        self.wizard_last_loaded_ram_free = None
        self.left_panel.show_output_view()
        # Reset counters for resource guard
        self.detected_cpu_usage_mib = 0.0
        self.detected_gpu_usage_mib = {}
        self.server_listen_address = None

        # Use per-model directory if set, otherwise fall back to global
        effective_dir = self.right_panel.get_llamacpp_dir() or self.llamacpp_dir
        if not effective_dir: QMessageBox.warning(self, "Warning", "Set the Llama.cpp directory first."); return
        params_from_editor = self.right_panel.get_parameters()
        is_ninfer = is_ninfer_params(params_from_editor)
        compat_notes, unsupported = [], []
        if not is_ninfer:
            params_from_editor, compat_notes, unsupported = self._apply_build_compatibility(params_from_editor)
        # Launch with an absolute executable path: cmd.exe skips the working directory when
        # NoDefaultCurrentDirectoryInExePath is set, which made bare "llama-server.exe" unresolvable.
        launch_params = [
            Parameter(p.key, os.path.normpath(os.path.join(effective_dir, p.value)))
            if p.key == 'Executable' and p.value and not os.path.isabs(p.value)
            and os.path.isfile(os.path.join(effective_dir, p.value)) else p
            for p in params_from_editor
        ]
        command_str = self.command_builder.build(launch_params, is_ninfer=is_ninfer)
        if not command_str: QMessageBox.warning(self, "Warning", "Command is empty."); return

        # --- FIX: Reset KV capture list for new run ---
        self.captured_kv_entries = []
        self.kv_probe_stopped = False

        log_msg = f"Working Dir: {effective_dir}\nExecuting Command: {command_str}\n\n" + "=" * 80 + "\n"
        if not self.wizard_generator: self.left_panel.clear_output();
        for note in compat_notes:
            self.left_panel.append_output(f"[COMPAT] {note}")
        if unsupported:
            self.left_panel.append_output(
                f"[COMPAT WARNING] Not recognised by your llama-server build: {', '.join(unsupported)}. "
                "The server will probably refuse to start; remove or rename these flags.")
        self.left_panel.append_output(log_msg)
        print(f"\n[DIAGNOSTICS] LAUNCHING SERVER\n[DIAGNOSTICS] > {command_str}\n")
        # Only auto-append --no-ui for Llama.cpp models (NInfer doesn't support it).
        # --no-webui is a deprecated alias in recent builds; older builds only know --no-webui.
        if not is_ninfer:
            if not self.left_panel.webui_checkbox.isChecked():
                if not re.search(r'\s--no-(?:web)?ui\b', command_str):
                    command_str += ' ' + llama_cli.preferred_flag(self.get_cli_info(), '--no-ui', '--no-webui')
            else:
                command_str = re.sub(r'\s+--no-(?:web)?ui\b', '', command_str)
        self.process = QProcess()
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.handle_stdout)
        self.process.finished.connect(self.process_finished)
        self.process.setWorkingDirectory(effective_dir)

        # Build the process environment (system env + any per-model KEY=value overrides)
        # on BOTH platforms. Previously env vars were only applied on Windows, by writing
        # them as raw 'set' lines into a .bat file — that silently did nothing on
        # macOS/Linux, and injecting unsanitized user text into batch-file syntax was
        # also a command-injection risk (a shared models.txt could smuggle extra shell
        # commands via a crafted env: line). Using QProcessEnvironment passes each
        # KEY=value as a real environment variable instead of interpreted shell text.
        env_vars_text = self.right_panel.get_env_vars()
        invalid_env_lines = []
        process_env = QProcessEnvironment.systemEnvironment()
        for key, value in self._parse_env_vars_text(env_vars_text, invalid_env_lines):
            process_env.insert(key, value)
        if invalid_env_lines:
            self.left_panel.append_output(
                "[WARNING] Ignored invalid environment variable line(s): " +
                ", ".join(invalid_env_lines)
            )
        self.process.setProcessEnvironment(process_env)

        if IS_WINDOWS:
            try:
                temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.bat', delete=False, encoding='utf-8')
                self.temp_batch_file = temp_file.name
                # No longer write 'set KEY=value' lines here — environment variables are
                # now injected via QProcessEnvironment above. The batch file only exists
                # to give QProcess a stable, path-safe entry point for the command line.
                temp_file.write('@echo off\n')
                temp_file.write(command_str)
                temp_file.close()
            except Exception as e:
                QMessageBox.critical(self, "File Error", f"Could not create temp batch file:\n{e}")
                return
            self.process.start(self.temp_batch_file)
        else:
            tokens = shlex.split(command_str)
            program = tokens[0]
            args = tokens[1:]
            self.process.start(program, args)
        self.left_panel.set_status(ServerStatus.LOADING);
        self.update_button_states()

    def open_benchmark_dialog(self):
        if self._is_current_ninfer():
            QMessageBox.information(self, "Benchmark", "llama-bench is only available for Llama.cpp models.")
            return
        effective_dir = self.right_panel.get_llamacpp_dir() or self.llamacpp_dir
        bench_path = llama_cli.find_tool(effective_dir, 'llama-bench')
        if not bench_path:
            QMessageBox.warning(self, "Benchmark", f"llama-bench was not found in:\n{effective_dir}")
            return
        if self.process is not None and self.process.state() != QProcess.ProcessState.NotRunning:
            if QMessageBox.question(self, "Benchmark",
                                    "A model is currently loaded and uses VRAM. Unload it before benchmarking?",
                                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                    QMessageBox.StandardButton.Yes) == QMessageBox.StandardButton.Yes:
                self.unload_model()
        params, _, _ = self._apply_build_compatibility(self.right_panel.get_parameters())
        model_params = {p.key: p.value for p in params}
        from .bench_dialog import BenchDialog
        dialog = BenchDialog(bench_path, model_params, self.right_panel.get_model_name(), self)
        dialog.apply_params.connect(self._apply_bench_params)
        dialog.exec()

    def _apply_bench_params(self, params):
        """Applies llama-bench winners to the editor, replacing any alias of the same option."""
        cli_info = self.get_cli_info()
        updates = {}
        for flag, value in params.items():
            entry = cli_info.entry(flag) if cli_info else None
            for alias in (entry.flags if entry else ()):
                if alias != flag:
                    updates[alias] = 'REMOVE'
            updates[flag] = value
        self._update_editor_params(updates)
        self.right_panel._mark_as_dirty()

    def _refresh_parameter_browser_extras(self):
        """Adds flags from the installed llama-server that parameters_db does not know about yet."""
        if self._is_current_ninfer():
            return
        cli_info = self.get_cli_info()
        if cli_info is None:
            return
        from Llamacpp_Model_launcher.parameters_db import LLAMA_CPP_PARAMETERS
        known = {p['prefix'] for g in LLAMA_CPP_PARAMETERS for p in g['parameters'] if p['prefix']}
        self.left_panel.parameter_browser.set_detected_parameters(
            llama_cli.extra_parameters(cli_info, known), cli_info.build_label)

    def get_cli_info(self):
        """Parsed `--help` of the llama-server this model would launch (cached; None if unavailable)."""
        effective_dir = self.right_panel.get_llamacpp_dir() or self.llamacpp_dir
        executable = next((p.value for p in self.right_panel.get_parameters() if p.key == 'Executable'), '')
        return llama_cli.get_cli_info(llama_cli.find_server_executable(effective_dir, executable))

    def _apply_build_compatibility(self, params):
        """
        Migrates obsolete flags (e.g. --no-mmap -> -lm none) and collapses duplicated aliases for the
        installed llama.cpp build. The editor is updated too so the user can save the fixed command.
        Returns (params, notes, unsupported_flags).
        """
        cli_info = self.get_cli_info()
        if cli_info is None:
            return params, [], []
        migrated, notes = llama_cli.migrate_parameters(params, cli_info)
        migrated, dedupe_notes = llama_cli.dedupe_aliases(migrated, cli_info)
        notes += dedupe_notes
        if notes:
            self.right_panel.populate(
                migrated,
                self.right_panel.get_model_name(),
                getattr(self, '_wizard_env_vars', self.right_panel.get_env_vars()),
                getattr(self, '_wizard_llamacpp_dir', self.right_panel.get_llamacpp_dir()),
            )
            if not self.wizard_generator:
                self.right_panel._mark_as_dirty()
                notes.append("The editor was updated - press Save to store the fixed command.")
        return migrated, notes, llama_cli.find_unsupported(migrated, cli_info)

    @staticmethod
    def _parse_env_vars_text(env_vars_text, invalid_lines=None):
        """Parses the per-model 'Environment Variables' textbox into (key, value) pairs.

        Accepts lines of the form KEY=value, optionally prefixed with 'set ' (in case
        a user pastes a Windows-style line). Rejects/flags keys that aren't valid
        environment variable identifiers, as defense-in-depth against stray shell
        metacharacters ending up anywhere near process launch.
        """
        pairs = []
        if not env_vars_text:
            return pairs
        env_key_pattern = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
        for raw_line in env_vars_text.split('\n'):
            env_line = raw_line.strip()
            if not env_line or '=' not in env_line:
                continue
            if env_line.lower().startswith('set '):
                env_line = env_line[4:].strip()
            key, _, value = env_line.partition('=')
            key = key.strip()
            value = value.strip()
            if not env_key_pattern.match(key):
                if invalid_lines is not None:
                    invalid_lines.append(raw_line.strip())
                continue
            pairs.append((key, value))
        return pairs

    def flush_output_buffer(self):
        if not self.output_buffer:
            self.output_update_timer.stop()
            return

        text_to_append = self.output_buffer
        self.output_buffer = ""

        listen_match = self.listening_regex.search(text_to_append)
        if listen_match:
            self.server_listen_address = (self._browser_host(listen_match.group(1)), listen_match.group(2))

        # Only show raw output if we are NOT running the wizard
        if self.wizard_generator is None and not self.wizard_is_benchmarking:
            self.left_panel.append_output(text_to_append)

        if self.wizard_is_benchmarking and self.wizard_current_is_viability_check == "ngl_testing":
            if self.soft_failure_regex.search(text_to_append):
                self.log_diagnostic("[DIAGNOSTICS] Soft failure artifact detected. Flagging for failure.")
                self.left_panel.append_output("[WIZARD] **Detected unstable server signature (soft failure).**")
                self.wizard_saw_soft_failure_artifact = True

        if self.wizard_is_benchmarking and not self.wizard_current_is_viability_check:
            # Show the per-request speed lines so the user can follow the benchmark live
            for match in self.tps_regex.findall(text_to_append):
                self.left_panel.append_output(f"[WIZARD] Server reported generation speed: {float(match):.2f} t/s")

        if self.wizard_awaiting_idle_signal and self.idle_regex.search(text_to_append):
            self.log_diagnostic("[DIAGNOSTICS] Stability check passed ('all slots are idle' detected). Unloading.")

            # --- VRAM TELEMETRY (Moved to Idle State) ---
            if self.wizard_is_benchmarking:
                try:
                    analyzer = SystemAnalyzer()
                    self.wizard_last_loaded_vram = analyzer.get_live_vram_usage()
                    if self.wizard_last_loaded_vram and self.left_panel:
                        # Log the raw data for transparency (Physical ID aware)
                        p_id = getattr(self.wizard, 'primary_gpu_id', 0)

                        # Resolve Logical -> Physical (Naive scan match)
                        # We don't have the full GPU list handy here easily without querying wizard state deep,
                        # but we can check if wizard has the mapping.
                        lookup_id = p_id
                        if hasattr(self.wizard, 'analysis') and 'gpus' in self.wizard.analysis:
                             target_gpu = next((g for g in self.wizard.analysis['gpus'] if g['id'] == p_id), None)
                             if target_gpu and 'nvml_id' in target_gpu: lookup_id = target_gpu['nvml_id']

                        if lookup_id in self.wizard_last_loaded_vram:
                            info = self.wizard_last_loaded_vram[lookup_id]
                            free_mb = (info['total_gb'] - info['used_gb']) * 1024
                            self.left_panel.append_output(f"[WIZARD] Captured Resting VRAM: {free_mb:.2f} MiB free on Physical GPU {lookup_id} (Logical {p_id})")

                        # Step 5: Log ALL GPUs' free VRAM, not just primary
                        if self.wizard_last_loaded_vram:
                            all_gpu_parts = []
                            for gid, info in self.wizard_last_loaded_vram.items():
                                free_mb = (info['total_gb'] - info['used_gb']) * 1024
                                all_gpu_parts.append(f"GPU {gid}: {free_mb:.0f} MiB free")
                            self.left_panel.append_output(f"[WIZARD] All GPUs: {' | '.join(all_gpu_parts)}")

                    # Free RAM at the same moment: Phase 4.6 can reuse a fit test's measurements
                    ram_free = analyzer.get_live_ram_usage()
                    self.wizard_last_loaded_ram_free = ram_free

                    # --- Capture Resource Probe Data (Active State) ---
                    if self.wizard_current_is_viability_check == "resource_probe":
                        self.wizard_resource_probe_result = {
                            'success': True, 
                            'vram': self.wizard_last_loaded_vram, 
                            'ram_free_gb': ram_free
                        }
                        self.log_diagnostic("[DIAGNOSTICS] Resource Probe: Stats captured during idle state.")
                    # --------------------------------------------------

                except Exception as e:
                    self.log_diagnostic(f"[DIAGNOSTICS] VRAM Capture failed: {e}")
                    if self.wizard_current_is_viability_check == "resource_probe":
                        self.wizard_resource_probe_result = {'success': False, 'error': str(e)}
            # --------------------------------------------

            self.wizard_awaiting_idle_signal = False
            self.wizard_idle_signal_received = True
            self.unload_model()

        is_loading = "Loading..." in self.left_panel.status_label.text()
        if is_loading and "model loaded" in text_to_append.lower():
            self.left_panel.set_status(ServerStatus.LOADED)
            log_msg = "\n[INFO] Model is fully loaded."
            self.left_panel.append_output(log_msg)
            self.log_diagnostic(f"[DIAGNOSTICS] Detected 'model loaded' string.")
            if self.wizard_is_benchmarking:
                self._end_wizard_load_phase()

            # --- LIVE RESOURCE GUARD (Post-Load) ---
            # Active ONLY if user checked "Ensure Safe Resource Overhead" (or default True)
            if self.wizard_is_benchmarking and getattr(self.wizard, 'ensure_safe_overhead', True):
                try:
                    analyzer = SystemAnalyzer()
                    live_ram_gb = analyzer.get_live_ram_usage()
                    reserve_gb = self._fit_test_ram_reserve_mib() / 1024.0
                    # 1.0 GB Safety Floor. We check > 0.0 to skip if psutil is missing (returns 0.0)
                    if 0.0 < live_ram_gb and live_ram_gb - reserve_gb < 1.0:
                         reserve_note = (f", {reserve_gb:.1f} GB of it needed by the per-layer embedding table "
                                         f"left on disk for this test" if reserve_gb else "")
                         self.left_panel.append_output(f"\n[RESOURCE GUARD] Post-load check failed: Only {live_ram_gb:.2f} GB RAM free{reserve_note} (Limit: 1.0 GB). Aborting.")
                         self.log_diagnostic(f"[DIAGNOSTICS] Post-load Resource Guard triggered. RAM: {live_ram_gb:.2f} GB")
                         self.wizard_error_details = {
                            'type': 'resource_guard',
                            'resource': 'ram',
                            'detected_mib': (live_ram_gb * 1024),
                            'limit_mib': 1024
                         }
                         self.unload_model()
                         return
                except Exception as e:
                    self.log_diagnostic(f"[DIAGNOSTICS] Resource check failed: {e}")
            # ---------------------------------------

            if self.wizard_is_benchmarking and self.wizard_current_is_viability_check == "ngl_testing":
                self._run_inference_stability_test()
            elif self.wizard_is_benchmarking and self.wizard_current_is_viability_check == "resource_probe":
                self.log_diagnostic("[DIAGNOSTICS] Resource Probe: Model loaded. Starting inference to heat up memory...")
                self._run_inference_stability_test()
            elif self.wizard_is_benchmarking and self.wizard_current_is_viability_check != "kv_probe":
                self.log_diagnostic("[DIAGNOSTICS] Calling _continue_wizard_benchmark().")
                self._continue_wizard_benchmark()
            elif self.left_panel.open_on_load_checkbox.isChecked():
                try:
                    host, port = self.server_listen_address or self.get_server_address_from_command()
                    url_to_open = f'http://{host}:{port}/'
                    webbrowser.open(url_to_open)
                    self.left_panel.open_on_load_checkbox.setChecked(False)
                except Exception as e:
                    self.left_panel.append_output(f"\n--- Could not open web browser: {e} ---")

    def _run_inference_stability_test(self):
        if self.wizard_awaiting_idle_signal: return
        self.left_panel.append_output("[WIZARD] Model loaded. Performing inference stability test...")
        self.log_diagnostic("[DIAGNOSTICS] Starting StabilityRequestWorker thread.")
        self.wizard_awaiting_idle_signal = True
        self.stability_thread = QThread()
        self.stability_worker = StabilityRequestWorker(self.wizard)
        self.stability_worker.moveToThread(self.stability_thread)
        self.stability_thread.started.connect(self.stability_worker.run)
        self.stability_worker.finished.connect(self.stability_thread.quit)
        self.stability_worker.finished.connect(self.stability_worker.deleteLater)
        self.stability_thread.finished.connect(self.stability_thread.deleteLater)
        self.stability_thread.start()

    def unload_model(self):
        if self.process:
            state = self.process.state()
            pid = self.process.processId()
            self.log_diagnostic(f"[DIAGNOSTICS] Unload requested. Process state={state}, PID={pid}")
            if state != QProcess.ProcessState.NotRunning:
                if IS_WINDOWS:
                    self.log_diagnostic("[DIAGNOSTICS] Unloading model via taskkill.")
                    kill_process_tree(pid)
                else:
                    self.log_diagnostic(f"[DIAGNOSTICS] Unloading model via kill (PID {pid}).")
                    import signal
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.kill()
                    self.process.waitForFinished(3000)

    def start_tuning_wizard(self):
        self.left_panel.show_output_view();
        self.left_panel.clear_output()
        self.left_panel.set_tuning_mode(True)  # TRANSFORM THE BUTTON
        self.left_panel.append_output("=" * 30 + " Starting System Analysis " + "=" * 30)
        self.analysis_results = None
        current_params = {p.key: p.value for p in self.right_panel.get_parameters()}
        # Block tuning wizard for NInfer models
        if is_ninfer_params(self.right_panel.get_parameters()):
            QMessageBox.information(self, "NInfer Model",
                                    "The Tuning Wizard is not available for NInfer models.\n\n"
                                    "NInfer uses a fixed optimized pipeline — configure parameters directly in the editor.")
            self._cancel_tuning_wizard()
            return
        model_path = current_params.get('-m', current_params.get('--model'))
        if "Executable" not in current_params or not model_path:
            QMessageBox.critical(self, "Prerequisite Missing",
                                 "Tuning requires the 'Executable' and a model path ('-m') to be set in the editor.");
            self._cancel_tuning_wizard()
            return
        # Start every run clean: a stale snapshot from a previous run (or another model!) must never be
        # offered as this run's result, and the original editor state is kept to restore on failure/cancel.
        self.best_params_snapshot = ""
        self._wizard_original_params = self.right_panel.get_parameters()
        self._wizard_was_dirty = self.is_dirty

        if "--jinja" not in current_params:
            self.left_panel.append_output("[INFO] --jinja flag not found. It will be added for the tuning process.")
            self.right_panel.add_parameter_row("--jinja", None)

        # Step 1: Snapshot editor state so wizard-driven populate() calls don't wipe it
        self._wizard_env_vars = self.right_panel.get_env_vars()
        self._wizard_llamacpp_dir = self.right_panel.get_llamacpp_dir()

        QApplication.processEvents()
        analyzer = SystemAnalyzer()
        analysis_generator = analyzer.run_analysis(model_path)
        final_results = {}
        try:
            while True:
                self.left_panel.append_output(next(analysis_generator))
                QApplication.processEvents()
        except StopIteration as e:
            final_results = e.value
        if not final_results:
            self.left_panel.append_output("\n[CRITICAL] System analysis failed. Cannot proceed with tuning.")
            self._cancel_tuning_wizard()
            return
        self.analysis_results = final_results
        summary = "\n" + "-" * 25 + " System & Model Summary " + "-" * 25
        summary += f"\nCPU Cores: {final_results.get('cpu_physical_cores', 'N/A')}"
        ram_info = final_results.get('ram', {})
        summary += f"\nTotal RAM:   {ram_info.get('used_gb', 'N/A')}/{ram_info.get('total_gb', 'N/A')} GB ({ram_info.get('free_gb', 'N/A')} GB Free)" if ram_info else "\nTotal RAM:   N/A"
        if final_results.get("gpus"):
            for gpu in final_results["gpus"]:
                vram_info = gpu.get('vram', {})
                summary += f"\nGPU {gpu['id']}: {gpu['name']} ({vram_info.get('used_gb', 'N/A')}/{vram_info.get('total_gb', 'N/A')} GB VRAM ({vram_info.get('free_gb', 'N/A')} GB Free))" if vram_info else f"\nGPU {gpu['id']}: {gpu['name']} (VRAM info not available)"
        else:
            summary += "\nGPUs: No compatible GPUs detected"
        summary += f"\nModel Size: {final_results.get('model_size_gb', 'N/A')} GB"
        if final_results.get('model_ple_gb'):
            summary += (f" for GPU + {final_results['model_ple_gb']} GB per-layer embeddings kept off the GPU "
                        f"(file: {final_results.get('model_file_size_gb', 'N/A')} GB)")
        summary += f"\nModel Arch: {final_results.get('model_architecture', 'N/A')}"
        summary += "\n" + "-" * 72
        self.left_panel.append_output(summary)
        QApplication.processEvents()

        

        

        final_params_list = self.right_panel.get_parameters()
        final_params_dict = {p.key: p.value for p in final_params_list}
        # Use the model's actual configured --host/--port (not a hardcoded default) so
        # the wizard's benchmark requests hit the right server.
        wizard_host, wizard_port = self.get_server_address_from_command()
        self.wizard = TuningWizard(self.analysis_results, final_params_dict,
                                   host=wizard_host, port=wizard_port,
                                   llamacpp_dir=self.right_panel.get_llamacpp_dir() or self.llamacpp_dir)
        self.wizard_generator = self.wizard.run_tuning_wizard()
        self._advance_wizard()

    def _setup_benchmark_timer(self):
        if self.benchmark_timeout_timer is None:
            self.benchmark_timeout_timer = QTimer(self)
            self.benchmark_timeout_timer.setSingleShot(True)
            self.benchmark_timeout_timer.timeout.connect(self._check_benchmark_timeout)

    def _continue_wizard_benchmark(self):
        self.wizard_timer.stop()
        self.left_panel.append_output(
            f"[WIZARD] Benchmarking via API: 1 warm-up + {self.wizard.BENCHMARK_RUNS} runs of "
            f"{self.wizard.BENCHMARK_MAX_TOKENS} tokens (prompt cache disabled)...")
        self.log_diagnostic("[DIAGNOSTICS] Starting ApiRequestWorker thread.")
        self.wizard_tps_results.clear()
        self._benchmark_result_pending = True
        self.thread = QThread()
        self.worker = ApiRequestWorker(self.wizard)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.result.connect(self._on_api_benchmark_result)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()
        self._setup_benchmark_timer();
        timeout = getattr(self, 'wizard_current_timeout', 300000)
        self.left_panel.append_output(f"[WIZARD] Setting benchmark timeout to {timeout / 1000:.0f} seconds.")
        self.benchmark_timeout_timer.start(timeout)

    def _on_api_benchmark_result(self, result):
        """Receives the API timing summary from ApiRequestWorker (runs on the GUI thread)."""
        if not getattr(self, '_benchmark_result_pending', False) or not self.wizard_is_benchmarking:
            return  # Arrived after a timeout/cancel; already handled.
        self._benchmark_result_pending = False
        if result.get('success'):
            label = getattr(self, 'wizard_benchmark_label', '')
            acc = result.get('draft_acceptance')
            self.left_panel.append_output(
                f"[WIZARD] Measured: TG {result['avg_tps']:.2f} t/s | PP {result.get('pp_tps', 0.0):.1f} t/s"
                + (f" | draft acceptance {acc * 100:.0f}%" if acc is not None else "")
                + f" (median of {result.get('runs', 0)} runs)")
            cli_info = self.get_cli_info()
            benchmark_history.append_record({
                'source': 'tuning-wizard',
                'label': label,
                'model': self.right_panel.get_model_name(),
                'build': cli_info.build_label if cli_info else '',
                'command': self.command_builder.build(self.right_panel.get_parameters()),
                'tg_tps': round(result['avg_tps'], 2),
                'pp_tps': round(result.get('pp_tps', 0.0), 1),
                'draft_acceptance': round(acc, 3) if acc is not None else None,
                'prompt_tokens': result.get('prompt_tokens'),
            })
            # VRAM while the server is still loaded: the sweep rejects candidates (f16 KV, larger -ub or MoE
            # cache...) that leave a GPU under the user's free-VRAM floor.
            try:
                result['vram'] = SystemAnalyzer().get_live_vram_usage()
            except Exception as e:
                self.log_diagnostic(f"[DIAGNOSTICS] VRAM capture after benchmark failed: {e}")
        self._handle_benchmark_result(result)

    # --- Load phase: progress watchdog instead of a wall-clock timeout ---
    def _start_wizard_load_phase(self, step_timeout_ms):
        """Starts watching a wizard launch. The step timeout only starts once the model has loaded:
        llama-server is silent while it copies weights, and a slow disk can take many minutes."""
        self._setup_benchmark_timer()
        self.benchmark_timeout_timer.stop()
        self._stop_load_watchdog()
        self._wizard_step_timeout_ms = step_timeout_ms
        if self.process is None:
            # load_model() bailed out before starting anything: keep the old plain timeout
            self.benchmark_timeout_timer.start(step_timeout_ms)
            return
        self._activity_probe = load_watchdog.ProcessActivityProbe(self.process.processId())
        self._load_watchdog = load_watchdog.LoadWatchdog()
        self._load_watchdog.tick(self._activity_probe.sample(), self._wizard_output_count)  # baseline
        self.left_panel.append_output(
            f"[WIZARD] Waiting for the model to load (watched for disk/CPU activity: stops after "
            f"{load_watchdog.STALL_SECONDS} s without activity or "
            f"{load_watchdog.MAX_LOAD_SECONDS // 60} min in total). "
            f"Test timeout once loaded: {step_timeout_ms / 1000:.0f} s.")
        self.load_watchdog_timer.start()

    def _end_wizard_load_phase(self):
        """Model loaded: stop the watchdog and start the step timeout."""
        if self._load_watchdog is None:
            return
        elapsed = self._load_watchdog.elapsed()
        self._stop_load_watchdog()
        if elapsed >= 30:
            self.left_panel.append_output(f"[WIZARD] Model loaded in {load_watchdog.format_duration(elapsed)}.")
        self._setup_benchmark_timer()
        self.benchmark_timeout_timer.start(self._wizard_step_timeout_ms or 120000)

    def _stop_load_watchdog(self):
        self.load_watchdog_timer.stop()
        self._load_watchdog = None
        self._activity_probe = None

    def _on_load_watchdog_tick(self):
        watchdog = self._load_watchdog
        if watchdog is None or self.process is None or not self.wizard_is_benchmarking:
            self._stop_load_watchdog()
            return
        state = watchdog.tick(self._activity_probe.sample(), self._wizard_output_count)
        if state == watchdog.OK:
            if watchdog.should_report():
                activity = ("server active" if watchdog.measurable
                            else "activity not measurable: install psutil")
                self.left_panel.append_output(
                    f"[WIZARD] Still loading the model: {load_watchdog.format_duration(watchdog.elapsed())} "
                    f"elapsed ({activity}).")
            return
        self._stop_load_watchdog()
        if state == watchdog.STALLED:
            msg = (f"[WIZARD ERROR] Model load stalled: no disk, CPU or log activity for "
                   f"{load_watchdog.format_duration(watchdog.idle_for())}.")
            details = {'type': 'load_stalled'}
        else:
            msg = (f"[WIZARD ERROR] Model load still running after "
                   f"{load_watchdog.format_duration(watchdog.elapsed())}; giving up on this step.")
            details = {'type': 'load_timeout'}
        self.log_diagnostic(f"[DIAGNOSTICS] Load watchdog: {details['type']}")
        self._fail_wizard_step(msg, details)

    def _check_benchmark_timeout(self):
        if self.wizard_is_benchmarking:
            msg = None
            if self.wizard_current_is_viability_check == "layer_extraction":
                msg = "[WIZARD ERROR] Timed out waiting for model metadata."
            elif self.wizard_current_is_viability_check == "ngl_testing":
                msg = "[WIZARD INFO] Inference test timed out after the model loaded, assuming failure."
            elif not self.wizard_current_is_viability_check:
                msg = "[WIZARD ERROR] Benchmark timed out."
            self._fail_wizard_step(msg or "[WIZARD ERROR] Step timed out.", None)

    def _fail_wizard_step(self, log_msg, error_details):
        """Ends the current wizard step as failed (timeout, stalled load)."""
        if self.benchmark_timeout_timer:
            self.benchmark_timeout_timer.stop()
        if error_details and self.wizard_current_is_viability_check and self.wizard_error_details is None:
            self.wizard_error_details = error_details
        if not self.wizard_current_is_viability_check:
            self._benchmark_result_pending = False
            error = 'Model load stalled' if error_details else 'Benchmark timed out'
            self._handle_benchmark_result({'success': False, 'error': error})
        else:
            # layer extraction / NGL test / probes: process_finished reports the failure to the wizard
            self.unload_model()
        self.left_panel.append_output(log_msg)

    def _handle_benchmark_result(self, result):
        if self.benchmark_timeout_timer and self.benchmark_timeout_timer.isActive(): self.benchmark_timeout_timer.stop()
        log_msg = f"[WIZARD] Benchmark step finished. Average TPS: {result.get('avg_tps', 0.0):.2f}"
        self.left_panel.append_output(log_msg)
        self.unload_model()
        unload_timer = QTimer(self)

        def on_unload_complete():
            self.wizard_is_benchmarking = False
            self._advance_wizard(result)
            unload_timer.stop()

        unload_timer.timeout.connect(lambda: None if self.process is not None else on_unload_complete())
        unload_timer.start(250)

    def _finish_tuning_wizard(self):
        self.log_diagnostic("[DIAGNOSTICS] Wizard generator finished. Cleaning up.")
        self.wizard_timer.stop()
        self.wizard_generator = None
        self.wizard_is_benchmarking = False
        self.left_panel.set_tuning_mode(False)
        self.update_button_states()
        if self.best_params_snapshot:
            best = getattr(self.wizard, 'best_config', {}) if self.wizard else {}
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Tuning Complete")
            box.setText(f"Best configuration found: {best.get('tps', 0.0):.2f} t/s generation.\n\n"
                        "Save it to the models file?")
            box.setInformativeText(self._best_params_command())
            save_btn = box.addButton("Save to Models File", QMessageBox.ButtonRole.AcceptRole)
            apply_btn = box.addButton("Apply to Editor Only", QMessageBox.ButtonRole.ActionRole)
            box.addButton("Discard", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(save_btn)
            box.exec()
            if box.clickedButton() == save_btn:
                self._apply_best_params_to_editor()
                self.save_parameters()
                self.left_panel.append_output("[WIZARD] Best configuration saved to the models file.")
            elif box.clickedButton() == apply_btn:
                self._apply_best_params_to_editor()
                self.right_panel._mark_as_dirty()
                self.left_panel.append_output("[WIZARD] Best configuration applied to the editor (not saved yet).")
            else:
                self._restore_original_params()
                self.left_panel.append_output("[WIZARD] Result discarded. Original configuration restored.")
        else:
            # Failed/aborted run: don't leave the editor full of probe values (-ngl 1, -c 4096, ...)
            self._restore_original_params()
            self.left_panel.append_output("[WIZARD] Tuning did not produce a result. Original configuration restored.")

        # Step 4: Clean up snapshot so stale values don't leak into future runs
        self._cleanup_wizard_snapshots()

    def _cleanup_wizard_snapshots(self):
        for attr in ('_wizard_env_vars', '_wizard_llamacpp_dir', '_wizard_original_params', '_wizard_was_dirty'):
            if hasattr(self, attr):
                delattr(self, attr)

    # Settings the wizard only needs while probing; the saved command keeps the user's own value.
    _WIZARD_ONLY_FLAGS = ('-lv', '--verbosity', '--log-verbosity')

    def _best_params_list(self):
        """The best snapshot with wizard-only probe flags reverted to the user's original values."""
        params = self.command_builder.parse(self.best_params_snapshot)
        original = {p.key: p.value for p in getattr(self, '_wizard_original_params', [])}
        result = []
        for p in params:
            if p.key in self._WIZARD_ONLY_FLAGS:
                if p.key not in original:
                    continue
                p = Parameter(p.key, original[p.key])
            result.append(p)
        return result

    def _best_params_command(self):
        return self.command_builder.build(self._best_params_list())

    def _apply_best_params_to_editor(self):
        self.right_panel.populate(
            self._best_params_list(),
            self.right_panel.get_model_name(),
            getattr(self, '_wizard_env_vars', self.right_panel.get_env_vars()),
            getattr(self, '_wizard_llamacpp_dir', self.right_panel.get_llamacpp_dir()),
        )

    def _restore_original_params(self):
        original = getattr(self, '_wizard_original_params', None)
        if not original:
            return
        self.right_panel.populate(
            original,
            self.right_panel.get_model_name(),
            getattr(self, '_wizard_env_vars', self.right_panel.get_env_vars()),
            getattr(self, '_wizard_llamacpp_dir', self.right_panel.get_llamacpp_dir()),
        )
        if getattr(self, '_wizard_was_dirty', False):
            self.right_panel._mark_as_dirty()

    def _update_editor_params(self, params_to_update):
        current_params_list = self.right_panel.get_parameters()
        params_dict = {p.key: p.value for p in current_params_list}
        for param, value in params_to_update.items():
            if value == 'REMOVE':
                if param in params_dict: del params_dict[param]
            else:
                params_dict[param] = value
        updated_params_list = [Parameter(k, v) for k, v in params_dict.items()]
        self.right_panel.populate(
            updated_params_list,
            self.right_panel.get_model_name(),
            getattr(self, '_wizard_env_vars', self.right_panel.get_env_vars()),
            getattr(self, '_wizard_llamacpp_dir', self.right_panel.get_llamacpp_dir()),
        )
        QApplication.processEvents()

    def _restore_params_from_snapshot(self):
        if not self.best_params_snapshot: return
        command_parts = self.command_builder.parse(self.best_params_snapshot)
        self.right_panel.populate(
            command_parts,
            self.right_panel.get_model_name(),
            getattr(self, '_wizard_env_vars', self.right_panel.get_env_vars()),
            getattr(self, '_wizard_llamacpp_dir', self.right_panel.get_llamacpp_dir()),
        )