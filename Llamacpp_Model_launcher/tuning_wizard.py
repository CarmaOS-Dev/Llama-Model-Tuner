# Llamacpp_Model_launcher/tuning_wizard.py

import time
import statistics
import requests
import re
import math
from Llamacpp_Model_launcher.parameters_db import BENCHMARK_PROMPT
from Llamacpp_Model_launcher.core.platform_utils import IS_MACOS
from Llamacpp_Model_launcher.core.gguf_reader import get_model_features
from Llamacpp_Model_launcher.core import fit_params, llama_cli

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class TuningWizard:
    """Acts as the 'brain' for the tuning process. It decides what to test and yields high-level commands to the UI."""

    # --- CONFIGURATION ---
    MATH_ESTIMATION_SAFETY_MARGIN = 0.35
    SYSTEM_SAFETY_BUFFER_GB = 0.5
    BENCHMARK_RUNS = 3
    BENCHMARK_MAX_TOKENS = 256
    # A sweep candidate must beat the current best by this factor to be adopted (filters run-to-run noise).
    SWEEP_MIN_GAIN = 1.02
    # Phase 4: times the context search may resume doubling after a binary-search refinement
    MAX_REFINEMENT_RESUMES = 2
    MOE_CACHE_DIMENSION = 'MoE expert cache'
    MOE_CACHE_CANDIDATES_MIB = (512, 1024, 2048, 4096)
    # Dimensions whose candidates use more memory one after another: stop at the first OOM.
    _ASCENDING_MEMORY_DIMENSIONS = {MOE_CACHE_DIMENSION}

    def __init__(self, analysis_results, initial_params, host='127.0.0.1', port=None, llamacpp_dir=None):
        self.analysis = analysis_results
        self.initial_params = initial_params
        self.ensure_safe_overhead = True  # Default to True until user chooses
        # Free VRAM (MiB) to keep on EACH GPU / free RAM (MiB). Replaced by the user's values.
        self.vram_floor_mb = 600
        self.ram_floor_mb = 1024
        # Enforced on every load test once the user confirms the safety settings (not during probes)
        self._enforce_vram_floor = False
        self.best_config = {'params': {}, 'tps': 0.0}
        self.primary_gpu_id = 0  # Will be updated by user choice
        self.base_params = {}  # Will be built dynamically
        # Server address to benchmark against. Must reflect the model's actual --host/--port,
        # otherwise benchmark requests silently target the wrong server. The caller resolves the
        # build's default port (9931 since llama.cpp v0.7.0, 8080 before); 8080 is only a last resort.
        self.host = host or '127.0.0.1'
        self.port = port or '8080'
        # Used to run llama-fit-params (fast, metadata-only memory estimates)
        self.llamacpp_dir = llamacpp_dir

    def _calculate_dynamic_timeout(self, test_type='benchmark'):
        """Calculates a dynamic timeout in milliseconds based on model size."""
        if test_type in ['metadata', 'probe']:
            return 60 * 1000

        model_size_gb = self.analysis.get('model_size_gb', 15.0)
        if not isinstance(model_size_gb, (int, float)) or model_size_gb <= 0:
            model_size_gb = 15.0

        if test_type == 'benchmark':
            # Load time + 1 warm-up + BENCHMARK_RUNS generations of BENCHMARK_MAX_TOKENS tokens
            base_ms = 120 * 1000
        else:
            base_ms = 45 * 1000

        per_gb_ms = 12 * 1000 if test_type == 'benchmark' else 10 * 1000
        calculated_timeout = base_ms + (model_size_gb * per_gb_ms)
        min_timeout_ms = 60 * 1000
        max_timeout_ms = 20 * 60 * 1000
        return int(max(min_timeout_ms, min(calculated_timeout, max_timeout_ms)))

    # --- CORE REUSABLE LOGIC GENERATOR ---
    def _run_test_with_ts_balancing(self, params_to_test, timeout_ms, max_retries=50):
        """
        Runs a test cycle with built-in Tensor Split (-ts) balancing logic.
        Handles OOM, Resource Guard, and Saturation (Ping-Pong) detection with Midpoint Refinement.
        Returns dict: {success: bool, params: dict, reason: str, error_details: dict}
        """
        current_params = params_to_test.copy()
        last_failing_device = -1
        last_ts_vals = None  # Store previous split for midpoint calculation
        ping_pong_count = 0
        max_midpoint_refinements = 8

        for attempt in range(max_retries):
            # 1. Update and Test
            yield {'action': 'update_params', 'params': {**self.base_params, **current_params}}
            result = yield {'action': 'test_ngl_value', 'timeout_ms': timeout_ms}

            if result['success']:
                vram_info = result.get('last_loaded_vram')
                # The free-VRAM floor applies to EACH GPU holding part of the model. A load that
                # leaves one GPU under it is treated like an OOM on that GPU, so the -ts balancing
                # below moves load to a GPU that still has room above its own floor.
                deficits = {}
                if self._enforce_vram_floor and vram_info:
                    split_gpus = self._ts_gpu_ids(current_params)
                    if split_gpus:
                        deficits = self._vram_floor_deficits(vram_info, split_gpus)
                if not deficits:
                    # Capture VRAM telemetry for prediction logic
                    if vram_info:
                        self.last_successful_vram_info = vram_info
                    return {'success': True, 'params': current_params, 'reason': 'success', 'error_details': None}

                failing_gpu = max(deficits, key=deficits.get)
                free_desc = ' | '.join(f"GPU {gid}: {free:.0f} MiB free"
                                       for gid, free in sorted(self._gpu_free_mib(vram_info).items()))
                yield {'action': 'log',
                       'message': f"  > Loaded, but GPU {failing_gpu} is {deficits[failing_gpu]:.0f} MiB under the "
                                  f"{self._vram_floor_mib():.0f} MiB per-GPU VRAM floor ({free_desc})."}
                error_details = {'type': 'vram_floor', 'device_id': failing_gpu,
                                 'size_mib': deficits[failing_gpu]}
            else:
                # 2. Analyze Failure
                error_details = result.get('error_details') or {}

            if error_details.get('type') == 'resource_guard':
                return {'success': False, 'params': current_params, 'reason': 'resource_guard',
                        'error_details': error_details}

            failing_device = error_details.get('device_id', -1)
            if failing_device == -1 or '-ts' not in current_params:
                return {'success': False, 'params': current_params, 'reason': 'oom_unbalanceable',
                        'error_details': error_details}
            # OOM messages and telemetry name the CUDA device; -ts is indexed by its position in
            # --device (e.g. '--device CUDA1,CUDA0' puts CUDA1 at position 0).
            failing_idx = self._ts_pos(failing_device)
            if failing_idx < 0:
                return {'success': False, 'params': current_params, 'reason': 'oom_unbalanceable',
                        'error_details': error_details}

            # 3. TS Balancing Logic
            try:
                ts_vals = [float(x) for x in current_params['-ts'].split(',')]
                if len(ts_vals) < 2:
                    return {'success': False, 'params': current_params, 'reason': 'oom_single_gpu_ts',
                            'error_details': error_details}

                primary_idx = self._ts_pos(self.primary_gpu_id)
                if not 0 <= primary_idx < len(ts_vals) or failing_idx >= len(ts_vals):
                    return {'success': False, 'params': current_params, 'reason': 'oom_unbalanceable',
                            'error_details': error_details}
                sec_idx = next((i for i in range(len(ts_vals)) if i != primary_idx), -1)
                if sec_idx == -1:
                    return {'success': False, 'params': current_params, 'reason': 'oom_no_secondary',
                            'error_details': error_details}

                # Step 3: Adaptive step size based on GPU asymmetry
                gpus = self.analysis.get('gpus', [])
                gpu_vram_totals = [g.get('vram', {}).get('total_gb', 0) for g in gpus]
                if gpu_vram_totals and sum(gpu_vram_totals) > 0:
                    smaller_gpu_frac = min(gpu_vram_totals) / sum(gpu_vram_totals)
                    ts_step = max(0.005, min(0.02, smaller_gpu_frac * 0.15))
                else:
                    ts_step = 0.02
                min_split = 0.005
                # A missed VRAM floor has a known size: move enough of the model in one step
                if error_details.get('type') == 'vram_floor' and error_details.get('size_mib'):
                    model_mib = self.analysis.get('model_size_gb', 0) * 1024
                    if model_mib > 0:
                        ts_step = min(0.15, max(ts_step, (error_details['size_mib'] + 128) / model_mib))

                # Step 1: Diagnostic logging — log -ts values and OOM device every attempt
                yield {'action': 'log', 'message': f"  > [TS diag] Attempt {attempt+1}: -ts={current_params['-ts']}, OOM device=CUDA{failing_device} (-ts position {failing_idx})", }

                adjusted = False

                # Check for Saturation (Ping-Pong)
                is_ping_pong = False
                if failing_idx == primary_idx and last_failing_device != -1 and last_failing_device != primary_idx:
                    is_ping_pong = True
                elif failing_idx != primary_idx and last_failing_device == primary_idx:
                    is_ping_pong = True

                if is_ping_pong:
                    ping_pong_count += 1
                    # Step 2: Real midpoint refinement instead of instant saturation
                    if last_ts_vals is not None and ping_pong_count <= max_midpoint_refinements:
                        gap = max(abs(ts_vals[i] - last_ts_vals[i]) for i in range(len(ts_vals)))
                        if gap >= 0.005:
                            # Compute midpoint between current and last split
                            mid_ts_vals = [(ts_vals[i] + last_ts_vals[i]) / 2 for i in range(len(ts_vals))]
                            yield {'action': 'log',
                                   'message': f"  > Ping-pong detected (round {ping_pong_count}). Trying midpoint: {','.join([f'{x:.3f}' for x in mid_ts_vals])}",}
                            ts_vals = mid_ts_vals
                            current_params['-ts'] = ",".join([f"{x:.3f}" for x in ts_vals])
                            last_failing_device = failing_idx
                            last_ts_vals = None  # Reset so next ping-pong compares against this midpoint
                            continue
                        else:
                            yield {'action': 'log',
                                   'message': f"  > Ping-pong gap too small ({gap:.4f}). True saturation reached.",}

                    # Step 1: Log full per-GPU VRAM snapshot on saturation
                    vram_snapshot = ''
                    if hasattr(self, 'last_successful_vram_info') and self.last_successful_vram_info:
                        parts = [f"GPU {gid}: {((info['total_gb'] - info['used_gb']) * 1024):.0f} MiB free"
                                 for gid, info in self.last_successful_vram_info.items()]
                        vram_snapshot = ' | '.join(parts)
                        yield {'action': 'log', 'message': f"  > [TS diag] VRAM at saturation: {vram_snapshot}",}

                    return {'success': False, 'params': current_params, 'reason': 'saturation',
                            'error_details': error_details}

                # Save state before modification
                last_ts_vals = list(ts_vals)
                last_failing_device = failing_idx  # -ts position

                # Apply Standard Adjustment
                if failing_idx == primary_idx:
                    if ts_vals[primary_idx] > min_split:
                        diff = min(ts_step, ts_vals[primary_idx] - min_split)
                        ts_vals[primary_idx] -= diff
                        ts_vals[sec_idx] += diff
                        adjusted = True
                        yield {'action': 'log', 'message': f"  > Primary OOM. Shifting {diff:.3f} load to Secondary."}
                else:
                    if ts_vals[failing_idx] > min_split:
                        diff = min(ts_step, ts_vals[failing_idx] - min_split)
                        ts_vals[failing_idx] -= diff
                        ts_vals[primary_idx] += diff
                        adjusted = True
                        yield {'action': 'log',
                               'message': f"  > Device CUDA{failing_device} OOM. Shifting {diff:.3f} load to Primary "
                                          f"(CUDA{self.primary_gpu_id})."}

                if adjusted:
                    current_params['-ts'] = ",".join([f"{x:.3f}" for x in ts_vals])
                    continue
                else:
                    return {'success': False, 'params': current_params, 'reason': 'ts_limit_reached',
                            'error_details': error_details}

            except ValueError:
                return {'success': False, 'params': current_params, 'reason': 'ts_parse_error',
                        'error_details': error_details}

        return {'success': False, 'params': current_params, 'reason': 'retries_exhausted', 'error_details': None}

    # --- MAIN DISPATCHER ---
    def run_tuning_wizard(self):
        """The main generator that dispatches tasks based on user choices."""
        yield {'action': 'log', 'message': "\n" + "=" * 25 + " Starting Tuning Wizard " + "=" * 25}

        # Memory mapping flags were merged into --load-mode (-lm) in recent llama.cpp builds;
        # --no-mmap/--mlock now make llama-server refuse to start. Keep the user's mode if set.
        current_load_mode = self.initial_params.get('-lm') or self.initial_params.get('--load-mode')
        proposed_optimizations = [
            {'id': 'np_1', 'label': 'Set Parallel Sequences to 1 (-np 1)', 'checked': True,
             'params': {'-np': '1'}},
            {'id': 'fit_off', 'label': 'Disable Automatic Fitting (-fit off, the wizard does the fitting)', 'checked': True,
             'params': {'-fit': 'off'}},
            {'id': 'flash_attn', 'label': 'Enable Flash Attention (--flash-attn on)', 'checked': True,
             'params': {'--flash-attn': 'on'}},
            {'id': 'load_mode',
             'label': (f'Keep Load Mode (-lm {current_load_mode})' if current_load_mode
                       else 'Load Without Memory Mapping (-lm none)'), 'checked': True,
             'params': {'-lm': current_load_mode or 'none', '--load-mode': 'REMOVE',
                        '--no-mmap': 'REMOVE', '--mlock': 'REMOVE'}},
            {'id': 'kv_cache_q8', 'label': 'Enable 8-bit KV Cache (-ctk/-ctv q8_0)', 'checked': True,
             'params': {'-ctk': 'q8_0', '-ctv': 'q8_0'}},
            {'id': 'no_warmup', 'label': 'Disable Server Warmup (--no-warmup)', 'checked': True,
             'params': {'--no-warmup': None, '--warmup': 'REMOVE'}},
        ]

        # --- GGUF metadata (instant, no server launch) ---
        model_path_raw = self.initial_params.get('-m', self.initial_params.get('--model', ''))
        features = get_model_features(model_path_raw) if model_path_raw else None
        self.analysis['model_has_mtp'] = bool(features and features.has_mtp)
        self.analysis['model_is_moe'] = bool(features and features.is_moe)
        if features and features.is_valid:
            yield {'action': 'log', 'message': f"> GGUF: architecture '{features.architecture}', "
                                               f"{features.block_count} blocks, "
                                               f"{features.expert_count or 'no'} experts, "
                                               f"MTP layers: {features.mtp_layers}"}
        has_spec_type = '--spec-type' in self.initial_params
        if self.analysis['model_has_mtp'] and not has_spec_type and not (
                '-md' in self.initial_params or '--model-draft' in self.initial_params):
            yield {'action': 'log', 'message': "> Model has Multi-Token-Prediction layers. Proposing MTP speculative decoding."}
            proposed_optimizations.append(
                {'id': 'mtp', 'label': 'Enable MTP Speculative Decoding (--spec-type draft-mtp, 3 tokens)',
                 'checked': True, 'params': {'--spec-type': 'draft-mtp', '--spec-draft-n-max': '3'}})

        # Check for gpt-oss and VRAM fit
        model_path = self.initial_params.get('-m', self.initial_params.get('--model', '')).lower()
        if 'gpt-oss' in model_path:
            gpus = self.analysis.get('gpus', [])
            total_free_vram = sum(gpu.get('vram', {}).get('free_gb', 0) for gpu in gpus)
            model_size = self.analysis.get('model_size_gb', 0)
            if total_free_vram > (model_size + 1.5):
                for opt in proposed_optimizations:
                    if opt['id'] == 'kv_cache_q8':
                        opt['checked'] = False
                        yield {'action': 'log', 'message': "> GPT-OSS fits in VRAM: Unchecking 8-bit KV cache."}
                        break

        has_draft_model = '-md' in self.initial_params or '--model-draft' in self.initial_params
        if has_draft_model:
            yield {'action': 'log', 'message': "> Draft model detected. Proposing speculative decoding optimizations."}
            proposed_optimizations.extend(self._draft_model_optimizations())

        yield {'action': 'log', 'message': "\n[PHASE 1] Extracting Model Metadata..."}
        extraction_params = {'--no-warmup': None, '-ngl': '1', '-c': '4096', '-lv': '4'}
        yield {'action': 'update_params', 'params': extraction_params}

        metadata_timeout = self._calculate_dynamic_timeout('metadata')
        try:
            metadata_result = yield {'action': 'extract_layer_count', 'timeout_ms': metadata_timeout}
        except Exception as e:
            yield {'action': 'log', 'message': f"[CRITICAL ERROR] Exception during Phase 1 yield: {e}"}
            return

        if not metadata_result.get('success'):
            yield {'action': 'log', 'message': "[CRITICAL] Could not determine all model metadata. Halting."}
            return

        # Defensive assignment
        try:
            
            # --- NEW: Re-check for Draft Model (in case user added it via prompt) ---
            if '-md' in self.initial_params or '--model-draft' in self.initial_params:
                # Check if draft opts are already in the list to avoid duplicates
                if not any(opt['id'] == 'draft_offload' for opt in proposed_optimizations):
                    yield {'action': 'log', 'message': "> Draft model detected (via prompt). Adding speculative decoding optimizations."}
                    proposed_optimizations[:] = [o for o in proposed_optimizations if o['id'] != 'mtp']
                    proposed_optimizations.extend(self._draft_model_optimizations())
                    has_draft_model = True
            self.analysis['model_layers'] = metadata_result.get('layers', 0)
            self.analysis['model_max_context'] = metadata_result.get('max_context', 32768)
            self.analysis['proposed_optimizations'] = proposed_optimizations

            # --- NEW: Truth-based Architecture Override ---
            if metadata_result.get('is_moe'):
                self.analysis['model_architecture'] = 'Mixture of Experts (MoE)'
                yield {'action': 'log', 'message': "> Log analysis confirmed Mixture of Experts (MoE) architecture."}
            elif metadata_result.get('is_qwen3vl'):
                 yield {'action': 'log', 'message': "> Log analysis confirmed Qwen3-VL architecture."}

            # Reorder GPU list (with error handling)
            ground_truth_gpus = metadata_result.get('gpus', [])
            yield from self._reorder_gpu_list(ground_truth_gpus)

        except Exception as e:
            yield {'action': 'log', 'message': f"[CRITICAL ERROR] Processing Phase 1 results failed: {e}"}
            return

        # --- PROBE LOGIC (Moved before UI) ---
        yield {'action': 'log', 'message': "\n[PHASE 2] Probing KV Cache Cost..."}
        # Fast path: llama-fit-params computes the allocation from the GGUF metadata in ~1-3 s,
        # instead of loading the whole model into a server.
        fit_kv = None
        if fit_params.find_executable(self.llamacpp_dir):
            fit_kv = fit_params.estimate_kv_cost(self.llamacpp_dir, self.initial_params)
            suggestion = fit_params.fit_suggestion(
                self.llamacpp_dir, self.initial_params,
                self.initial_params.get('-ctk', self.initial_params.get('--cache-type-k')),
                self.initial_params.get('-ctv', self.initial_params.get('--cache-type-v')))
            if suggestion:
                self.analysis['fit_suggestion'] = suggestion
                yield {'action': 'log', 'message': "> llama.cpp fit suggestion: " +
                       ' '.join(f"{k} {v}" if v is not None else k for k, v in suggestion.items())}
        if fit_kv:
            self.analysis['kv_mb_per_token'], self.analysis['kv_fixed_mib'] = fit_kv
            yield {'action': 'log', 'message': f"> KV cost via llama-fit-params: {fit_kv[0]:.4f} MB/token "
                                               f"(+{fit_kv[1]:.0f} MiB fixed state)."}
        else:
            probe_ngl = self._calculate_safe_probe_ngl()
            # Force f16 to get a clean baseline for the dynamic UI logic. -np 1 keeps the KV
            # layout deterministic now that llama-server defaults to an automatic slot count.
            params_probe = {'-ngl': probe_ngl, '-c': '4096', '-ctk': 'f16', '-ctv': 'f16', '-lv': '4', '-np': '1'}
            yield {'action': 'update_params', 'params': params_probe}
            timeout = self._calculate_dynamic_timeout('probe')
            yield {'action': 'probe_kv_stats', 'timeout_ms': timeout}

        kv_mb_per_token = self.analysis.get('kv_mb_per_token', 0.0)
        if kv_mb_per_token > 0:
            yield {'action': 'log',
                   'message': f"> Probe successful. Baseline (f16) KV Cost: {kv_mb_per_token:.4f} MB/token."}
        else:
            yield {'action': 'log', 'message': "> Probe failed to capture KV stats. Estimation will be less accurate."}

        # --- SHOW UI ---
        user_choices = yield {'action': 'show_summary_view', 'data': self.analysis}

        # Update Safety Preference based on UI checkbox
        self.ensure_safe_overhead = user_choices.get('ensure_safe_overhead', True)

        # Update safe overhead values from user input (in MB)
        self.vram_floor_mb = user_choices.get('vram_floor_mb', 600)
        self.ram_floor_mb = user_choices.get('ram_floor_mb', 1024)
        self._enforce_vram_floor = self.ensure_safe_overhead and self._vram_floor_mib() > 0
        if self.ensure_safe_overhead:
            yield {'action': 'log', 'message': f"> Safe overhead: VRAM >= {self.vram_floor_mb}MB free on EACH GPU, "
                                               f"RAM >= {self.ram_floor_mb}MB"}
        else:
            yield {'action': 'log', 'message': "> Safe overhead disabled: no free VRAM/RAM floor enforced."}

        self.base_params = user_choices.get('selected_optimizations', {})
        yield {'action': 'log',
               'message': f"User settings received. Using base optimizations: {list(self.base_params.keys())}"}

        self.primary_gpu_id = user_choices.get('primary_gpu_id', self._get_best_gpu_id())
        yield {'action': 'log', 'message': f"> User selected Device {self.primary_gpu_id} as the primary GPU."}

        is_multi_gpu = len(self.analysis.get('gpus', [])) > 1
        if is_multi_gpu:
            # -mg is a position in the --device list, not a CUDA id
            self.base_params['-mg'] = str(max(0, self._ts_pos(self.primary_gpu_id)))

        is_dense_model = self.analysis.get('model_architecture') != 'Mixture of Experts (MoE)'
        if is_multi_gpu and is_dense_model and has_draft_model and not IS_MACOS:
            self.base_params['-devd'] = f'CUDA{self.primary_gpu_id}'
            yield {'action': 'log',
                   'message': f"> Pinning draft model to primary GPU with --device-draft {self.base_params['-devd']}."}

        if 'gpt-oss' in model_path:
            self.base_params['--chat-template-kwargs'] = '{"reasoning_effort": "medium"}'

        # Phases 1-2 wrote probe values into the editor (-c 4096, -np 1, f16 KV, --no-warmup, -lv 4).
        # Put the user's own values back for everything the selected optimizations do not set,
        # otherwise unchosen probe values end up in the saved configuration.
        yield {'action': 'update_params', 'params': self._probe_value_resets(user_choices.get('maximize_context'))}

        # --- SAFETY CLAMPING & RESOLUTION (Internal Global Ceiling Check) ---
        user_target_context = user_choices.get('target_context', -1)
        model_max_ctx = int(self.analysis.get('model_max_context', 32768))

        # 1. Resolve "Auto / Max" setting (-1) to a concrete number
        if user_target_context == -1:
            user_target_context = model_max_ctx

        if kv_mb_per_token > 0:
            # Determine cost based on selected optimization
            is_q8 = self.base_params.get('-ctk') == 'q8_0'
            current_kv_cost = kv_mb_per_token * (0.55 if is_q8 else 1.0)

            # --- REVISED BUFFER LOGIC ---
            SAFETY_BUFFER_GB = 0.1
            is_draft = 'draft_offload' in user_choices.get('selected_optimizations', {}) or '-md' in self.initial_params
            if is_draft:
                SAFETY_BUFFER_GB += 0.5

            MODEL_SIZE_GB = self.analysis.get('model_size_gb', 0)
            strategy = user_choices.get('offload_strategy')

            # Re-calculate available memory based on the STRATEGY CHOSEN
            total_available_mem_gb = 0
            gpus = self.analysis.get('gpus', [])
            ram_free_gb = self.analysis.get('ram', {}).get('free_gb', 0)

            if strategy == 'single_gpu':
                for gpu in gpus:
                    if gpu['id'] == self.primary_gpu_id:
                        total_available_mem_gb = gpu.get('vram', {}).get('free_gb', 0)
                        break
            elif strategy == 'multi_vram':
                total_available_mem_gb = sum(g.get('vram', {}).get('free_gb', 0) for g in gpus)
            else:  # multi_cpu
                vram_free_gb = sum(g.get('vram', {}).get('free_gb', 0) for g in gpus)
                total_available_mem_gb = vram_free_gb + ram_free_gb

            required_mem_gb = MODEL_SIZE_GB + ((user_target_context * current_kv_cost) / 1024)

            # Check fit
            if MODEL_SIZE_GB > (total_available_mem_gb - SAFETY_BUFFER_GB):
                yield {'action': 'log',
                       'message': f"[WARNING] Model size ({MODEL_SIZE_GB} GB) exceeds available memory for strategy '{strategy}' ({total_available_mem_gb:.2f} GB)."}

            # Clamping logic removed by user request.
            # elif required_mem_gb > (total_available_mem_gb - SAFETY_BUFFER_GB): pass

        # 2. IMPORTANT: Update the dictionary so downstream strategies don't see -1
        user_choices['target_context'] = user_target_context

        yield {'action': 'log', 'message': "\n[PHASE 3] Finding Optimal Layer Offload..."}
        best_offload_params = None
        strategy = user_choices.get('offload_strategy')

        if strategy == 'single_gpu':
            best_offload_params = yield from self._tune_single_gpu()
        elif strategy == 'multi_vram':
            best_offload_params = yield from self._tune_multi_vram()
        elif strategy == 'multi_cpu':
            best_offload_params = yield from self._tune_multi_cpu(user_choices)

        if not best_offload_params:
            yield {'action': 'log',
                   'message': "[CRITICAL] Could not find a working offload configuration. Tuning aborted."}
            return

        yield {'action': 'log', 'message': f"> Optimal offload found: {best_offload_params}"}
        final_params = best_offload_params.copy()

        if user_choices.get('maximize_context'):
            # Check if Phase 3 already reached the target (Common for Dense models)
            current_c = int(final_params.get('-c', 0))
            user_target = user_choices.get('target_context', 0)

            if current_c >= user_target and user_target > 0:
                yield {'action': 'log',
                       'message': f"> Phase 3 already reached target context ({current_c}). Skipping Phase 4."}
                best_context_params = final_params
            else:
                yield {'action': 'log', 'message': "\n[PHASE 4] Maximizing Context Size (Adaptive Search)..."}
                best_context_params = yield from self._tune_context_size_adaptive(final_params, strategy, user_target)
                final_params = best_context_params
        else:
            # Keep the user's own context size. Single/multi-GPU offload was already tested with it
            # (the editor holds it); strategies that test at -c 4096 (CPU offload) grow back to it.
            user_ctx = self._user_context_size()
            tested_ctx = int(final_params.get('-c', user_ctx or 4096))
            if user_ctx and tested_ctx < user_ctx:
                yield {'action': 'log', 'message': f"\n[PHASE 4] Restoring your context size ({user_ctx})..."}
                final_params = yield from self._tune_context_size_adaptive(final_params, strategy, user_ctx)
            else:
                final_params['-c'] = str(tested_ctx)

        # --- PHASE 4.6: SAFE RESOURCE OVERHEAD (Precision Surgery) ---
        if user_choices.get('ensure_safe_overhead', True):
            yield {'action': 'log', 'message': "\n[PHASE 4.6] Analyzing System Resource Overhead..."}

            # 1. Load the "Best" config so far
            yield {'action': 'update_params', 'params': {**self.base_params, **final_params}}

            # 2. Measure Live Resources
            # Use dynamic timeout because we now run inference for the probe
            probe_timeout = self._calculate_dynamic_timeout('ngl_test')
            live_stats = yield {'action': 'measure_live_resources', 'timeout_ms': probe_timeout}

            if live_stats.get('success'):
                # Safety floors (user requirements). The VRAM floor applies to EACH GPU, not to their sum.
                vram_floor_mib = self._vram_floor_mib()
                ram_floor_gb = self.ram_floor_mb / 1024.0

                kv_cost = self.analysis.get('kv_mb_per_token', 0.0)
                is_q8 = final_params.get('-ctk') == 'q8_0'
                effective_kv_cost = kv_cost * (0.55 if is_q8 else 1.0)

                strategy = user_choices.get('offload_strategy', 'single_gpu')
                primary_id = self.primary_gpu_id

                vram_info = live_stats.get('vram', {}) or {}
                ram_free = live_stats.get('ram_free_gb', 0.0)
                free_by_gpu = self._gpu_free_mib(vram_info)

                # deficit_mb = KV cache memory to release in total. Each GPU only holds its -ts share
                # of the KV cache, so clearing D MiB on one GPU means releasing D / share overall.
                deficit_mb = 0.0
                resource_name = ""
                adjustment_made = False

                if free_by_gpu:
                    yield {'action': 'log', 'message': "> Live VRAM: " + ' | '.join(
                        f"GPU {gid}: {free:.0f} MiB free" for gid, free in sorted(free_by_gpu.items()))
                        + f" (floor: {vram_floor_mib:.0f} MiB per GPU)"}

                # --- STRATEGY-AWARE CHECK ---
                if strategy == 'single_gpu':
                    deficits = self._vram_floor_deficits(vram_info, {primary_id})
                    if deficits:
                        deficit_mb = deficits[primary_id]
                        resource_name = f"GPU {primary_id} (Physical {self._physical_gpu_id(primary_id)}) VRAM"

                elif strategy == 'multi_vram':
                    deficits = self._vram_floor_deficits(vram_info, self._ts_gpu_ids(final_params))

                    # Try rebalancing -ts toward GPUs that still have VRAM above their own floor
                    if deficits:
                        yield {'action': 'log', 'message': "> Safety Check: VRAM below the floor on " + ', '.join(
                            f"GPU {gid} ({d:.0f} MB short)" for gid, d in sorted(deficits.items()))
                            + ". Attempting Rebalance..."}
                        model_size_mb = self.analysis.get('model_size_gb', 0) * 1024
                        try:
                            splits = [float(x) for x in str(final_params.get('-ts', '')).split(',')]
                        except ValueError:
                            splits = []

                        if model_size_mb > 0 and len(splits) >= 2:
                            # -ts is indexed by --device position, not by CUDA id
                            pos = {gid: self._ts_pos(gid) for gid in free_by_gpu}
                            surplus = {gid: free - vram_floor_mib for gid, free in free_by_gpu.items()
                                       if gid not in deficits and free > vram_floor_mib
                                       and 0 <= pos[gid] < len(splits)}
                            for gid in sorted(deficits, key=deficits.get, reverse=True):
                                if not 0 <= pos.get(gid, -1) < len(splits):
                                    continue
                                shift_mb = deficits[gid] + 50.0  # Deficit + Buffer
                                receiver = next((r for r, s in sorted(surplus.items(), key=lambda kv: -kv[1])
                                                 if s > shift_mb + 50), None)
                                if receiver is None:
                                    continue
                                actual_shift = min(shift_mb / model_size_mb, splits[pos[gid]])
                                splits[pos[gid]] -= actual_shift
                                splits[pos[receiver]] += actual_shift
                                surplus[receiver] -= shift_mb
                                del deficits[gid]
                                adjustment_made = True
                                yield {'action': 'log', 'message': f"> Safety Balance: Shifting {actual_shift*100:.1f}% "
                                                                   f"load from GPU {gid} to GPU {receiver}."}
                            if adjustment_made:
                                final_params['-ts'] = ",".join([f"{x:.3f}" for x in splits])

                        if deficits:
                            yield {'action': 'log', 'message': "> Rebalance not possible: no other GPU has enough "
                                                               "VRAM above its floor. Reducing context instead."}
                            deficit_mb, worst_gpu = self._total_release_for_deficits(deficits, final_params)
                            if worst_gpu is not None:
                                resource_name = f"GPU {worst_gpu} VRAM"

                elif strategy == 'multi_cpu':
                    deficits = self._vram_floor_deficits(vram_info, self._ts_gpu_ids(final_params))
                    release_mib, worst_gpu = self._total_release_for_deficits(deficits, final_params)

                    # Smart Overflow: Check if we can shift to RAM instead of cutting context
                    # If VRAM is low but RAM is fine (above configured floor), move enough layers/experts.
                    if deficits and ram_free > ram_floor_gb:
                        model_size_mib = self.analysis.get('model_size_gb', 0) * 1024
                        avg_layer_mib = model_size_mib / max(1, self.analysis.get('model_layers', 1))
                        layers_to_move = max(1, math.ceil(release_mib / avg_layer_mib)) if avg_layer_mib > 0 else 1
                        if '-ncmoe' in final_params:
                            cur = int(final_params['-ncmoe'])
                            final_params['-ncmoe'] = str(cur + layers_to_move)
                            yield {'action': 'log', 'message': f"> Safety Balance: Increasing -ncmoe to {cur + layers_to_move} to relieve GPU {worst_gpu} VRAM (RAM is available)."}
                            adjustment_made = True
                        elif '-ngl' in final_params:
                            cur = int(final_params['-ngl'])
                            if cur > 0:
                                new_ngl = max(0, cur - layers_to_move)
                                final_params['-ngl'] = str(new_ngl)
                                yield {'action': 'log', 'message': f"> Safety Balance: Reducing -ngl to {new_ngl} to relieve GPU {worst_gpu} VRAM (RAM is available)."}
                                adjustment_made = True

                        if adjustment_made:
                            self.best_config['params'] = final_params

                    if deficits and not adjustment_made:
                        deficit_mb = release_mib
                        resource_name = f"GPU {worst_gpu} VRAM"

                    # If VRAM is fine, check RAM danger
                    if not adjustment_made and deficit_mb == 0 and ram_free < ram_floor_gb:
                        deficit_mb = (ram_floor_gb - ram_free) * 1024
                        resource_name = "System RAM"

                # --- APPLY PRECISION CUT (If needed) ---
                if deficit_mb > 0:
                    yield {'action': 'log', 'message': f"> Safety Alert: {resource_name} is below safe limits."}
                    yield {'action': 'log', 'message': f"> Needed: {deficit_mb:.2f} MB of KV cache cleared."}

                    current_c = int(final_params.get('-c', 4096))
                    tokens_to_drop = 0

                    if effective_kv_cost > 0:
                        # Precision Surgery
                        tokens_to_drop = int(deficit_mb / effective_kv_cost)
                        yield {'action': 'log', 'message': f"> Precision Calculation: Dropping {tokens_to_drop} tokens."}
                    else:
                        # Fallback: 15% Blind Cut
                        tokens_to_drop = int(current_c * 0.15)
                        yield {'action': 'log', 'message': "> KV Cost unknown. Applying fallback 15% cut."}

                    # Apply and Round
                    new_c = max(512, current_c - tokens_to_drop) # Clamped to 512
                    new_c = (new_c // 256) * 256 # Align to 256

                    final_params['-c'] = str(new_c)
                    yield {'action': 'log', 'message': f"> Adjusted Context: {current_c} -> {new_c}"}

                    # Re-save best config
                    self.best_config['params'] = final_params
                    adjustment_made = True

                if not adjustment_made:
                    yield {'action': 'log', 'message': "> Resource overhead is within safe limits."}
            else:
                 yield {'action': 'log', 'message': "> Could not measure live resources. Skipping safety check."}

        yield {'action': 'log', 'message': '[PHASE 5] Final Performance Benchmark...'}

        benchmark_result = yield from self._run_final_benchmark(final_params)

        if not benchmark_result['success']:
            yield {'action': 'log', 'message': "[CRITICAL] Final configuration was unstable. Tuning aborted."}
            return

        sweep_choices = user_choices.get('sweep') or {}
        if sweep_choices.get('enabled'):
            final_params, benchmark_result = yield from self._run_performance_sweep(
                final_params, benchmark_result, sweep_choices, strategy)
            # Leave the editor on the winning configuration before it is snapshotted.
            yield {'action': 'update_params', 'params': {**self.base_params, **final_params}}

        yield {'action': 'log', 'message': "\n" + "=" * 27 + " Tuning Complete " + "=" * 28}
        yield {'action': 'log', 'message': f"Best Performance Found: {self._format_result(benchmark_result)}"}
        self.best_config = {'params': final_params, 'tps': benchmark_result['tps']}
        yield {'action': 'save_best_params'}

    # Keys the Phase 1/2 probes overwrite in the editor. -lv stays at 4 while tuning (the wizard parses
    # the detailed log); MainWindow reverts it to the user's value when saving.
    _PROBE_KEYS = ('-c', '-ngl', '-np', '-ctk', '-ctv', '--no-warmup')

    def _user_context_size(self):
        """The user's own -c (None when unset or 0 = model default)."""
        value = self._get_param(self.initial_params, '-c', '--ctx-size')
        try:
            return int(value) or None
        except (TypeError, ValueError):
            return None

    def _probe_value_resets(self, maximize_context):
        """update_params that restore the user's values for probe keys not set by the chosen optimizations."""
        resets = {}
        for key in self._PROBE_KEYS:
            if key in self.base_params:
                continue
            if key == '-c':
                # Maximizing starts the search from 4096; otherwise offload is tuned for the user's context
                resets[key] = '4096' if maximize_context else str(self._user_context_size() or 4096)
            else:
                resets[key] = self.initial_params.get(key, 'REMOVE')
        return resets

    # --- HELPER: CALCULATE SAFE PROBE NGL ---
    def _calculate_safe_probe_ngl(self):
        """Returns 1 to force CPU-heavy load for safe probing."""
        return '1'

    # --- STRATEGY HELPERS ---
    def _tune_single_gpu(self):
        yield {'action': 'log', 'message': "> Strategy: Single GPU Only"}
        params = {'-ngl': '99', '--split-mode': 'none', '-mg': str(max(0, self._ts_pos(self.primary_gpu_id)))}
        timeout = self._calculate_dynamic_timeout('ngl_test')

        # Use helper for robustness (even if single GPU, it handles retries/logging)
        result = yield from self._run_test_with_ts_balancing(params, timeout)

        if result['success']:
            return result['params']

        yield {'action': 'log', 'message': "> Single GPU load failed."}
        user_decision = yield {'action': 'confirm_single_gpu_failure'}
        if user_decision == 'try_multi':
            return (yield from self._tune_multi_cpu())
        else:
            return None

    def _tune_multi_vram(self):
        yield {'action': 'log', 'message': "> Strategy: Multi-GPU (VRAM Only)"}
        ts_proportions = self._calculate_primary_first_tensor_split(
            self.analysis['gpus'], self.analysis['model_size_gb'], self.primary_gpu_id
        )
        if not ts_proportions:
            yield {'action': 'log', 'message': "[ERROR] Could not calculate tensor split. Aborting."}
            return None
        ts_string = ",".join([f"{p:.3f}" for p in ts_proportions])
        yield {'action': 'log', 'message': f'> Using "Primary-First" tensor split: {ts_string}'}

        params = {'-ngl': '99', '-ts': ts_string, '-ncmoe': 'REMOVE'}
        timeout = self._calculate_dynamic_timeout('ngl_test')

        result = yield from self._run_test_with_ts_balancing(params, timeout)

        if result['success']:
            return result['params']

        
        # --- Fallback: Distributed Split ---
        yield {'action': 'log', 'message': "> Primary-First split failed. Attempting Distributed Split..."}
        gpus = self.analysis.get('gpus', [])
        total_vram = sum(g.get('vram', {}).get('free_gb', 0) for g in gpus)

        if total_vram > 0:
            # Sort by ID to ensure comma-separated string matches device ID order
            # One entry per device, in --device order
            free_by_id = {g['id']: g.get('vram', {}).get('free_gb', 0) for g in gpus}
            order = [gid for gid in self._device_order() if gid in free_by_id]
            total_vram = sum(free_by_id[gid] for gid in order) or total_vram
            dist_props = [free_by_id[gid] / total_vram for gid in order]
            dist_ts_string = ",".join([f"{p:.3f}" for p in dist_props])

            yield {'action': 'log', 'message': f'> Using "Distributed" tensor split: {dist_ts_string}'}
            params['-ts'] = dist_ts_string

            # Retry with distributed split
            result_dist = yield from self._run_test_with_ts_balancing(params, timeout)

            if result_dist['success']:
                return result_dist['params']
        # -----------------------------------

        yield {'action': 'log', 'message': "> Full VRAM offload failed. Automatically transitioning to CPU offload."}
        return (yield from self._tune_multi_cpu())

    def _tune_multi_cpu(self, user_choices=None):
        yield {'action': 'log', 'message': "> Strategy: Multi-GPU with CPU Offload"}
        is_moe = self.analysis.get('model_architecture') == 'Mixture of Experts (MoE)'
        if is_moe:
            return (yield from self._tune_moe_multi_cpu(user_choices))
        else:
            return (yield from self._tune_dense_multi_cpu(user_choices))

    def _tune_context_size_adaptive(self, base_offload_params, strategy, target_limit):
        self._refinement_resumes = 0
        yield {'action': 'log',
               'message': f"> Starting Bottom-Up Context Search (Doubling Strategy). Target: {target_limit}"}

        # 1. Establish Baseline (Skip re-testing 4096)
        current_ctx = 4096
        best_known_params = base_offload_params.copy()
        best_known_params['-c'] = str(current_ctx)
        timeout = self._calculate_dynamic_timeout('ngl_test')
        strategy_allows_cpu = strategy == 'multi_cpu'

        # 2. Doubling Loop
        while current_ctx < target_limit:
            next_ctx = current_ctx * 2
            if next_ctx > target_limit: next_ctx = target_limit
            if (next_ctx - current_ctx) < 1024 and next_ctx != target_limit: next_ctx = target_limit

            yield {'action': 'log', 'message': f"> Testing context size: {next_ctx}"}
            temp_params = best_known_params.copy()
            temp_params['-c'] = str(next_ctx)

            # --- Predictive Adjustment & Self-Correction ---
            layers_to_evict = 0 # Initialize for scope safety
            if strategy_allows_cpu:
                # SELF-CORRECTION: Update Cost Estimate based on actual telemetry
                if hasattr(self, 'last_successful_vram_info') and hasattr(self, 'prev_step_vram_info'):
                     p_id = self.primary_gpu_id
                     # Resolve Logical -> Physical
                     lookup_id = p_id
                     target_gpu = next((g for g in self.analysis.get('gpus', []) if g['id'] == p_id), None)
                     if target_gpu and 'nvml_id' in target_gpu: lookup_id = target_gpu['nvml_id']

                     if lookup_id in self.last_successful_vram_info and lookup_id in self.prev_step_vram_info:
                         curr_info = self.last_successful_vram_info[lookup_id]
                         prev_info = self.prev_step_vram_info[lookup_id]

                         curr_free_mib = (curr_info['total_gb'] - curr_info['used_gb']) * 1024
                         prev_free_mib = (prev_info['total_gb'] - prev_info['used_gb']) * 1024

                         # Account for the layers we EVICTED in the previous step
                         # Real Consumption = (VRAM Lost) + (VRAM Recovered via Eviction)
                         prev_eviction = getattr(self, 'prev_layer_eviction', 0)
                         avg_layer_mib = (self.analysis.get('model_size_gb', 0) * 1024) / max(1, self.analysis.get('model_layers', 1))

                         recovered_mib = prev_eviction * avg_layer_mib
                         vram_delta_mib = prev_free_mib - curr_free_mib

                         # If we evicted layers, vram_delta might be negative (we gained free space).
                         # But 'recovered_mib' adds back what we moved, revealing the true cost.
                         real_consumption_mib = vram_delta_mib + recovered_mib

                         token_delta = current_ctx - (current_ctx // 2)

                         if real_consumption_mib > 0 and token_delta > 0:
                             measured_cost = real_consumption_mib / token_delta
                             current_cost = self.analysis.get('kv_mb_per_token', 0.0)

                             # Log the math for transparency
                             yield {'action': 'log', 'message': f"  > Math: VRAM Delta {vram_delta_mib:.1f} + Evicted {recovered_mib:.1f} = Real {real_consumption_mib:.1f} MB"}

                             # Blend: 50% Old, 50% New (Faster adaptation)
                             if measured_cost < current_cost:
                                 new_cost = (current_cost * 0.5) + (measured_cost * 0.5)
                                 self.analysis['kv_mb_per_token'] = new_cost
                                 yield {'action': 'log', 'message': f"  > Self-Correction: Lowering Cost Est. to {new_cost:.4f} MB/token."}

                # Update Previous State to Current State for the NEXT iteration comparison
                if hasattr(self, 'last_successful_vram_info'):
                    self.prev_step_vram_info = self.last_successful_vram_info

                kv_mb = self.analysis.get('kv_mb_per_token', 0.0)
                is_q8 = temp_params.get('-ctk') == 'q8_0'
                effective_kv_cost = kv_mb * (0.55 if is_q8 else 1.0)

                if effective_kv_cost > 0:
                    added_tokens = next_ctx - current_ctx
                    added_vram_cost_mib = added_tokens * effective_kv_cost
                    model_size_gb = self.analysis.get('model_size_gb', 0)
                    total_layers = self.analysis.get('model_layers', 1)
                    avg_layer_mib = (model_size_gb * 1024) / total_layers if total_layers > 0 else 0

                    if avg_layer_mib > 0:
                        layers_to_evict = 0
                        prediction_made = False

                        # --- SMART PREDICTION ---
                        if hasattr(self, 'last_successful_vram_info') and self.last_successful_vram_info:
                            # Resolve Logical ID -> Physical NVML ID
                            p_id = self.primary_gpu_id
                            lookup_id = p_id

                            target_gpu = next((g for g in self.analysis.get('gpus', []) if g['id'] == p_id), None)
                            if target_gpu and 'nvml_id' in target_gpu:
                                lookup_id = target_gpu['nvml_id']

                            if lookup_id in self.last_successful_vram_info:
                                info = self.last_successful_vram_info[lookup_id]
                                free_mib = (info['total_gb'] - info['used_gb']) * 1024

                                # Keep the user's free-VRAM floor out of the usable slack
                                usable_slack_mib = max(0, free_mib - self._vram_floor_mib())
                                net_deficit_mib = added_vram_cost_mib - usable_slack_mib

                                if net_deficit_mib > 0:
                                    layers_to_evict = math.ceil(net_deficit_mib / avg_layer_mib)
                                    yield {'action': 'log', 'message': f"  > Smart Prediction: Est.Cost: {added_vram_cost_mib:.1f} MB | Slack: {usable_slack_mib:.1f} MB | Deficit: {net_deficit_mib:.1f} MB -> Evict {layers_to_evict}."}
                                else:
                                    layers_to_evict = 0
                                    yield {'action': 'log', 'message': f"  > Smart Prediction: Jump fits in VRAM slack ({usable_slack_mib:.2f} MiB free). No eviction needed."}

                                prediction_made = True

                        # --- FALLBACK PREDICTION (Pessimistic) ---
                        if not prediction_made:
                            layers_to_evict = math.ceil(added_vram_cost_mib / avg_layer_mib)

                        if layers_to_evict > 0:
                            if '-ncmoe' in temp_params:
                                new_ncmoe = int(temp_params['-ncmoe']) + layers_to_evict
                                temp_params['-ncmoe'] = str(new_ncmoe)
                                yield {'action': 'log',
                                       'message': f"  > Prediction: Increasing -ncmoe to {new_ncmoe} to fit context."}
                            elif '-ngl' in temp_params:
                                predicted_ngl = max(0, int(temp_params['-ngl']) - layers_to_evict)
                                temp_params['-ngl'] = str(predicted_ngl)
                                yield {'action': 'log',
                                       'message': f"  > Prediction: Reducing -ngl to {predicted_ngl} to fit context."}

            # Test this level using Helper (Up to 20 retries for TS balancing)
            # Use a slightly complex loop to handle CPU offload layer dropping *if* TS fails
            level_success = False
            for attempt in range(20):
                result = yield from self._run_test_with_ts_balancing(temp_params, timeout, max_retries=50)

                # PERSISTENCE FIX: Keep the best TS found even if this attempt failed (for next layer drop)
                if result.get('params') and '-ts' in result['params']:
                    temp_params['-ts'] = result['params']['-ts']

                if result['success']:
                    level_success = True
                    temp_params = result['params']  # Update with balanced TS
                    break

                # Handle Failure Logic
                if result['reason'] == 'resource_guard':
                    yield {'action': 'log', 'message': "  > RAM Limit Reached."}
                    break  # Stop expanding

                # If TS balancing failed but we can offload to CPU, drop layers and retry
                if strategy_allows_cpu and result['reason'] in ['saturation', 'retries_exhausted', 'ts_limit_reached']:
                    yield {'action': 'log', 'message': "  > VRAM Saturated. Moving layers to RAM..."}
                    if '-ncmoe' in temp_params:
                        temp_params['-ncmoe'] = str(int(temp_params['-ncmoe']) + 1)
                    elif '-ngl' in temp_params:
                        temp_params['-ngl'] = str(max(0, int(temp_params['-ngl']) - 1))
                    else:
                        break  # Cannot adjust
                else:
                    break  # Cannot adjust

            if level_success:
                # --- EARLY EXIT SAFETY CHECK ---
                should_stop_early = False
                if getattr(self, 'ensure_safe_overhead', True):
                    limit_reason = self._vram_headroom_exhausted(strategy)
                    if limit_reason:
                        yield {'action': 'log', 'message': f"  > Safety Limit Hit: {limit_reason}. Stopping search."}
                        should_stop_early = True

                best_known_params = temp_params.copy()
                current_ctx = next_ctx

                if should_stop_early:
                    break
                # Store Eviction count for next step's calculation
                self.prev_layer_eviction = layers_to_evict

                yield {'action': 'log', 'message': "  > Success. Saving configuration."}
                if current_ctx == target_limit: break
            else:
                yield {'action': 'log', 'message': "  > Doubling failed. Switching to Binary Search Refinement."}

                # Seed the refinement search from the most-converged split the failed
                # doubling attempt already found, instead of the stale baseline split.
                running_ts = temp_params.get('-ts', best_known_params.get('-ts'))

                # --- Binary Search Refinement ---
                low_ctx, high_ctx = current_ctx, next_ctx
                while (high_ctx - low_ctx) >= 1024:
                    mid_ctx = (low_ctx + high_ctx) // 2
                    mid_ctx = (mid_ctx // 512) * 512
                    if mid_ctx <= low_ctx: break

                    yield {'action': 'log', 'message': f"> Refinement: Testing context {mid_ctx}..."}
                    temp_params = best_known_params.copy()
                    if running_ts:
                        temp_params['-ts'] = running_ts   # start near the known-good split
                    temp_params['-c'] = str(mid_ctx)

                    # Use helper for the binary check
                    result = yield from self._run_test_with_ts_balancing(temp_params, timeout, max_retries=50)

                    # Persist whatever split was discovered — success OR failure — for the next iteration
                    if result.get('params') and '-ts' in result['params']:
                        running_ts = result['params']['-ts']

                    if result['success']:
                        yield {'action': 'log', 'message': "  > Success. Searching higher..."}
                        best_known_params = result['params'].copy()
                        low_ctx = mid_ctx

                        # --- EARLY EXIT SAFETY CHECK (Binary Search) ---
                        if getattr(self, 'ensure_safe_overhead', True):
                            limit_reason = self._vram_headroom_exhausted(strategy)
                            if limit_reason:
                                yield {'action': 'log', 'message': f"  > Safety Limit Hit: {limit_reason}. Stopping search."}
                                break
                    else:
                        yield {'action': 'log', 'message': "  > Failed. Searching lower..."}
                        high_ctx = mid_ctx

                # Step 4: After binary search converges, don't unconditionally break
                # Set current_ctx to the best known value and check if there's still surplus
                current_ctx = low_ctx
                best_known_params['-c'] = str(current_ctx)

                # Check if there's meaningful surplus to continue doubling. Without VRAM telemetry
                # (macOS, no NVML/nvidia-smi) surplus can't be proven, and a failure that is not a
                # VRAM limit (RAM, compute buffers...) repeats forever: stop in both cases, and cap
                # the number of resumes so the search always terminates.
                refinement_resumes = getattr(self, '_refinement_resumes', 0)
                has_telemetry = bool(getattr(self, 'last_successful_vram_info', None))
                should_stop_after_refinement = (not has_telemetry or
                                                refinement_resumes >= self.MAX_REFINEMENT_RESUMES)
                if not should_stop_after_refinement and getattr(self, 'ensure_safe_overhead', True):
                    if self._vram_headroom_exhausted(strategy):
                        should_stop_after_refinement = True

                if should_stop_after_refinement:
                    yield {'action': 'log', 'message': "  > Refinement complete. No surplus left. Stopping search."}
                    break
                else:
                    self._refinement_resumes = refinement_resumes + 1
                    yield {'action': 'log', 'message': f"  > Refinement complete. Surplus detected — resuming doubling from {current_ctx}."}
                    continue

        # --- PHASE 4.5: VRAM Back-Fill ---
        # MoE (multi_cpu): reduce -ncmoe to move layers back to GPU
        if strategy_allows_cpu and '-ncmoe' in best_known_params and int(best_known_params.get('-ncmoe', 0)) > 0:
            yield {'action': 'log', 'message': "\\n[PHASE 4.5] Optimizing VRAM usage (Back-Fill)..."}
            while int(best_known_params['-ncmoe']) > 0:
                target_ncmoe = int(best_known_params['-ncmoe']) - 1
                yield {'action': 'log',
                       'message': f"> Attempting to reduce -ncmoe to {target_ncmoe} to use free VRAM..."}

                temp_params = best_known_params.copy()
                temp_params['-ncmoe'] = str(target_ncmoe)

                result = yield from self._run_test_with_ts_balancing(temp_params, timeout, max_retries=50)

                if result['success']:
                    best_known_params = result['params'].copy()
                    yield {'action': 'log', 'message': "  > Success. Keeping optimized configuration."}
                else:
                    yield {'action': 'log', 'message': "  > VRAM saturated. Finalizing configuration."}
                    break

        # Step 7: multi_vram Back-Fill — fine-tune -ts at final context to squeeze leftover headroom
        if strategy == 'multi_vram' and '-ts' in best_known_params:
            yield {'action': 'log', 'message': "\\n[PHASE 4.5] Optimizing VRAM usage (TS Back-Fill)..."}
            ts_vals = [float(x) for x in best_known_params['-ts'].split(',')]
            if len(ts_vals) >= 2:
                primary_idx = self._ts_pos(self.primary_gpu_id)
                sec_idx = next((i for i in range(len(ts_vals)) if i != primary_idx), -1)
                if 0 <= primary_idx < len(ts_vals) and sec_idx != -1:
                    # Try shifting a small amount toward the primary (which typically has more headroom after context tuning)
                    back_fill_step = 0.01
                    for _ in range(10):
                        if ts_vals[sec_idx] > 0.01:
                            shift = min(back_fill_step, ts_vals[sec_idx] - 0.01)
                            ts_vals[sec_idx] -= shift
                            ts_vals[primary_idx] += shift
                        else:
                            break

                        temp_ts = ",".join([f"{x:.3f}" for x in ts_vals])
                        temp_params = best_known_params.copy()
                        temp_params['-ts'] = temp_ts
                        yield {'action': 'log', 'message': f"> TS Back-Fill: Testing split {temp_ts}..."}

                        result = yield from self._run_test_with_ts_balancing(temp_params, timeout, max_retries=20)
                        if result['success']:
                            best_known_params = result['params'].copy()
                            yield {'action': 'log', 'message': "  > Success. Keeping optimized split."}
                        else:
                            # Revert on failure
                            ts_vals[sec_idx] += shift
                            ts_vals[primary_idx] -= shift
                            yield {'action': 'log', 'message': "  > TS Back-Fill saturated. Finalizing configuration."}
                            break

        return best_known_params

    def _tune_dense_multi_cpu(self, user_choices=None):
        total_layers = self.analysis['model_layers'] + 1
        ts_proportions = self._calculate_primary_first_tensor_split(
            self.analysis['gpus'], self.analysis['model_size_gb'], self.primary_gpu_id
        )
        if not ts_proportions: return None
        initial_ts_string = ",".join([f"{p:.3f}" for p in ts_proportions])
        yield {'action': 'log', 'message': f'> Using "Primary-First" tensor split: {initial_ts_string}'}

        base_kv_cost = self.analysis.get('kv_mb_per_token', 0.0)
        is_q8 = self.base_params.get('-ctk') == 'q8_0'
        kv_mb_per_token = base_kv_cost * (0.55 if is_q8 else 1.0)
        timeout = self._calculate_dynamic_timeout('ngl_test')

        # Track definitively failed configurations to avoid redundancy during climbs
        hard_failed_ngls = set()

        if kv_mb_per_token > 0 and user_choices and user_choices.get('maximize_context'):
            target_context = user_choices.get('target_context', 4096)
            if target_context > 4096:
                yield {'action': 'log', 'message': "> Maximize Context enabled: Predicting optimal NGL."}

                # Predictive logic
                gpus = self.analysis.get('gpus', [])
                total_vram_mib = sum(g.get('vram', {}).get('free_gb', 0) for g in gpus) * 1024
                overhead_mib = 1024
                model_size_gb = self.analysis.get('model_size_gb', 0)

                if model_size_gb > 0:
                    avg_layer_size_mib = (model_size_gb * 1024) / total_layers
                    predicted_ctx_cost_mib = target_context * kv_mb_per_token
                    vram_for_weights = total_vram_mib - overhead_mib - predicted_ctx_cost_mib

                    if vram_for_weights > 0:
                        predicted_ngl = int(vram_for_weights / avg_layer_size_mib)
                        predicted_ngl = max(0, min(predicted_ngl, total_layers) - 2)

                        yield {'action': 'log', 'message': f"> Prediction: Estimated Safe NGL: {predicted_ngl}."}
                        params_for_test = {**self.base_params, '-ts': initial_ts_string, '-ngl': str(predicted_ngl),
                                           '-c': str(target_context)}

                        result = yield from self._run_test_with_ts_balancing(params_for_test, timeout)

                        if result['success']:
                            yield {'action': 'log', 'message': "> Prediction successful! Entering Greedy Fill."}
                            # --- Greedy Fill (No complex TS balancing needed per step, just check success) ---
                            current_ngl = predicted_ngl
                            best_greedy_params = result['params'].copy()

                            while current_ngl < total_layers:
                                next_ngl = min(total_layers, current_ngl + 2)
                                if next_ngl == current_ngl: break

                                params_for_test['-ngl'] = str(next_ngl)
                                yield {'action': 'log', 'message': f"  > Greedy Step: Testing -ngl {next_ngl}"}

                                # Use helper but with low retries as we want speed
                                fill_result = yield from self._run_test_with_ts_balancing(params_for_test, timeout,
                                                                                          max_retries=5)
                                if fill_result['success']:
                                    current_ngl = next_ngl
                                    best_greedy_params = fill_result['params'].copy()
                                    params_for_test = best_greedy_params  # Carry over TS
                                else:
                                    # Record failure
                                    if fill_result['reason'] in ['saturation', 'resource_guard', 'ts_limit_reached']:
                                        hard_failed_ngls.add(next_ngl)

                                    # Refine +1
                                    if next_ngl == current_ngl + 2:
                                        refine_ngl = current_ngl + 1
                                        if refine_ngl < total_layers and refine_ngl not in hard_failed_ngls:
                                            params_for_test['-ngl'] = str(refine_ngl)
                                            yield {'action': 'log',
                                                   'message': f"  > Greedy Refinement: Testing -ngl {refine_ngl}"}
                                            refine_result = yield from self._run_test_with_ts_balancing(params_for_test,
                                                                                                        timeout,
                                                                                                        max_retries=5)
                                            if refine_result['success']:
                                                best_greedy_params = refine_result['params'].copy()
                                            elif refine_result['reason'] in ['saturation', 'resource_guard',
                                                                             'ts_limit_reached']:
                                                hard_failed_ngls.add(refine_ngl)

                                    yield {'action': 'log', 'message': "> Greedy fill hit limit."}
                                    break
                            return best_greedy_params

                        else:
                            # Attempt TS balancing via helper failed or prediction failed
                            yield {'action': 'log',
                                   'message': "> Prediction failed or OOM. Falling back to Layer Drop."}
                            # Logic: Reduce layers, retry using helper to balance TS
                            current_ngl = predicted_ngl
                            current_ts = result['params'].get('-ts', initial_ts_string)  # Use last best TS guess

                            # Record initial failure if hard
                            if result['reason'] in ['saturation', 'resource_guard', 'ts_limit_reached']:
                                hard_failed_ngls.add(current_ngl)

                            for retry in range(20):
                                error_details = result.get('error_details', {})
                                oom_size_mib = error_details.get('size_mib', 0)
                                layers_to_drop = max(1, math.ceil(
                                    oom_size_mib / avg_layer_size_mib) if oom_size_mib > 0 else 1)

                                current_ngl = max(0, current_ngl - layers_to_drop)
                                yield {'action': 'log', 'message': f"  > Retry {retry + 1}: Testing -ngl {current_ngl}"}

                                params_for_test['-ngl'] = str(current_ngl)
                                params_for_test['-ts'] = current_ts  # Keep evolving TS

                                result = yield from self._run_test_with_ts_balancing(params_for_test, timeout)
                                if result['success']:
                                    yield {'action': 'log',
                                           'message': "> Retry successful. Checking if we can squeeze any layers back..."}

                                    # --- RECOVERY CLIMB LOGIC START ---
                                    best_recovered_params = result['params'].copy()
                                    recovery_params = best_recovered_params.copy()

                                    while current_ngl < total_layers:
                                        next_ngl = current_ngl + 1

                                        # Optimization: Skip known failures
                                        if next_ngl in hard_failed_ngls:
                                            yield {'action': 'log',
                                                   'message': f"  > Skipping -ngl {next_ngl} (previously confirmed unstable)."}
                                            break

                                        recovery_params['-ngl'] = str(next_ngl)
                                        yield {'action': 'log', 'message': f"  > Recovery Climb: Testing -ngl {next_ngl}"}

                                        # Low retries for climbing
                                        climb_result = yield from self._run_test_with_ts_balancing(recovery_params,
                                                                                                   timeout,
                                                                                                   max_retries=5)

                                        if climb_result['success']:
                                            current_ngl = next_ngl
                                            best_recovered_params = climb_result['params'].copy()
                                            recovery_params = best_recovered_params  # Keep optimized TS
                                        else:
                                            yield {'action': 'log',
                                                   'message': "> Climb hit limit. Returning best recovered config."}
                                            break
                                    # --- RECOVERY CLIMB LOGIC END ---

                                    return best_recovered_params

                                # Failure in retry loop: Record it
                                current_ts = result['params'].get('-ts', current_ts)
                                if result['reason'] in ['saturation', 'resource_guard', 'ts_limit_reached']:
                                    hard_failed_ngls.add(current_ngl)

        # Fallback to Binary Search
        yield {'action': 'log', 'message': "> Finding a safe baseline NGL via binary search..."}
        low, high, best_known_ngl = 0, total_layers, 0
        while low <= high:
            mid = (low + high) // 2
            if mid == 0: low = 1; continue

            params_for_test = {**self.base_params, '-ts': initial_ts_string, '-ngl': str(mid)}
            if '-c' in params_for_test: del params_for_test['-c']

            yield {'action': 'log', 'message': f"> Binary Search: Testing -ngl {mid}"}
            result = yield from self._run_test_with_ts_balancing(params_for_test, timeout)

            if result['success']:
                best_known_ngl = mid
                initial_ts_string = result['params']['-ts']  # Carry forward optimized split
                low = mid + 1
            else:
                high = mid - 1

        if best_known_ngl == 0:
            yield {'action': 'log', 'message': "[CRITICAL] Could not find any viable NGL value."}
            return None

        return {'-ngl': str(best_known_ngl), '-ts': initial_ts_string}

    def _tune_moe_multi_cpu(self, user_choices=None):
        yield {'action': 'log', 'message': "\n[PHASE 3] Activating MoE multi-GPU tuning strategy (with CPU offload)."}
        total_layers = self.analysis.get('model_layers', 0) + 1
        ctx_param = {'-c': '4096'}
        if user_choices and user_choices.get('maximize_context'):
            yield {'action': 'log', 'message': "> Maximize Context enabled: Tuning offload at baseline (4096) first."}

        # Stage 1: Coarse search
        yield {'action': 'update_params', 'params': {**self.base_params, '-ngl': '99', '-ts': 'REMOVE', **ctx_param}}
        crossover_ncmoe = -1
        timeout = self._calculate_dynamic_timeout('ngl_test')

        for ncmoe_to_test in list(range(0, total_layers, 5)) + [total_layers - 1]:
            yield {'action': 'log', 'message': f"> Coarse Test: -ncmoe {ncmoe_to_test}"}
            yield {'action': 'update_params', 'params': {'-ncmoe': str(ncmoe_to_test)}}

            result = yield {'action': 'test_ngl_value', 'timeout_ms': timeout}
            if result['success']:
                crossover_ncmoe = ncmoe_to_test
                yield {'action': 'log', 'message': f"  > SUCCESS."}
                break

            # Simple resource guard check logic (keep local as it involves context reduction logic specific to MoE)
            error_details = result.get('error_details', {})
            if error_details and error_details.get('type') == 'resource_guard':
                new_ctx = max(512, int(ctx_param.get('-c', 4096)) - 2048)
                ctx_param['-c'] = str(new_ctx)
                yield {'action': 'log', 'message': f"  > FAILURE: RAM. Reducing context to {new_ctx} and retrying."}
                yield {'action': 'update_params',
                       'params': {**self.base_params, '-ngl': '99', '-ts': 'REMOVE', **ctx_param,
                                  '-ncmoe': str(ncmoe_to_test)}}
                result = yield {'action': 'test_ngl_value', 'timeout_ms': timeout}
                if result['success']:
                    crossover_ncmoe = ncmoe_to_test
                    yield {'action': 'log', 'message': f"  > SUCCESS (Reduced Context)."}
                    break

            if error_details and error_details.get('device_id') != self.primary_gpu_id:
                crossover_ncmoe = ncmoe_to_test
                yield {'action': 'log',
                       'message': f"  > Crossover found. GPU {error_details['device_id']} is bottleneck."}
                break

        if crossover_ncmoe == -1: return None

        # Stage 2: Fine-tuning using Helper
        yield {'action': 'log', 'message': "\n> Stage 2: Fine-tuning -ncmoe and -ts..."}
        current_ncmoe = max(0, crossover_ncmoe - 5)
        ts_proportions = self._calculate_primary_first_tensor_split(self.analysis['gpus'],
                                                                    self.analysis['model_size_gb'], self.primary_gpu_id)
        current_ts_string = ",".join([f"{p:.3f}" for p in ts_proportions]) if ts_proportions else ""

        # Using a specialized loop here because we increment -ncmoe on failure rather than just stopping
        max_attempts = 200
        for attempt in range(max_attempts):
            yield {'action': 'log', 'message': f"\n> Attempt {attempt + 1}: Testing -ncmoe {current_ncmoe}"}
            params_to_test = {'-ngl': '99', '-ncmoe': str(current_ncmoe), '-ts': current_ts_string, **ctx_param}

            # Use Helper for Robust TS Balancing on *this specific ncmoe*
            result = yield from self._run_test_with_ts_balancing(params_to_test, timeout)

            # OPTIMIZATION: Persist the tuned TS value for the next iteration so we don't reset to default
            if result.get('params') and '-ts' in result['params']:
                current_ts_string = result['params']['-ts']

            if result['success']:
                yield {'action': 'log', 'message': f"  > SUCCESS! Optimal configuration found."}
                return result['params']

            # Logic if Helper fails even after TS balancing
            if result['reason'] == 'resource_guard':
                # Check for Total System Saturation (Already at floor)
                current_c = int(ctx_param.get('-c', 4096))
                if current_c <= 512:
                    yield {'action': 'log', 'message': "  > CRITICAL: Model does not fit in RAM+VRAM even at min context. Aborting."}
                    break

                # RAM Limit -> Reduce Context, Retry same ncmoe
                new_ctx = max(512, current_c - 2048)
                ctx_param['-c'] = str(new_ctx)
                yield {'action': 'log', 'message': f"  > RAM Saturated. Reducing context to {new_ctx}."}
                # if current_ncmoe > 0: current_ncmoe -= 1  <-- REMOVED to prevent infinite VRAM<->RAM loop
                continue

            # If we OOMed on GPU (saturation/limit), increment ncmoe (move to CPU)
            yield {'action': 'log', 'message': "  > VRAM Limit/Saturation. Incrementing -ncmoe."}
            current_ncmoe += 1
            if current_ncmoe >= total_layers: break

        return None

    # --- RESTORED UTILITY METHODS ---
    def _draft_model_optimizations(self):
        """Optimizations proposed when a separate draft model (-md) is configured."""
        draft_path = self.initial_params.get('-md', self.initial_params.get('--model-draft', ''))
        spec_type = self.spec_type_for_draft(draft_path)
        opts = [
            {'id': 'draft_offload', 'label': 'Fully Offload Draft Model (-ngld 99)', 'checked': True,
             'params': {'-ngld': '99'}},
            {'id': 'draft_kv_cache', 'label': 'Enable 8-bit KV Cache for Draft Model', 'checked': True,
             'params': {'--cache-type-k-draft': 'q8_0', '--cache-type-v-draft': 'q8_0'}},
        ]
        if '--spec-type' not in self.initial_params:
            opts.append({'id': 'draft_spec_type', 'label': f'Set Speculative Type (--spec-type {spec_type})',
                         'checked': True, 'params': {'--spec-type': spec_type}})
        return opts

    @staticmethod
    def spec_type_for_draft(draft_path):
        """Chooses the --spec-type matching a draft GGUF (DFlash, EAGLE3, MTP head or a classic draft)."""
        features = get_model_features(draft_path) if draft_path else None
        arch = (features.architecture if features else '').lower()
        if 'dflash' in arch:
            return 'draft-dflash'
        if 'dspark' in arch:
            return 'draft-dspark'
        if 'eagle' in arch:
            return 'draft-eagle3'
        if features and features.has_mtp:
            return 'draft-mtp'
        return 'draft-simple'

    @staticmethod
    def _format_result(result):
        text = f"TG {result.get('tps', 0.0):.2f} t/s"
        if result.get('pp_tps'):
            text += f" | PP {result['pp_tps']:.1f} t/s"
        if result.get('draft_acceptance') is not None:
            text += f" | draft acceptance {result['draft_acceptance'] * 100:.0f}%"
        return text

    def _run_final_benchmark(self, params_to_test, label='Final configuration'):
        final_benchmark_params = params_to_test.copy()
        try:
            if int(final_benchmark_params.get('-c', 0)) < 4096:
                final_benchmark_params['-c'] = '4096'
                yield {'action': 'log', 'message': "> Forcing benchmark context to 4096 for stability."}
        except (ValueError, TypeError):
            final_benchmark_params['-c'] = '4096'
            yield {'action': 'log', 'message': "> Forcing benchmark context to 4096 for stability."}
        yield {'action': 'update_params', 'params': {**self.base_params, **final_benchmark_params}}
        timeout = self._calculate_dynamic_timeout('benchmark')
        benchmark_result = yield {'action': 'load_and_benchmark', 'timeout_ms': timeout, 'label': label}
        if benchmark_result['success']:
            result = {'success': True, 'tps': benchmark_result.get('avg_tps', 0.0),
                      'pp_tps': benchmark_result.get('pp_tps', 0.0),
                      'draft_acceptance': benchmark_result.get('draft_acceptance')}
            yield {'action': 'log', 'message': f"> Benchmark: {self._format_result(result)}"}
            return result
        else:
            yield {'action': 'log', 'message': f"> BENCHMARK FAILED: {benchmark_result.get('error', 'unknown error')}"}
            return {'success': False, 'tps': 0.0}

    # --- PHASE 6: PERFORMANCE SWEEP ---
    @staticmethod
    def _get_param(params, *aliases, default=None):
        for alias in aliases:
            if alias in params and params[alias] != 'REMOVE':
                return params[alias]
        return default

    def _sweep_score(self, result, metric):
        tg, pp = result.get('tps', 0.0), result.get('pp_tps', 0.0)
        if metric == 'pp':
            return pp
        if metric == 'balanced':
            # Geometric mean: a 10% gain in either metric counts the same regardless of scale
            return math.sqrt(max(tg, 0.0) * max(pp, 0.0))
        return tg

    def _uses_cpu_offload(self, params, strategy):
        if strategy == 'multi_cpu':
            return True
        if any(key in params and params[key] != 'REMOVE' for key in ('-cmoe', '--cpu-moe')):
            return True
        for key in ('-ncmoe', '--n-cpu-moe', '-ncffn', '--n-cpu-ffn'):
            try:
                if int(params.get(key, 0)) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        try:
            return int(self._get_param(params, '-ngl', '--n-gpu-layers', default='999')) < self.analysis.get('model_layers', 0)
        except (TypeError, ValueError):
            return False

    def _build_sweep_dimensions(self, params, sweep, strategy):
        """Returns [(dimension name, [(candidate label, overrides dict), ...]), ...] based on current params."""
        dims = []
        gpus = self.analysis.get('gpus', [])

        # 1. Split mode: 'tensor' runs both GPUs in parallel instead of pipelining layers
        current_sm = self._get_param(params, '-sm', '--split-mode', default='layer')
        if sweep.get('split_mode') and len(gpus) > 1 and current_sm != 'none':
            dims.append(('Split mode', [(f'-sm {m}', {'-sm': m, '--split-mode': 'REMOVE'})
                                        for m in ('layer', 'tensor') if m != current_sm]))

        # 2. Speculative decoding depth (MTP head or draft model)
        if sweep.get('speculative'):
            draft = self._get_param(params, '-md', '--model-draft') or \
                    self.initial_params.get('-md', self.initial_params.get('--model-draft'))
            spec_keys = {'--spec-type': 'REMOVE', '--spec-draft-n-max': 'REMOVE',
                         '--draft': 'REMOVE', '--draft-max': 'REMOVE'}
            current_n = self._get_param(params, '--spec-draft-n-max', default=None)
            current_type = self._get_param(params, '--spec-type', default=None)
            candidates = []
            if draft:
                spec_type = current_type or self.spec_type_for_draft(draft)
                for n in (2, 4, 6, 8, 12):
                    if str(n) != str(current_n):
                        candidates.append((f'{spec_type} n-max {n}',
                                           {**spec_keys, '--spec-type': spec_type, '--spec-draft-n-max': str(n)}))
            elif self.analysis.get('model_has_mtp'):
                if current_type:
                    candidates.append(('speculative off', dict(spec_keys)))
                for n in (1, 2, 3, 4, 5):
                    if not (current_type == 'draft-mtp' and str(n) == str(current_n or 3)):
                        candidates.append((f'draft-mtp n-max {n}',
                                           {**spec_keys, '--spec-type': 'draft-mtp', '--spec-draft-n-max': str(n)}))
            if candidates:
                dims.append(('Speculative decoding', candidates))

        # 3. Micro-batch size: mostly affects prompt processing speed
        if sweep.get('ubatch'):
            current_ub = str(self._get_param(params, '-ub', '--ubatch-size', default='512'))
            try:
                current_b = int(self._get_param(params, '-b', '--batch-size', default='2048'))
            except (TypeError, ValueError):
                current_b = 2048
            dims.append(('Micro-batch (-ub)', [
                (f'-ub {ub}', {'-ub': str(ub), '--ubatch-size': 'REMOVE', '--batch-size': 'REMOVE',
                               '-b': str(max(current_b, ub))})
                for ub in (256, 512, 1024, 2048) if str(ub) != current_ub]))

        # 4. CPU threads: only matters when weights live in system RAM
        if sweep.get('threads') and self._uses_cpu_offload(params, strategy):
            physical = self.analysis.get('cpu_physical_cores') or 0
            logical = self.analysis.get('cpu_logical_cores') or 0
            # On hybrid Intel CPUs only P-cores have Hyper-Threading: logical - physical = P-core count.
            p_cores = logical - physical if logical and physical and logical > physical else 0
            current_t = self._get_param(params, '-t', '--threads', default='-1')
            current_label = 'auto' if str(current_t) == '-1' else f'-t {current_t}'
            options = [('auto', {'-t': 'REMOVE', '--threads': 'REMOVE'})]
            for n in sorted({n for n in (p_cores, physical) if n}):
                options.append((f'-t {n}', {'-t': str(n), '--threads': 'REMOVE'}))
            dims.append(('CPU threads', [o for o in options if o[0] != current_label]))

        # 5. Backend (GPU) sampling: experimental, can save a few ms per token
        if sweep.get('backend_sampling'):
            if '-bs' in params or '--backend-sampling' in params:
                dims.append(('Backend sampling', [('backend sampling off', {'-bs': 'REMOVE', '--backend-sampling': 'REMOVE'})]))
            else:
                dims.append(('Backend sampling', [('backend sampling on (-bs)', {'-bs': None})]))

        # 6. MoE expert cache (llama.cpp v0.7.0+): GPU LRU cache for the experts kept in system RAM.
        #    Up to ~2x decode speed when experts are offloaded; costs VRAM, so values are tried
        #    smallest first and the dimension stops at the first out-of-memory.
        is_moe = self.analysis.get('model_is_moe') or 'MoE' in str(self.analysis.get('model_architecture', ''))
        if (sweep.get('moe_cache') and is_moe and self._experts_on_cpu(params)
                and self._server_supports('--moe-cache-mib')):
            current = str(self._get_param(params, '--moe-cache-mib', default='0'))
            options = [] if current == '0' else [('MoE cache off', {'--moe-cache-mib': 'REMOVE'})]
            options += [(f'--moe-cache-mib {mib}', {'--moe-cache-mib': str(mib)})
                        for mib in self.MOE_CACHE_CANDIDATES_MIB if str(mib) != current]
            dims.append((self.MOE_CACHE_DIMENSION, options))

        return [d for d in dims if d[1]]

    def _experts_on_cpu(self, params):
        """True when some MoE expert weights live in system RAM (-cmoe, -ncmoe N or an -ot ...exps=CPU rule)."""
        if any(key in params and params[key] != 'REMOVE' for key in ('-cmoe', '--cpu-moe')):
            return True
        try:
            if int(self._get_param(params, '-ncmoe', '--n-cpu-moe', default='0')) > 0:
                return True
        except (TypeError, ValueError):
            pass
        override = str(self._get_param(params, '-ot', '--override-tensor', default='') or '')
        return bool(re.search(r'exps[^=,]*=CPU', override, re.IGNORECASE))

    def _server_supports(self, flag):
        """Whether the llama-server this wizard tunes accepts flag (True when the build cannot be queried)."""
        executable = llama_cli.find_server_executable(self.llamacpp_dir, self.initial_params.get('Executable', ''))
        cli_info = llama_cli.get_cli_info(executable)
        return cli_info is None or cli_info.supports(flag)

    def _run_performance_sweep(self, final_params, baseline, sweep, strategy):
        """Coordinate-descent search over speed-related flags, keeping the found context size."""
        metric = sweep.get('metric', 'tg')
        metric_name = {'tg': 'generation speed', 'pp': 'prompt processing speed', 'balanced': 'balanced pp/tg'}[metric]
        yield {'action': 'log', 'message': f"\n[PHASE 6] Performance Sweep (ranking by {metric_name})..."}

        best_params = final_params.copy()
        best_result = baseline
        best_score = self._sweep_score(baseline, metric)
        rows = [('baseline', baseline)]
        # Every key a candidate ever set. The editor only adds/overrides keys, so a losing candidate's
        # flag (e.g. '-sm tensor') would leak into later tests unless explicitly removed again.
        touched_keys = set()

        def with_resets(params):
            # Restore the user's original value (e.g. their own -ub 512) rather than deleting it
            resets = {k: self.initial_params.get(k, 'REMOVE') for k in touched_keys if k not in params}
            return {**resets, **params}

        dimension_names = [name for name, _ in self._build_sweep_dimensions(best_params, sweep, strategy)]
        for dim_name in dimension_names:
            # Rebuild candidates from the current best so each dimension starts from the winner so far
            candidates = dict(self._build_sweep_dimensions(best_params, sweep, strategy)).get(dim_name, [])
            if not candidates:
                continue
            yield {'action': 'log', 'message': f"\n> Sweep dimension: {dim_name} ({len(candidates)} candidate(s))"}
            dim_winner = None
            for label, overrides in candidates:
                touched_keys.update(overrides)
                candidate_params = with_resets({**best_params, **overrides})
                yield {'action': 'log', 'message': f"> Testing: {label}"}
                result = yield from self._run_final_benchmark(candidate_params, label=f'Sweep: {label}')
                if not result['success']:
                    rows.append((label, None))
                    if dim_name in self._ASCENDING_MEMORY_DIMENSIONS:
                        yield {'action': 'log', 'message': "  > Out of memory: skipping the larger values of this dimension."}
                        break
                    continue
                rows.append((label, result))
                score = self._sweep_score(result, metric)
                if score > best_score * self.SWEEP_MIN_GAIN:
                    yield {'action': 'log', 'message': f"  > New best ({best_score:.2f} -> {score:.2f})."}
                    best_score, best_result, best_params = score, result, candidate_params
                    dim_winner = label
            if dim_winner:
                yield {'action': 'log', 'message': f"> {dim_name}: keeping '{dim_winner}'."}
            else:
                yield {'action': 'log', 'message': f"> {dim_name}: no candidate beat the current settings."}

        # Results table
        table = ["\n" + "-" * 25 + " Sweep Results " + "-" * 25,
                 f"{'Configuration':<34}{'PP t/s':>10}{'TG t/s':>10}{'Draft acc.':>12}"]
        for label, res in rows:
            if res is None:
                table.append(f"{label:<34}{'failed (OOM / crash)':>32}")
                continue
            acc = res.get('draft_acceptance')
            table.append(f"{label:<34}{res.get('pp_tps', 0.0):>10.1f}{res.get('tps', 0.0):>10.2f}"
                         f"{(f'{acc * 100:.0f}%' if acc is not None else '-'):>12}")
        yield {'action': 'log', 'message': "\n".join(table)}

        changes = {k: v for k, v in best_params.items() if final_params.get(k) != v and v != 'REMOVE'}
        removed = [k for k, v in best_params.items() if v == 'REMOVE' and k in final_params]
        if changes or removed:
            yield {'action': 'log', 'message': f"> Sweep improved the configuration. Changes: {changes or ''} "
                                               f"{('removed: ' + ', '.join(removed)) if removed else ''}"}
        else:
            yield {'action': 'log', 'message': "> The tuned configuration was already the fastest tested."}
        return with_resets(best_params), best_result

    def _get_best_gpu_id(self):
        gpus = self.analysis.get('gpus', [])
        if not gpus: return 0
        try:
            # Prioritize Compute Capability, then VRAM
            best_gpu = sorted(gpus, key=lambda g: (g.get('compute_cap', 0), g.get('vram', {}).get('total_gb', 0)), reverse=True)[0]
            return best_gpu['id']
        except (ValueError, KeyError, IndexError):
            return 0

    def _reorder_gpu_list(self, ground_truth_gpus):
        yield {'action': 'log', 'message': "> Reconciling GPU device order..."}
        if not ground_truth_gpus or not self.analysis.get('gpus') or len(self.analysis.get('gpus', [])) < 2:
            yield {'action': 'log', 'message': "> Single GPU or no ground truth data. Skipping re-ordering."};
            return

        def clean_name(name):
            if not name: return ""
            return re.sub(r'[^a-zA-Z0-9]', '', name.lower().replace("nvidia", "").replace("geforce", ""))

        original_gpus = self.analysis.get('gpus', [])
        if not original_gpus: return
        reordered_gpus = []
        unmatched_gpus = list(original_gpus)

        # Match each llama.cpp CUDA device to exactly one NVML GPU. The PCI bus id is unique, so it
        # is tried first; the name alone cannot tell two identical cards apart (the old name map
        # mapped BOTH CUDA0 and CUDA1 to the same GPU object).
        for truth_gpu in sorted(ground_truth_gpus, key=lambda x: x['id']):
            matched_gpu = None
            truth_bus = truth_gpu.get('pci_bus_id')
            if truth_bus:
                matched_gpu = next((g for g in unmatched_gpus if g.get('pci_bus_id') == truth_bus), None)
            if matched_gpu is None:
                truth_name_clean = clean_name(truth_gpu.get('name', ''))
                matched_gpu = next((g for g in unmatched_gpus if clean_name(g.get('name', '')) == truth_name_clean), None)
            if matched_gpu is None:
                yield {'action': 'log',
                       'message': f"[WARNING] Could not match ground truth GPU: {truth_gpu.get('name', 'unknown')}"}
                continue
            unmatched_gpus.remove(matched_gpu)
            # Work on a copy so a failed reconciliation leaves the original list untouched.
            # Preserve Physical (NVML) ID before overwriting with the llama.cpp (CUDA) ID
            matched_gpu = dict(matched_gpu)
            matched_gpu['nvml_id'] = matched_gpu['id']
            matched_gpu['id'] = truth_gpu['id']
            reordered_gpus.append(matched_gpu)

        if unmatched_gpus: reordered_gpus.extend(unmatched_gpus)

        if len(reordered_gpus) == len(original_gpus) and len({g['id'] for g in reordered_gpus}) == len(reordered_gpus):
            self.analysis['gpus'] = reordered_gpus
            log_msg = "> Successfully re-ordered GPU list to match llama.cpp:\n"
            for gpu in self.analysis['gpus']:
                log_msg += (f"  - Device {gpu['id']} (CUDA{gpu['id']}): {gpu.get('name', 'Unknown')}"
                            f" [PCI {gpu.get('pci_bus_id') or '?'}, NVML #{gpu.get('nvml_id', gpu['id'])}]\n")
            yield {'action': 'log', 'message': log_msg.strip()}
        else:
            yield {'action': 'log', 'message': "[ERROR] GPU list re-ordering failed. Tensor split may be incorrect."}

    # --- PER-GPU VRAM FLOOR HELPERS ---
    # Live telemetry (get_live_vram_usage) is keyed by the physical NVML index; -ts / -mg and the
    # analysis GPU list use the logical llama.cpp (CUDA) id. These helpers return logical ids.
    def _vram_floor_mib(self):
        """Free VRAM (MiB) the user wants kept on EACH GPU."""
        try:
            return max(0.0, float(self.vram_floor_mb))
        except (TypeError, ValueError):
            return 600.0

    def _device_order(self):
        """
        CUDA ids in the order llama.cpp indexes -ts and -mg. With --device/-dev that is the order of
        the list ('--device CUDA1,CUDA0' puts CUDA1 at position 0); otherwise CUDA id order.
        """
        value = (self._get_param(self.base_params, '--device', '-dev')
                 or self._get_param(self.initial_params, '--device', '-dev'))
        if value:
            entries = [e.strip() for e in str(value).split(',') if e.strip()]
            matches = [re.fullmatch(r'(?i)cuda(\d+)', e) for e in entries]
            if entries and all(matches):
                return [int(m.group(1)) for m in matches]
        ids = sorted(g['id'] for g in self.analysis.get('gpus', []) if 'id' in g)
        return ids or [0]

    def _ts_pos(self, cuda_id):
        """Position of a CUDA device in -ts / -mg, or -1 when llama.cpp does not use it."""
        order = self._device_order()
        return order.index(cuda_id) if cuda_id in order else -1

    def _physical_gpu_id(self, logical_id):
        gpu = next((g for g in self.analysis.get('gpus', []) if g.get('id') == logical_id), None)
        return gpu.get('nvml_id', logical_id) if gpu else logical_id

    def _gpu_free_mib(self, vram_info):
        """{logical GPU id: free MiB} from a live telemetry snapshot."""
        if not vram_info:
            return {}
        gpus = self.analysis.get('gpus', [])
        if not gpus:
            return {gid: (info['total_gb'] - info['used_gb']) * 1024 for gid, info in vram_info.items()}
        free = {}
        for gpu in gpus:
            info = vram_info.get(gpu.get('nvml_id', gpu.get('id')))
            if info:
                free[gpu['id']] = (info['total_gb'] - info['used_gb']) * 1024
        return free

    def _vram_floor_deficits(self, vram_info, gpu_ids=None):
        """{logical GPU id: MiB missing} for each GPU (optionally only `gpu_ids`) under the per-GPU floor."""
        floor = self._vram_floor_mib()
        return {gid: floor - free for gid, free in self._gpu_free_mib(vram_info).items()
                if (gpu_ids is None or gid in gpu_ids) and free < floor}

    def _ts_shares(self, params):
        """{CUDA id: fraction of the model} from a multi-GPU -ts (positions follow --device), or None."""
        ts = params.get('-ts')
        if not ts or ts == 'REMOVE':
            return None
        try:
            vals = [max(0.0, float(x)) for x in str(ts).split(',')]
        except ValueError:
            return None
        total = sum(vals)
        if len(vals) < 2 or total <= 0:
            return None
        order = self._device_order()
        return {(order[i] if i < len(order) else i): v / total for i, v in enumerate(vals)}

    def _ts_gpu_ids(self, params):
        """Logical ids of the GPUs that hold part of the model according to -ts (None without -ts)."""
        shares = self._ts_shares(params)
        return {gid for gid, share in shares.items() if share > 0} if shares else None

    def _total_release_for_deficits(self, deficits, params):
        """
        KV/weight memory (MiB) to release in total so every GPU gets back to its floor.
        A GPU holds only its -ts share of the KV cache, so clearing D MiB on it means releasing
        D / share overall. Returns (MiB, GPU id that needs it) or (0.0, None).
        """
        shares = self._ts_shares(params)
        needed, worst_gpu = 0.0, None
        for gid, deficit in deficits.items():
            share = shares.get(gid, 0.0) if shares else 1.0
            if share <= 0:
                continue  # holds no part of the model: nothing the wizard can release there
            if deficit / share > needed:
                needed, worst_gpu = deficit / share, gid
        return needed, worst_gpu

    def _vram_headroom_exhausted(self, strategy):
        """Why the context search should stop (no VRAM left above the per-GPU floor), or None."""
        free = self._gpu_free_mib(getattr(self, 'last_successful_vram_info', None))
        if not free:
            return None
        floor = self._vram_floor_mib()
        if strategy == 'single_gpu':
            primary_free = free.get(self.primary_gpu_id)
            if primary_free is not None and primary_free < floor:
                return f"only {primary_free:.1f} MB free on GPU {self.primary_gpu_id} (floor {floor:.0f} MB)"
        elif strategy == 'multi_vram':
            # Every accepted load already keeps the floor on each GPU; only the VRAM above each GPU's
            # own floor is room to grow (-ts balancing can move load between GPUs, so it adds up).
            surplus = sum(max(0.0, f - floor) for f in free.values())
            if surplus < 256:
                return f"only {surplus:.1f} MB left above the {floor:.0f} MB per-GPU floor"
        return None

    def _calculate_primary_first_tensor_split(self, gpus, model_size_gb, primary_gpu_id):
        # Only the GPUs llama.cpp will use (--device), so -ts has one entry per device
        order = self._device_order()
        gpus = [g for g in (gpus or []) if g['id'] in order]
        if not gpus or len(gpus) < 2 or not isinstance(model_size_gb, (int, float)) or model_size_gb <= 0:
            return None

        # Per-GPU headroom for the initial guess; a large user floor must be kept on every GPU
        VRAM_SAFETY_BUFFER_GB = max(1.0, self._vram_floor_mib() / 1024.0) if self._enforce_vram_floor else 1.0

        try:
            primary_gpu = next(gpu for gpu in gpus if gpu['id'] == primary_gpu_id)
        except StopIteration:
            primary_gpu = gpus[0]

        secondary_gpus = [gpu for gpu in gpus if gpu['id'] != primary_gpu['id']]
        allocations_gb = {gpu['id']: 0.0 for gpu in gpus}

        primary_usable_vram = max(0, primary_gpu.get('vram', {}).get('free_gb', 0) - VRAM_SAFETY_BUFFER_GB)
        primary_allocation = min(model_size_gb, primary_usable_vram)
        allocations_gb[primary_gpu['id']] = primary_allocation

        remaining_model_gb = model_size_gb - primary_allocation

        if remaining_model_gb > 0 and secondary_gpus:
            secondary_usable_vram = {
                gpu['id']: max(0, gpu.get('vram', {}).get('free_gb', 0) - VRAM_SAFETY_BUFFER_GB)
                for gpu in secondary_gpus
            }
            total_secondary_usable_vram = sum(secondary_usable_vram.values())

            if total_secondary_usable_vram > 0:
                for gpu in secondary_gpus:
                    gpu_id = gpu['id']
                    proportion_of_secondary_pool = secondary_usable_vram[gpu_id] / total_secondary_usable_vram
                    secondary_allocation = remaining_model_gb * proportion_of_secondary_pool
                    allocations_gb[gpu_id] += secondary_allocation

        final_proportions = {gpu_id: alloc_gb / model_size_gb for gpu_id, alloc_gb in allocations_gb.items()}
        total_proportion = sum(final_proportions.values())
        if total_proportion > 0:
            final_proportions = {gpu_id: p / total_proportion for gpu_id, p in final_proportions.items()}
        else:
            return [1.0 / len(gpus)] * len(gpus)

        # -ts follows the --device order (CUDA id order when --device is not given)
        ordered_proportions = [final_proportions[gid] for gid in self._device_order() if gid in final_proportions]
        return ordered_proportions

    def run_api_benchmark_requests(self):
        """
        Measures prompt processing (pp) and generation (tg) speed through the server API.

        Uses the exact `timings` object llama-server returns with every completion instead of
        scraping the log (log lines are now prefixed with timestamps, which broke the old regex).
        cache_prompt=false forces the prompt to be processed every run so pp is real.
        Returns a summary dict consumed by MainWindow._on_api_benchmark_result.
        """
        url = f"http://{self.host}:{self.port}/v1/chat/completions"
        base_payload = {"messages": [{"role": "user", "content": BENCHMARK_PROMPT}],
                        "seed": 1, "cache_prompt": False}
        errors = []
        try:
            # Warm-up: the first request after load pays for graph/kernel setup
            requests.post(url, json={**base_payload, "n_predict": 16}, timeout=600)
        except requests.RequestException as e:
            errors.append(f"warm-up: {e}")

        samples = []
        for i in range(self.BENCHMARK_RUNS):
            started = time.perf_counter()
            try:
                response = requests.post(url, json={**base_payload, "n_predict": self.BENCHMARK_MAX_TOKENS},
                                         timeout=900)
                elapsed = time.perf_counter() - started
                data = response.json()
            except (requests.RequestException, ValueError) as e:
                errors.append(f"run {i + 1}: {e}")
                print(f"[DIAGNOSTICS] API request {i + 1} failed: {e}")
                continue
            sample = self._sample_from_response(data, elapsed)
            if sample:
                samples.append(sample)
                print(f"[DIAGNOSTICS] Benchmark run {i + 1}: {sample}")
            else:
                errors.append(f"run {i + 1}: response without usable timings")
        return self.summarize_benchmark(samples, errors)

    @staticmethod
    def _sample_from_response(data, elapsed_s):
        timings = data.get('timings') or {}
        usage = data.get('usage') or {}
        predicted_n = timings.get('predicted_n') or usage.get('completion_tokens') or 0
        tg = timings.get('predicted_per_second')
        if not tg and predicted_n and elapsed_s > 0:
            tg = predicted_n / elapsed_s  # Fallback: wall clock (includes prompt time, so pessimistic)
        if not tg or predicted_n < 8:
            return None
        return {'tg': float(tg), 'pp': float(timings.get('prompt_per_second') or 0.0),
                'prompt_n': timings.get('prompt_n', 0), 'predicted_n': predicted_n,
                'draft_n': timings.get('draft_n', 0) or 0, 'draft_accepted': timings.get('draft_n_accepted', 0) or 0}

    @staticmethod
    def summarize_benchmark(samples, errors=()):
        if not samples:
            return {'success': False, 'error': '; '.join(errors) or 'no successful benchmark request'}
        draft_n = sum(s['draft_n'] for s in samples)
        return {
            'success': True,
            'avg_tps': statistics.median(s['tg'] for s in samples),
            'pp_tps': statistics.median(s['pp'] for s in samples),
            'draft_acceptance': (sum(s['draft_accepted'] for s in samples) / draft_n) if draft_n else None,
            'runs': len(samples),
            'prompt_tokens': samples[0]['prompt_n'],
            'error': '',
        }

    def run_stability_api_request(self):
        url = f"http://{self.host}:{self.port}/v1/chat/completions"
        try:
            requests.post(url,
                          json={"messages": [{"role": "user", "content": BENCHMARK_PROMPT}], "n_predict": 50,
                                "temperature": 0.1, "seed": 1}, timeout=300)
        except requests.RequestException as e:
            print(f"[DIAGNOSTICS] Stability API request failed: {e}");
            pass