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
    MOE_CACHE_CPU_SHARE_DIMENSION = 'MoE cache CPU share'
    # Community sweep (Qwen4 Q8_0, RTX 5090, b12970): 0.25/0.5 were slower than 0, 1.0 was the fastest
    MOE_CACHE_CPU_SHARE_CANDIDATES = ('0.5', '1.0')
    LAZY_PLE_DIMENSION = 'Per-layer embeddings (-lzm)'
    KV_CACHE_DIMENSION = 'KV cache type (-ctk/-ctv)'
    DRAFT_KV_CACHE_DIMENSION = 'Draft KV cache type (-ctkd/-ctvd)'
    NGRAM_DIMENSION = 'N-gram drafting (ngram-mod)'
    SPECULATIVE_DIMENSION = 'Speculative decoding'
    NGRAM_SPEC_TYPE = 'ngram-mod'
    # KV types the sweep compares (filtered by the build's allowed values). 4/5-bit types are left out on purpose:
    # the sweep ranks by speed at a fixed context, so it cannot see their quality cost, and their benefit is
    # room for more context, which Phase 4 decides.
    KV_SWEEP_TYPES = ('f16', 'q8_0', 'f8_e4m3')
    # Architectures whose context creation refuses an FP8 KV cache, after the whole model has loaded
    # (b12977: "FP8 cache is not supported for architecture 'qwen4exp'", ~3 min wasted per test on a SATA SSD)
    _FP8_KV_UNSUPPORTED_ARCHS = {'qwen4exp'}
    _DRAFT_KV_ALIAS_RESETS = {'--cache-type-k-draft': 'REMOVE', '--cache-type-v-draft': 'REMOVE',
                              '--spec-draft-type-k': 'REMOVE', '--spec-draft-type-v': 'REMOVE'}
    # KV cache size relative to f16, per cache type: bytes per element / 2, plus ~3% for block scales/padding
    _KV_TYPE_FACTORS = {'f32': 2.0, 'f16': 1.0, 'bf16': 1.0, 'q8_0': 0.55, 'f8_e4m3': 0.52, 'q5_1': 0.39,
                        'q5_0': 0.36, 'q4_1': 0.33, 'q4_0': 0.30, 'iq4_nl': 0.30}
    # Default MTP draft depth per GGUF architecture. Qwen4 MTP acceptance falls fast with depth
    # (~0.89 at 1, ~0.68 at 2, ~0.5 at 3): 2 is the fastest on most GPUs. The sweep still tests 1-5.
    _MTP_DEFAULT_DEPTH = {'qwen4exp': '2'}
    MTP_DEFAULT_DEPTH = '3'
    # error_details types set by the launcher's load watchdog: the load hung, it did not run out of memory
    LOAD_FAILURE_TYPES = ('load_stalled', 'load_timeout')
    # Dimensions whose candidates use more memory one after another: stop at the first OOM.
    _ASCENDING_MEMORY_DIMENSIONS = {MOE_CACHE_DIMENSION}
    # Phase 4 binary search stops once the gap is under this share of the context (and under 1024 tokens never):
    # every step is a full model load (minutes on a SATA SSD), so 1024-token precision at 128K cost ~3 extra loads.
    CONTEXT_SEARCH_RESOLUTION = 0.05
    # Share of the VRAM above the per-GPU floor that the Phase 4 context prediction spends (compute buffers
    # grow a little with the context, and the KV estimate has some error)
    CONTEXT_PREDICTION_SAFETY = 0.9
    LAZY_PLE_KEYS = ('-lzm', '--lazy-mode')
    # Load-mode keys the fast Phase 1/2 probes override (restored afterwards)
    LOAD_MODE_KEYS = ('-lm', '--load-mode', '--no-mmap', '--mlock')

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
        # GGUF header facts (architecture, MTP, PLE, -sm tensor support); read at the start of the wizard
        self.model_features = None
        # KV cache types that failed in the sweep although they need no more memory than the current one
        # (unsupported by this model): not offered again, e.g. for the draft / MTP KV cache
        self._unsupported_kv_types = set()
        # RAM (MiB) the current fit test does not use but the tuned configuration will: the per-layer embedding
        # table that fit tests leave on disk (-lzm on). MainWindow's RAM guard keeps it free.
        self.fit_test_ram_reserve_mib = 0.0
        # The last load test that passed: its params, VRAM snapshot and estimated free RAM for the tuned -lzm
        self._last_success_params = None
        self._last_success_ram_free_gb = None

    # --- FAST LOAD TESTS ---
    def _lazy_ple_table_mib(self):
        """Size (MiB) of a per-layer embedding table llama-server can leave on disk (-lzm on), or 0."""
        features = self.model_features
        if not (features and features.ple_lazy_capable and features.ple_bytes > 4 * 1024 ** 3):
            return 0.0
        if not self._server_supports('-lzm'):
            return 0.0
        return features.ple_bytes / 1024 ** 2

    def _lazy_fit_overrides(self, params):
        """
        Editor overrides for a load test that only checks whether a configuration fits (Phases 1-4.5).
        The per-layer embedding table (Qwen4 engram, Gemma 4 PLE) always lives in system RAM, never in VRAM, so
        reading it lazily (-lzm on) does not change what the test measures. With '-lzm off' every load read the
        whole 10.7 GB Qwen4 table from disk and kept it in RAM, which also evicted the model from the file cache.
        Sets fit_test_ram_reserve_mib: the RAM the table will take in the tuned configuration.
        """
        self.fit_test_ram_reserve_mib = 0.0
        table_mib = self._lazy_ple_table_mib()
        if not table_mib:
            return {}
        effective = {**self.initial_params, **self.base_params, **params}
        if str(self._get_param(effective, *self.LAZY_PLE_KEYS, default='auto')).lower() == 'on':
            return {}
        self.fit_test_ram_reserve_mib = table_mib
        return {'-lzm': 'on', '--lazy-mode': 'REMOVE'}

    def _probe_load_overrides(self):
        """Phase 1/2 probes only read the load log: map the file instead of reading it (-ngl 1 put the whole
        model in RAM) and leave the per-layer embedding table on disk."""
        if self._server_supports('-lm'):
            overrides = {'-lm': 'mmap', '--load-mode': 'REMOVE', '--no-mmap': 'REMOVE', '--mlock': 'REMOVE'}
        else:
            overrides = {'--no-mmap': 'REMOVE', '--mlock': 'REMOVE'}  # older builds map by default
        if self._lazy_ple_table_mib():
            overrides.update({'-lzm': 'on', '--lazy-mode': 'REMOVE'})
        return overrides

    def _editor_params(self, params):
        """What the editor must hold to run params for real: the fit tests' -lzm override undone."""
        resets = {key: self.initial_params.get(key, 'REMOVE') for key in self.LAZY_PLE_KEYS}
        return {**resets, **self.base_params, **params}

    def _record_successful_test(self, params, vram_info, result):
        """Keeps the passing load test's params and telemetry (Phase 4 prediction, Phase 4.6 reuse)."""
        self._last_success_params = dict(params)
        if vram_info:
            self.last_successful_vram_info = vram_info
        ram_free = result.get('ram_free_gb')
        if ram_free:
            # The tuned configuration also holds the table the test left on disk
            ram_free = ram_free - self.fit_test_ram_reserve_mib / 1024.0
        self._last_success_ram_free_gb = ram_free or None

    def _calculate_dynamic_timeout(self, test_type='benchmark'):
        """Calculates a step timeout in milliseconds based on model size.

        The launcher starts this timeout once the model has finished loading. The load itself is
        watched for disk/CPU activity (core/load_watchdog.py), so a slow drive no longer turns into
        a false "did not fit"."""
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
        # Two GPUs: bracket of the primary's -ts share. A failure on the primary bounds it from above, one on the
        # other GPU from below; once both are known the split is bisected. The step-and-midpoint logic below
        # re-widened the gap with every size-based step and took up to 18 loads to give up on a context that
        # fits on neither GPU.
        primary_share_low, primary_share_high = None, None

        for attempt in range(max_retries):
            # 1. Update and Test
            fit_overrides = self._lazy_fit_overrides(current_params)
            yield {'action': 'update_params', 'params': {**self.base_params, **current_params, **fit_overrides}}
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
                    self._record_successful_test(current_params, vram_info, result)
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

            # The load stopped making progress (or ran past the launcher's limit). Not a VRAM verdict:
            # rebalancing -ts would not help, so report it as-is.
            if error_details.get('type') in self.LOAD_FAILURE_TYPES:
                yield {'action': 'log',
                       'message': "  > The model load stalled (slow or busy disk?). Counted as a failed test; "
                                  "moving the model to a faster drive avoids this."}
                return {'success': False, 'params': current_params, 'reason': 'load_stalled',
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
                # A missed VRAM floor or a failed allocation has a known size: move at least that much of the
                # model in one step. Each load can take minutes (Qwen4 from a SATA SSD: ~2.5 min), and a
                # 1.2 GB OOM took 3 fixed 0.02 steps; ping-pong refinement corrects an overshoot.
                if error_details.get('type') in ('vram_floor', 'oom') and error_details.get('size_mib'):
                    model_mib = self.analysis.get('model_size_gb', 0) * 1024
                    if model_mib > 0:
                        ts_step = min(0.15, max(ts_step, (error_details['size_mib'] + 128) / model_mib))

                # Step 1: Diagnostic logging — log -ts values and OOM device every attempt
                yield {'action': 'log', 'message': f"  > [TS diag] Attempt {attempt+1}: -ts={current_params['-ts']}, OOM device=CUDA{failing_device} (-ts position {failing_idx})", }

                if len(ts_vals) == 2:
                    total = sum(ts_vals)
                    share = ts_vals[primary_idx]
                    if failing_idx == primary_idx:
                        primary_share_high = share if primary_share_high is None else min(primary_share_high, share)
                    else:
                        primary_share_low = share if primary_share_low is None else max(primary_share_low, share)
                    if primary_share_low is not None and primary_share_high is not None:
                        if primary_share_high - primary_share_low < 2 * min_split:
                            yield {'action': 'log', 'message': f"  > Both GPUs fail between -ts shares "
                                                               f"{primary_share_low:.3f} and {primary_share_high:.3f} "
                                                               f"for the primary: saturation reached."}
                            return {'success': False, 'params': current_params, 'reason': 'saturation',
                                    'error_details': error_details}
                        new_share = (primary_share_low + primary_share_high) / 2
                        yield {'action': 'log', 'message': f"  > Bisecting the split: primary share {new_share:.3f} "
                                                           f"(between {primary_share_low:.3f} and "
                                                           f"{primary_share_high:.3f})."}
                    elif failing_idx == primary_idx:
                        new_share = max(min_split, share - ts_step)
                        yield {'action': 'log', 'message': f"  > Primary OOM. Shifting {share - new_share:.3f} load "
                                                           f"to Secondary."}
                    else:
                        new_share = min(total - min_split, share + ts_step)
                        yield {'action': 'log', 'message': f"  > Device CUDA{failing_device} OOM. Shifting "
                                                           f"{new_share - share:.3f} load to Primary "
                                                           f"(CUDA{self.primary_gpu_id})."}
                    if abs(new_share - share) < 0.0005:
                        return {'success': False, 'params': current_params, 'reason': 'ts_limit_reached',
                                'error_details': error_details}
                    ts_vals[primary_idx], ts_vals[sec_idx] = new_share, total - new_share
                    current_params['-ts'] = ",".join(f"{x:.3f}" for x in ts_vals)
                    continue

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
        self.model_features = features
        self.analysis['model_has_mtp'] = bool(features and features.has_mtp)
        self.analysis['model_is_moe'] = bool(features and features.is_moe)
        if features and features.is_valid:
            self.analysis['model_gguf_arch'] = features.architecture
            yield {'action': 'log', 'message': f"> GGUF: architecture '{features.architecture}', "
                                               f"{features.block_count} blocks, "
                                               f"{features.expert_count or 'no'} experts, "
                                               f"MTP layers: {features.mtp_layers}"}
            if features.mtp_in_sidecar and not self._get_param(self.initial_params, '-md', '--model-draft'):
                yield {'action': 'log', 'message': "> Model declares MTP layers, but this GGUF does not contain them "
                                                   "(MTP head shipped as a separate sidecar file). Add the sidecar "
                                                   "with -md to enable MTP speculative decoding."}

        # Per-layer embedding tables (Qwen4 "engram", Gemma 4 PLE) live in the CPU, never in VRAM. Above 4 GiB,
        # '-lzm on' reads their rows from disk on every token and keeps them out of RAM; '-lzm off' keeps them
        # resident. Lazy reads cost speed unless the file is on a fast NVMe drive (Qwen4 UD-Q4_K_XL from a SATA
        # SSD, 2x RTX 5060 Ti, 90 controlled llama-bench pairs: -37% prompt processing, -7% generation), so
        # the table stays resident when RAM allows it and is read lazily only when it does not.
        if features and features.ple_lazy_capable:
            ple_gib = features.ple_bytes / 1024 ** 3
            current_lazy = self._get_param(self.initial_params, '-lzm', '--lazy-mode')
            if current_lazy in (None, 'auto') and ple_gib > 4 and self._server_supports('-lzm'):
                if self._ple_fits_in_ram(ple_gib):
                    proposed_optimizations.append(
                        {'id': 'lazy_ple', 'label': f'Keep the {ple_gib:.1f} GB per-layer embedding table in RAM '
                                                    f'(-lzm off, faster than reading it from disk)',
                         'checked': True, 'params': {'-lzm': 'off', '--lazy-mode': 'REMOVE'}})
                else:
                    proposed_optimizations.append(
                        {'id': 'lazy_ple', 'label': f'Read the {ple_gib:.1f} GB per-layer embedding table from disk '
                                                    f'on demand (-lzm on, not enough free RAM to keep it)',
                         'checked': True, 'params': {'-lzm': 'on', '--lazy-mode': 'REMOVE'}})
            elif current_lazy == 'off':
                yield {'action': 'log', 'message': f"> Note: --lazy-mode off keeps the {ple_gib:.1f} GB per-layer "
                                                   f"embedding table resident in system RAM."}

        has_spec_type = '--spec-type' in self.initial_params
        if self.analysis['model_has_mtp'] and not has_spec_type and not (
                '-md' in self.initial_params or '--model-draft' in self.initial_params):
            depth = self._mtp_default_depth()
            yield {'action': 'log', 'message': "> Model has Multi-Token-Prediction layers. Proposing MTP speculative decoding."}
            proposed_optimizations.append(
                {'id': 'mtp', 'label': f'Enable MTP Speculative Decoding (--spec-type draft-mtp, {depth} tokens)',
                 'checked': True, 'params': {'--spec-type': 'draft-mtp', '--spec-draft-n-max': depth}})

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
        # -fit off: the probe sets -ngl/-c itself, and the fit pass would add seconds plus extra
        # "n_layer=" / memory-breakdown log lines that are not the model's own.
        # Mapped, with the per-layer embedding table left on disk: the probe only reads the load log, and with
        # '-lm none' it copied the whole model into RAM first (minutes from a SATA SSD).
        extraction_params = {'--no-warmup': None, '-ngl': '1', '-c': '4096', '-lv': '4', '-fit': 'off',
                             **self._probe_load_overrides()}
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
            params_probe = {'-ngl': probe_ngl, '-c': '4096', '-ctk': 'f16', '-ctv': 'f16', '-lv': '4', '-np': '1',
                            '-fit': 'off', **self._probe_load_overrides()}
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
            current_kv_cost = kv_mb_per_token * self._kv_cost_factor(self.base_params)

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

            # 1. The last load test that passed already ran this exact configuration (same telemetry, taken
            #    after an inference at idle): reuse it instead of loading the model once more.
            if (self._last_success_params == final_params and getattr(self, 'last_successful_vram_info', None)
                    and self._last_success_ram_free_gb):
                yield {'action': 'log', 'message': "> Reusing the measurements of the last passing load test "
                                                   "(same configuration)."}
                live_stats = {'success': True, 'vram': self.last_successful_vram_info,
                              'ram_free_gb': self._last_success_ram_free_gb}
            else:
                # 2. Load the "Best" config so far and measure live resources
                # Use dynamic timeout because we now run inference for the probe
                yield {'action': 'update_params', 'params': self._editor_params(final_params)}
                probe_timeout = self._calculate_dynamic_timeout('ngl_test')
                live_stats = yield {'action': 'measure_live_resources', 'timeout_ms': probe_timeout}

            if live_stats.get('success'):
                # Safety floors (user requirements). The VRAM floor applies to EACH GPU, not to their sum.
                vram_floor_mib = self._vram_floor_mib()
                ram_floor_gb = self.ram_floor_mb / 1024.0

                kv_cost = self.analysis.get('kv_mb_per_token', 0.0)
                effective_kv_cost = kv_cost * self._kv_cost_factor(self.base_params, final_params)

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
            sweep_baseline = benchmark_result
            final_params, benchmark_result = yield from self._run_performance_sweep(
                final_params, benchmark_result, sweep_choices, strategy)
            if user_choices.get('maximize_context'):
                final_params, benchmark_result = yield from self._regrow_context_after_sweep(
                    final_params, sweep_baseline, benchmark_result, strategy, user_choices.get('target_context', 0))
            # Leave the editor on the winning configuration before it is snapshotted.
            yield {'action': 'update_params', 'params': self._editor_params(final_params)}

        yield {'action': 'log', 'message': "\n" + "=" * 27 + " Tuning Complete " + "=" * 28}
        yield {'action': 'log', 'message': f"Best Performance Found: {self._format_result(benchmark_result)}"}
        self.best_config = {'params': final_params, 'tps': benchmark_result['tps']}
        yield {'action': 'save_best_params'}

    # Keys the Phase 1/2 probes overwrite in the editor. -lv stays at 4 while tuning (the wizard parses
    # the detailed log); MainWindow reverts it to the user's value when saving.
    _PROBE_KEYS = ('-c', '-ngl', '-np', '-ctk', '-ctv', '--no-warmup', '-fit') + LOAD_MODE_KEYS + LAZY_PLE_KEYS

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

    def _tune_context_size_adaptive(self, base_offload_params, strategy, target_limit, start_ctx=4096,
                                    back_fill=True, predict=True):
        """
        Doubling + binary search for the largest context that loads, from start_ctx (a context already known
        to work) up to target_limit. back_fill=False skips Phase 4.5 (-ncmoe / -ts back-fill), for a second
        pass that only spends VRAM the performance sweep freed.

        predict: when the last passing load test ran this configuration, its free VRAM and the KV cost per
        token give the context that fits; the search goes there in one step instead of doubling from 4096
        (Qwen4: 128K of q8_0 KV is ~1.7 GB, so 8K, 16K and 32K were five full loads that could not fail).
        """
        self._refinement_resumes = 0
        yield {'action': 'log',
               'message': f"> Starting Bottom-Up Context Search (Doubling Strategy). Target: {target_limit}"}

        # 1. Establish Baseline (Skip re-testing the known-good start)
        current_ctx = max(4096, int(start_ctx or 4096))
        best_known_params = base_offload_params.copy()
        best_known_params['-c'] = str(current_ctx)
        timeout = self._calculate_dynamic_timeout('ngl_test')
        strategy_allows_cpu = strategy == 'multi_cpu'
        last_step_tokens = None  # context added by the last successful step (KV cost self-correction)
        # Smallest context that failed in this search. The prediction only sees free VRAM after a short request;
        # Qwen4 at 135K loaded and then crashed on the first request, and resuming from 131K went back to a
        # predicted 170K (a 158K had already failed) for another round of failing loads.
        lowest_failed_ctx = None

        # 2. Doubling Loop
        while current_ctx < target_limit:
            next_ctx = current_ctx * 2
            predicted = self._predicted_context_cap(best_known_params, current_ctx, strategy) if predict else None
            if predicted is not None:
                if strategy_allows_cpu:
                    # Beyond the prediction, layers move to RAM: only use it to skip doubling steps
                    next_ctx = max(next_ctx, predicted)
                elif predicted < current_ctx + 1024:
                    yield {'action': 'log', 'message': f"  > Predicted: no VRAM left above the floor for more than "
                                                       f"{current_ctx} tokens. Stopping search."}
                    break
                else:
                    next_ctx = predicted
                if next_ctx != current_ctx * 2:
                    yield {'action': 'log', 'message': f"  > Prediction from the last load's free VRAM: about "
                                                       f"{predicted} tokens fit."}
            if next_ctx > target_limit: next_ctx = target_limit
            if (next_ctx - current_ctx) < 1024 and next_ctx != target_limit: next_ctx = target_limit
            if lowest_failed_ctx is not None and next_ctx >= lowest_failed_ctx:
                gap = lowest_failed_ctx - current_ctx
                if gap < max(1024, int(lowest_failed_ctx * self.CONTEXT_SEARCH_RESOLUTION)):
                    yield {'action': 'log', 'message': f"  > {lowest_failed_ctx} already failed and {current_ctx} is "
                                                       f"within the search resolution of it. Stopping search."}
                    break
                next_ctx = (current_ctx + lowest_failed_ctx) // 2 // 512 * 512

            yield {'action': 'log', 'message': f"> Testing context size: {next_ctx}"}
            temp_params = best_known_params.copy()
            temp_params['-c'] = str(next_ctx)

            # --- Predictive Adjustment & Self-Correction ---
            layers_to_evict = 0 # Initialize for scope safety
            # Layers only move to RAM when the measured free VRAM cannot hold the step
            if strategy_allows_cpu and not (predicted is not None and predicted >= next_ctx):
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

                         token_delta = last_step_tokens or (current_ctx - (current_ctx // 2))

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
                effective_kv_cost = kv_mb * self._kv_cost_factor(self.base_params, temp_params)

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
                last_step_tokens = next_ctx - current_ctx
                current_ctx = next_ctx

                if should_stop_early:
                    break
                # Store Eviction count for next step's calculation
                self.prev_layer_eviction = layers_to_evict

                yield {'action': 'log', 'message': "  > Success. Saving configuration."}
                if current_ctx == target_limit: break
            else:
                yield {'action': 'log', 'message': "  > Doubling failed. Switching to Binary Search Refinement."}
                lowest_failed_ctx = min(lowest_failed_ctx or next_ctx, next_ctx)

                # Seed the refinement search from the most-converged split the failed
                # doubling attempt already found, instead of the stale baseline split.
                running_ts = temp_params.get('-ts', best_known_params.get('-ts'))

                # --- Binary Search Refinement ---
                low_ctx, high_ctx = current_ctx, next_ctx
                # Each step is a full model load: stop within CONTEXT_SEARCH_RESOLUTION of the limit
                while (high_ctx - low_ctx) >= max(1024, int(high_ctx * self.CONTEXT_SEARCH_RESOLUTION)):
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
                        lowest_failed_ctx = min(lowest_failed_ctx, mid_ctx)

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

        if not back_fill:
            return best_known_params

        # --- PHASE 4.5: VRAM Back-Fill ---
        # MoE (multi_cpu): reduce -ncmoe to move layers back to GPU
        if strategy_allows_cpu and '-ncmoe' in best_known_params and int(best_known_params.get('-ncmoe', 0)) > 0:
            yield {'action': 'log', 'message': "\n[PHASE 4.5] Optimizing VRAM usage (Back-Fill)..."}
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
            yield {'action': 'log', 'message': "\n[PHASE 4.5] Optimizing VRAM usage (TS Back-Fill)..."}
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

                        # One load per split: with balancing retries a split that misses the floor was moved
                        # back to the known-good one, counted as a success, and the loop ran all 10 steps
                        # (~20 loads) without changing anything.
                        result = yield from self._run_test_with_ts_balancing(temp_params, timeout, max_retries=1)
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
        kv_mb_per_token = base_kv_cost * self._kv_cost_factor(self.base_params)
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

        # Stage 1: Coarse search (llama.cpp's default split, no -ts). Fit tests leave a per-layer embedding table
        # on disk (_lazy_fit_overrides).
        crossover_ncmoe = -1
        timeout = self._calculate_dynamic_timeout('ngl_test')

        def run_coarse_test(ncmoe):
            params = {'-ngl': '99', '-ncmoe': str(ncmoe), **ctx_param}
            yield {'action': 'update_params', 'params': {**self.base_params, '-ts': 'REMOVE', **params,
                                                         **self._lazy_fit_overrides(params)}}
            return (yield {'action': 'test_ngl_value', 'timeout_ms': timeout})

        for ncmoe_to_test in list(range(0, total_layers, 5)) + [total_layers - 1]:
            yield {'action': 'log', 'message': f"> Coarse Test: -ncmoe {ncmoe_to_test}"}
            result = yield from run_coarse_test(ncmoe_to_test)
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
                result = yield from run_coarse_test(ncmoe_to_test)
                if result['success']:
                    crossover_ncmoe = ncmoe_to_test
                    yield {'action': 'log', 'message': f"  > SUCCESS (Reduced Context)."}
                    break

            if (error_details and error_details.get('type') not in self.LOAD_FAILURE_TYPES
                    and error_details.get('device_id', -1) != -1
                    and error_details.get('device_id') != self.primary_gpu_id):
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
        yield {'action': 'update_params', 'params': self._editor_params(final_benchmark_params)}
        timeout = self._calculate_dynamic_timeout('benchmark')
        benchmark_result = yield {'action': 'load_and_benchmark', 'timeout_ms': timeout, 'label': label}
        if benchmark_result['success']:
            result = {'success': True, 'tps': benchmark_result.get('avg_tps', 0.0),
                      'pp_tps': benchmark_result.get('pp_tps', 0.0),
                      'draft_acceptance': benchmark_result.get('draft_acceptance'),
                      'vram': benchmark_result.get('vram')}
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

    # Free RAM (GiB) kept beyond a resident per-layer embedding table: room for CPU-side experts, the OS and apps
    PLE_RESIDENT_RAM_MARGIN_GB = 8.0

    def _ple_fits_in_ram(self, ple_gib):
        """Whether a per-layer embedding table of ple_gib GiB can stay resident (unknown RAM counts as no)."""
        try:
            free_gb = float(self.analysis.get('ram', {}).get('free_gb') or 0)
        except (TypeError, ValueError):
            return False
        return free_gb >= ple_gib + self.PLE_RESIDENT_RAM_MARGIN_GB

    def _mtp_default_depth(self):
        arch = self.model_features.architecture if self.model_features else ''
        return self._MTP_DEFAULT_DEPTH.get(arch, self.MTP_DEFAULT_DEPTH)

    def _supports_tensor_split_mode(self):
        """'-sm tensor' is refused for some architectures and for Hadamard-folded GGUFs (llama.cpp v1.1.1)."""
        return self.model_features is None or not self.model_features.is_valid or self.model_features.supports_sm_tensor

    def _kv_cost_factor(self, *param_sets):
        """KV cache size relative to f16 for the effective -ctk/-ctv (user's command, then each set in order)."""
        side_of = {'-ctk': 'k', '--cache-type-k': 'k', '-ctv': 'v', '--cache-type-v': 'v'}
        merged = {'k': 'f16', 'v': 'f16'}
        for params in (self.initial_params,) + param_sets:
            for key, value in (params or {}).items():
                if key in side_of:
                    # A later set overrides an earlier one whatever alias it uses; 'REMOVE' means the f16 default
                    merged[side_of[key]] = 'f16' if value in (None, 'REMOVE') else str(value).lower()
        return (self._KV_TYPE_FACTORS.get(merged['k'], 1.0) + self._KV_TYPE_FACTORS.get(merged['v'], 1.0)) / 2.0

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
            modes = ('layer', 'tensor') if self._supports_tensor_split_mode() else ('layer',)
            # '-sm tensor' ignores the layer balance found by the -ts search: with the tuned
            # '-ts 0.532,0.468' llama.cpp b12977 tried to put 17.2 GB of Qwen4 on one 16 GB GPU and aborted
            # (cudaMalloc out of memory, GGML_ASSERT in ggml-backend-meta.cpp), while without -ts it loads
            # with an even split. Tensor candidates therefore drop -ts.
            tensor_reset = {'-ts': 'REMOVE', '--tensor-split': 'REMOVE'}
            candidates = [(f'-sm {m}', {'-sm': m, '--split-mode': 'REMOVE', **(tensor_reset if m == 'tensor' else {})})
                          for m in modes if m != current_sm]
            # '-sm tensor' splits the weights evenly, so the vision encoder on the main GPU is often what makes it
            # miss VRAM at the tuned context. Moving the encoder to the CPU (~4 s per image) keeps the fastest
            # multi-GPU mode: Qwen4 on 2x RTX 5060 Ti decodes 18% faster with -sm tensor than with -sm layer.
            if 'tensor' in modes and current_sm != 'tensor' and self._mmproj_on_gpu(params):
                candidates.append(('-sm tensor, vision encoder on CPU',
                                   {'-sm': 'tensor', '--split-mode': 'REMOVE', '--no-mmproj-offload': None,
                                    '--mmproj-offload': 'REMOVE', **tensor_reset}))
            dims.append(('Split mode', candidates))

        # 2. Speculative decoding depth (MTP head or draft model)
        draft = self._get_param(params, '-md', '--model-draft') or \
            self.initial_params.get('-md', self.initial_params.get('--model-draft'))
        current_types = self._spec_types(params)
        if sweep.get('speculative'):
            spec_keys = {'--spec-type': 'REMOVE', '--spec-draft-n-max': 'REMOVE',
                         '--draft': 'REMOVE', '--draft-max': 'REMOVE'}
            current_n = self._get_param(params, '--spec-draft-n-max', default=None)
            # n-gram drafting (dimension 2a) is kept while the depth of the model-based drafter changes
            ngram_types = [t for t in current_types if not t.startswith('draft-')]
            candidates = []
            if draft:
                drafter = next((t for t in current_types if t.startswith('draft-')), None) \
                    or self.spec_type_for_draft(draft)
                spec_type = ','.join([drafter] + ngram_types)
                for n in (2, 4, 6, 8, 12):
                    if str(n) != str(current_n):
                        candidates.append((f'{spec_type} n-max {n}',
                                           {**spec_keys, '--spec-type': spec_type, '--spec-draft-n-max': str(n)}))
            elif self.analysis.get('model_has_mtp'):
                spec_type = ','.join(['draft-mtp'] + ngram_types)
                if current_types:
                    candidates.append(('speculative off', dict(spec_keys)))
                for n in (1, 2, 3, 4, 5):
                    if not ('draft-mtp' in current_types and str(n) == str(current_n or self._mtp_default_depth())):
                        candidates.append((f'{spec_type} n-max {n}',
                                           {**spec_keys, '--spec-type': spec_type, '--spec-draft-n-max': str(n)}))
            if candidates:
                dims.append((self.SPECULATIVE_DIMENSION, candidates))

        # 2a. N-gram drafting (--spec-type ...,ngram-mod): drafts tokens copied from the context, so answers that
        #     repeat the prompt (code edits, rewrites, tables built from given data, JSON) decode much faster. It
        #     needs no model and no VRAM, and runs on top of the MTP head / draft model. Qwen4 on 2x RTX 5060 Ti:
        #     rewriting a 6 KB file 117 -> 475 t/s; the wizard benchmark 110 -> 111 (145 in one run, when the
        #     answer copied the prompt's table). Kept when not slower (see _run_performance_sweep). Built from the
        #     winner of dimension 2, so it adds n-gram drafting to the best depth.
        if sweep.get('speculative') and self._spec_type_supported(self.NGRAM_SPEC_TYPE):
            if self.NGRAM_SPEC_TYPE in current_types:
                rest = [t for t in current_types if t != self.NGRAM_SPEC_TYPE]
                candidate = ('n-gram drafting off',
                             {'--spec-type': ','.join(rest) if rest else 'REMOVE'})
            else:
                base_types = current_types or ([self.spec_type_for_draft(draft)] if draft else [])
                new_type = ','.join(base_types + [self.NGRAM_SPEC_TYPE])
                candidate = (f'--spec-type {new_type}', {'--spec-type': new_type})
            dims.append((self.NGRAM_DIMENSION, [candidate]))

        # 3. Micro-batch size: mostly affects prompt processing speed. Tested before the KV cache types: its
        #    compute buffer is the largest VRAM change in the sweep (Qwen4 fully in VRAM, -ub 1024 -> 512: 0.5-1 GB
        #    freed per GPU at the same speed), and a KV type that needs more memory can use it. Equal speed keeps
        #    the current value (SWEEP_MIN_GAIN); Phase 7 turns freed VRAM into context when asked to maximize it.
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

        # 2b. KV cache type of the model (-ctk/-ctv): changes attention speed and KV memory at the tuned context.
        #     f16 needs about twice the memory of q8_0; candidates that miss VRAM or the per-GPU floor are dropped.
        if sweep.get('kv_cache'):
            kv_types = self._kv_sweep_types()
            k = str(self._get_param(params, '-ctk', '--cache-type-k', default='f16')).lower()
            v = str(self._get_param(params, '-ctv', '--cache-type-v', default='f16')).lower()
            dims.append((self.KV_CACHE_DIMENSION, [
                (f'-ctk/-ctv {t}', {'-ctk': t, '-ctv': t, '--cache-type-k': 'REMOVE', '--cache-type-v': 'REMOVE'})
                for t in kv_types if not (k == v == t)]))

        # 2c. KV cache type of the draft model / MTP head (-ctkd/-ctvd). Only when speculative decoding runs a
        #     draft context (draft-mtp, draft-eagle3, -md...); n-gram drafting has none.
        if sweep.get('kv_cache') and self._has_draft_context(params):
            kv_types = self._kv_sweep_types()
            k = str(self._get_param(params, '-ctkd', '--cache-type-k-draft', '--spec-draft-type-k',
                                    default='f16')).lower()
            v = str(self._get_param(params, '-ctvd', '--cache-type-v-draft', '--spec-draft-type-v',
                                    default='f16')).lower()
            dims.append((self.DRAFT_KV_CACHE_DIMENSION, [
                (f'-ctkd/-ctvd {t}', {'-ctkd': t, '-ctvd': t, **self._DRAFT_KV_ALIAS_RESETS})
                for t in kv_types if not (k == v == t)]))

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
                        for mib in self._moe_cache_candidates(params) if str(mib) != current]
            dims.append((self.MOE_CACHE_DIMENSION, options))

        # 7. MoE cache CPU share (llama.cpp v1.0.0+): once the expert cache is full, let the CPU compute part of
        #    the misses from RAM instead of uploading the experts over PCIe. Needs the winning cache size, so it
        #    only appears after dimension 6 kept a cache. No extra memory.
        if (sweep.get('moe_cache') and is_moe and self._experts_on_cpu(params)
                and str(self._get_param(params, '--moe-cache-mib', default='0')) not in ('0', '')
                and self._server_supports('--moe-cache-cpu-share')):
            current = str(self._get_param(params, '--moe-cache-cpu-share', default='0'))
            options = [] if current in ('0', '0.0') else [('CPU share 0', {'--moe-cache-cpu-share': 'REMOVE'})]
            options += [(f'--moe-cache-cpu-share {share}', {'--moe-cache-cpu-share': share})
                        for share in self.MOE_CACHE_CPU_SHARE_CANDIDATES if share != current]
            dims.append((self.MOE_CACHE_CPU_SHARE_DIMENSION, options))

        # 8. Per-layer embedding table (Qwen4 engram, Gemma 4 PLE): resident in RAM vs read from disk per token.
        #    The difference depends on the drive (large on SATA, small on NVMe), so it is measured, not guessed.
        features = self.model_features
        if (sweep.get('lazy_ple') and features and features.ple_lazy_capable and features.ple_bytes > 4 * 1024 ** 3
                and self._server_supports('-lzm')):
            current = str(self._get_param(params, '-lzm', '--lazy-mode', default='auto'))
            options = []
            if current != 'off' and self._ple_fits_in_ram(features.ple_bytes / 1024 ** 3):
                options.append(('-lzm off (table in RAM)', {'-lzm': 'off', '--lazy-mode': 'REMOVE'}))
            if current != 'on':
                options.append(('-lzm on (table read from disk)', {'-lzm': 'on', '--lazy-mode': 'REMOVE'}))
            dims.append((self.LAZY_PLE_DIMENSION, options))

        return [d for d in dims if d[1]]

    def _speculative_depth_candidates(self, dim_name, candidates):
        """{draft depth: (label, overrides)} of the speculative dimension's depth candidates ({} otherwise)."""
        if dim_name != self.SPECULATIVE_DIMENSION:
            return {}
        depths = {}
        for label, overrides in candidates:
            try:
                depths[int(overrides['--spec-draft-n-max'])] = (label, overrides)
            except (KeyError, TypeError, ValueError):
                continue
        return depths

    def _current_spec_depth(self, params):
        """Draft depth of a model-based drafter in params (MTP head or draft model), or None when none runs or
        its depth is unknown."""
        types = self._spec_types(params)
        if not any(t.startswith('draft-') for t in types):
            return None
        depth = self._get_param(params, '--spec-draft-n-max', '--draft-max', '--draft')
        if depth is None and 'draft-mtp' in types:
            depth = self._mtp_default_depth()
        try:
            return int(depth)
        except (TypeError, ValueError):
            return None

    def _start_spec_depth(self, depths):
        """Where the depth climb starts when speculative decoding is off: the MTP default, else the middle."""
        try:
            default = int(self._mtp_default_depth()) if self.analysis.get('model_has_mtp') else None
        except (TypeError, ValueError):
            default = None
        return default if default in depths else depths[len(depths) // 2]

    def _kv_sweep_types(self):
        """KV_SWEEP_TYPES that the llama-server being tuned accepts (all of them when the build cannot be read)."""
        executable = llama_cli.find_server_executable(self.llamacpp_dir, self.initial_params.get('Executable', ''))
        cli_info = llama_cli.get_cli_info(executable)
        entry = cli_info.entry('-ctk') if cli_info else None
        allowed = {o.lower() for o in entry.options} if entry and entry.options else None
        arch = self.model_features.architecture if self.model_features else ''
        refused = set(self._unsupported_kv_types)
        if arch in self._FP8_KV_UNSUPPORTED_ARCHS:
            refused.add('f8_e4m3')
        return [t for t in self.KV_SWEEP_TYPES if (allowed is None or t in allowed) and t not in refused]

    def _spec_types(self, params):
        """The --spec-type list in params ('draft-mtp,ngram-mod' -> ['draft-mtp', 'ngram-mod']); 'none' is empty."""
        value = str(self._get_param(params, '--spec-type', default='') or '')
        return [t.strip() for t in value.split(',') if t.strip() and t.strip() != 'none']

    def _spec_type_supported(self, spec_type):
        """Whether the llama-server being tuned lists spec_type for --spec-type (True when it cannot be read)."""
        executable = llama_cli.find_server_executable(self.llamacpp_dir, self.initial_params.get('Executable', ''))
        cli_info = llama_cli.get_cli_info(executable)
        entry = cli_info.entry('--spec-type') if cli_info else None
        return not (entry and entry.options) or spec_type in entry.options

    def _has_draft_context(self, params):
        """True when speculative decoding uses a draft context with its own KV cache (MTP head, draft model)."""
        if self._get_param(params, '-md', '--model-draft') or self._get_param(self.initial_params, '-md',
                                                                              '--model-draft'):
            return True
        spec_type = str(self._get_param(params, '--spec-type', default='') or '')
        return any(t.strip().startswith('draft-') for t in spec_type.split(','))

    # A sweep candidate is only blamed for VRAM it uses beyond the current best, measured the same way
    SWEEP_VRAM_TOLERANCE_MIB = 128
    # A candidate as fast as the best (within SWEEP_MIN_GAIN) wins when it frees at least this much VRAM in total
    SWEEP_VRAM_SAVING_MIB = 512

    def _vram_saving_mib(self, params, result, reference):
        """
        MiB of VRAM a sweep candidate frees in total compared with the current best (both measured after a
        benchmark), over the GPUs the model uses; 0 when unknown or when any of them loses more than the noise.
        """
        free = self._gpu_free_mib(result.get('vram'))
        ref_free = self._gpu_free_mib((reference or {}).get('vram'))
        gpu_ids = self._ts_gpu_ids(params)
        if not gpu_ids:
            multi = (len(self.analysis.get('gpus', [])) > 1
                     and self._get_param(params, '-sm', '--split-mode', default='layer') != 'none')
            gpu_ids = set(self._device_order()) if multi else {self.primary_gpu_id}
        deltas = [free[g] - ref_free[g] for g in gpu_ids if g in free and g in ref_free]
        if not deltas or len(deltas) < len(gpu_ids) or min(deltas) < -self.SWEEP_VRAM_TOLERANCE_MIB:
            return 0.0
        return sum(deltas)

    def _sweep_floor_deficits(self, params, result, reference_vram=None):
        """
        {GPU id: MiB under the per-GPU floor} for a sweep benchmark, {} when fine or not measurable.

        VRAM is read right after the benchmark, when llama.cpp's CUDA pools have grown with a 2K-token prompt:
        more than the idle reading of Phase 4.6, so the tuned configuration itself can sit under the floor.
        With reference_vram (the current best, measured the same way) a GPU only counts when the candidate
        leaves it with less free VRAM than the reference, beyond SWEEP_VRAM_TOLERANCE_MIB of noise.
        """
        if not self._enforce_vram_floor or not result.get('vram'):
            return {}
        gpu_ids = self._ts_gpu_ids(params)
        if not gpu_ids:
            sm = self._get_param(params, '-sm', '--split-mode', default='layer')
            multi = len(self.analysis.get('gpus', [])) > 1 and sm != 'none'
            gpu_ids = set(self._device_order()) if multi else {self.primary_gpu_id}
        deficits = self._vram_floor_deficits(result['vram'], gpu_ids)
        if deficits and reference_vram:
            free = self._gpu_free_mib(result['vram'])
            ref_free = self._gpu_free_mib(reference_vram)
            deficits = {gid: d for gid, d in deficits.items()
                        if gid not in ref_free or free.get(gid, 0.0) < ref_free[gid] - self.SWEEP_VRAM_TOLERANCE_MIB}
        return deficits

    def _mmproj_on_gpu(self, params):
        """True when a vision projector is configured and offloaded to the GPU (the default)."""
        has_mmproj = (self._get_param(params, '--mmproj', '-mm')
                      or self._get_param(self.initial_params, '--mmproj', '-mm'))
        if not has_mmproj:
            return False
        flag = '--no-mmproj-offload'
        return not any(flag in p and p[flag] != 'REMOVE' for p in (params, self.initial_params))

    def _cpu_expert_mib(self, params):
        """MiB of MoE expert weights kept in system RAM by -cmoe / -ncmoe, or None when unknown (-ot rules)."""
        sizes = getattr(self.model_features, 'tensor_sizes', None) if self.model_features else None
        if not sizes:
            return None
        per_layer = {}
        for name, size in sizes.items():
            match = re.match(r'blk\.(\d+)\.ffn_\w*_exps\.', name)
            if match:
                per_layer[int(match.group(1))] = per_layer.get(int(match.group(1)), 0) + size
        if not per_layer:
            return None
        if any(key in params and params[key] != 'REMOVE' for key in ('-cmoe', '--cpu-moe')):
            return sum(per_layer.values()) / 1024 ** 2
        if self._get_param(params, '-ot', '--override-tensor'):
            return None  # expert placement set by regex rules: do not guess
        try:
            n_cpu = int(self._get_param(params, '-ncmoe', '--n-cpu-moe', default='0'))
        except (TypeError, ValueError):
            return None
        return sum(size for layer, size in per_layer.items() if layer < n_cpu) / 1024 ** 2

    def _moe_cache_candidates(self, params):
        """MOE_CACHE_CANDIDATES_MIB without the sizes larger than needed to hold every expert kept in RAM."""
        cpu_mib = self._cpu_expert_mib(params)
        if not cpu_mib:
            return self.MOE_CACHE_CANDIDATES_MIB
        # Keep every size below the expert total plus the first one that holds it all; larger ones only cost VRAM.
        kept = []
        for mib in self.MOE_CACHE_CANDIDATES_MIB:
            kept.append(mib)
            if mib >= cpu_mib:
                break
        return tuple(kept)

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

        # The chosen optimizations (MTP, KV type, -lzm...) live in base_params, not in final_params. Start from
        # both: otherwise a dimension that touches one of their keys (--spec-type) resets it for every later
        # test and in the saved result, and candidates are built as if the option were not set.
        start_params = {**self.base_params, **final_params}
        best_params = start_params.copy()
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

        done_dimensions = set()
        while True:
            # Rebuild candidates from the current best so each dimension starts from the winner so far. Some
            # dimensions only exist once an earlier one won (MoE cache CPU share needs a cache size).
            # Candidates are built from what the editor holds: the user's command under the tuned values. Without
            # the user's own flags (-ub 1024, -t 10...) a dimension took the default as current, re-tested the
            # user's value as a candidate and never tried the default.
            editor_view = {**self.initial_params, **with_resets(best_params)}
            pending = [(name, cands) for name, cands in self._build_sweep_dimensions(editor_view, sweep, strategy)
                       if name not in done_dimensions]
            if not pending:
                break
            dim_name, candidates = pending[0]
            done_dimensions.add(dim_name)
            yield {'action': 'log', 'message': f"\n> Sweep dimension: {dim_name} ({len(candidates)} candidate(s))"}
            dim_winner = None
            dim_start_score = best_score
            best = [best_score, best_result, best_params]

            def test_candidate(label, overrides):
                """Benchmarks one candidate and adopts it when it wins. Returns (score, or None when it failed or
                was rejected; True when the rest of an ascending-memory dimension must be skipped)."""
                nonlocal dim_winner
                touched_keys.update(overrides)
                candidate_params = with_resets({**best[2], **overrides})
                yield {'action': 'log', 'message': f"> Testing: {label}"}
                result = yield from self._run_final_benchmark(candidate_params, label=f'Sweep: {label}')
                if not result['success']:
                    rows.append((label, None))
                    kv_type = overrides.get('-ctk') if dim_name == self.KV_CACHE_DIMENSION else None
                    if (kv_type and self._KV_TYPE_FACTORS.get(kv_type, 1.0)
                            <= self._kv_cost_factor(best[2]) + 0.05):
                        # It needs no more memory than the working KV type: the model does not support it
                        self._unsupported_kv_types.add(kv_type)
                        yield {'action': 'log', 'message': f"  > {kv_type} needs no more memory than the current KV "
                                                           f"cache: unsupported by this model, not tested again."}
                    if dim_name in self._ASCENDING_MEMORY_DIMENSIONS:
                        yield {'action': 'log', 'message': "  > Out of memory: skipping the larger values of this dimension."}
                        return None, True
                    return None, False
                deficits = self._sweep_floor_deficits(candidate_params, result, best[1].get('vram'))
                if deficits:
                    rows.append((label, 'below the VRAM floor'))
                    yield {'action': 'log', 'message': "  > Rejected: leaves " + ', '.join(
                        f"GPU {gid} {d:.0f} MiB under" for gid, d in sorted(deficits.items()))
                        + f" the {self._vram_floor_mib():.0f} MiB per-GPU VRAM floor."}
                    return None, dim_name in self._ASCENDING_MEMORY_DIMENSIONS
                rows.append((label, result))
                score = self._sweep_score(result, metric)
                saved_mib = self._vram_saving_mib(candidate_params, result, best[1])
                if score > best[0] * self.SWEEP_MIN_GAIN:
                    yield {'action': 'log', 'message': f"  > New best ({best[0]:.2f} -> {score:.2f})."}
                    best[:] = [score, result, candidate_params]
                    dim_winner = label
                elif (dim_name == self.NGRAM_DIMENSION and self.NGRAM_SPEC_TYPE in self._spec_types(candidate_params)
                      and score >= best[0] / self.SWEEP_MIN_GAIN):
                    # N-gram drafting costs no VRAM. Where the answer repeats the prompt (code edits, rewrites)
                    # it decodes up to 4x faster (Qwen4: 117 -> 475 t/s), which the 256-token benchmark answer
                    # rarely shows (110 vs 111 t/s), so not being slower is enough to keep it.
                    yield {'action': 'log', 'message': f"  > Same speed on the benchmark ({best[0]:.2f} -> "
                                                       f"{score:.2f}); kept: answers that repeat the prompt "
                                                       f"(code edits, rewrites) decode much faster."}
                    best[:] = [score, result, candidate_params]
                    dim_winner = label
                elif score >= best[0] / self.SWEEP_MIN_GAIN and saved_mib >= self.SWEEP_VRAM_SAVING_MIB:
                    # Same speed within noise but less VRAM: keep it, the memory is worth more context
                    # (Phase 7) or headroom for other programs.
                    yield {'action': 'log', 'message': f"  > Same speed ({best[0]:.2f} -> {score:.2f}) with "
                                                       f"{saved_mib:.0f} MiB less VRAM: keeping it."}
                    best[:] = [score, result, candidate_params]
                    dim_winner = label
                return score, False

            depth_candidates = self._speculative_depth_candidates(dim_name, candidates)
            if depth_candidates:
                # Speculative depth: speed rises then falls with depth (MTP on Qwen4: 101 / 110 / 103 / 93 / 83 t/s
                # at 1..5), so climb from the current depth while it gets faster instead of loading all of them.
                depth_labels = {label for label, _ in depth_candidates.values()}
                for label, overrides in candidates:
                    if label not in depth_labels:  # 'speculative off'
                        yield from test_candidate(label, overrides)
                anchor = self._current_spec_depth(editor_view)
                anchor_score = dim_start_score
                if anchor is None:
                    # Speculative decoding is off: start from the default depth
                    anchor = self._start_spec_depth(sorted(depth_candidates))
                    anchor_score, _ = yield from test_candidate(*depth_candidates.pop(anchor))
                    anchor_score = anchor_score or 0.0
                skipped = 0
                for direction in (1, -1):
                    depths = sorted((d for d in depth_candidates if (d - anchor) * direction > 0),
                                    key=lambda d: abs(d - anchor))
                    prev_score, improved = anchor_score, False
                    for i, depth in enumerate(depths):
                        score, _ = yield from test_candidate(*depth_candidates[depth])
                        if score is None or score <= prev_score:
                            skipped += len(depths) - i - 1
                            break
                        prev_score, improved = score, True
                    if improved:
                        # The other side of the peak can only be slower
                        skipped += sum(1 for d in depth_candidates if (d - anchor) * direction < 0)
                        break
                if skipped:
                    yield {'action': 'log', 'message': f"> Speculative depth: {skipped} depth(s) further from the "
                                                       f"fastest one not tested (speed only falls past the peak)."}
            else:
                for label, overrides in candidates:
                    _, stop = yield from test_candidate(label, overrides)
                    if stop:
                        break
            best_score, best_result, best_params = best
            if dim_winner:
                yield {'action': 'log', 'message': f"> {dim_name}: keeping '{dim_winner}'."}
            else:
                yield {'action': 'log', 'message': f"> {dim_name}: no candidate beat the current settings."}

        # Results table
        table = ["\n" + "-" * 25 + " Sweep Results " + "-" * 25,
                 f"{'Configuration':<34}{'PP t/s':>10}{'TG t/s':>10}{'Draft acc.':>12}"]
        for label, res in rows:
            if res is None or isinstance(res, str):
                table.append(f"{label:<34}{res or 'failed (OOM / crash)':>32}")
                continue
            acc = res.get('draft_acceptance')
            table.append(f"{label:<34}{res.get('pp_tps', 0.0):>10.1f}{res.get('tps', 0.0):>10.2f}"
                         f"{(f'{acc * 100:.0f}%' if acc is not None else '-'):>12}")
        yield {'action': 'log', 'message': "\n".join(table)}

        changes = {k: v for k, v in best_params.items() if start_params.get(k) != v and v != 'REMOVE'}
        removed = [k for k, v in best_params.items()
                   if v == 'REMOVE' and start_params.get(k, 'REMOVE') != 'REMOVE']
        if changes or removed:
            yield {'action': 'log', 'message': f"> Sweep improved the configuration. Changes: {changes or ''} "
                                               f"{('removed: ' + ', '.join(removed)) if removed else ''}"}
        else:
            yield {'action': 'log', 'message': "> The tuned configuration was already the fastest tested."}
        return with_resets(best_params), best_result

    # Share of the VRAM freed by the sweep that Phase 7 may spend on context (the rest absorbs estimate error)
    CONTEXT_REGROW_SAFETY = 0.9

    def _kv_gpu_shares(self, params):
        """{logical GPU id: share of the KV cache}: the -ts share, an even share with '-sm layer/tensor' and no -ts,
        or everything on the primary GPU (single GPU / '-sm none')."""
        shares = self._ts_shares(params)
        if shares:
            return {gid: s for gid, s in shares.items() if s > 0}
        if (len(self.analysis.get('gpus', [])) > 1
                and self._get_param(params, '-sm', '--split-mode', default='layer') != 'none'):
            order = self._device_order()
            return {gid: 1.0 / len(order) for gid in order}
        return {self.primary_gpu_id: 1.0}

    def _predicted_context_cap(self, params, current_ctx, strategy):
        """
        Largest context (tokens, multiple of 256) the free VRAM of the last passing load test can hold above the
        per-GPU floor, or None when that test did not run params (other than -c) or the KV cost is unknown.
        With a multi-GPU -ts the room of all GPUs adds up (-ts balancing moves load between them); otherwise the
        GPU with the least room for its KV share sets the limit.
        """
        last = self._last_success_params
        vram = getattr(self, 'last_successful_vram_info', None)
        if not last or not vram:
            return None
        if {k: v for k, v in last.items() if k != '-c'} != {k: v for k, v in params.items() if k != '-c'}:
            return None
        kv_mib = self.analysis.get('kv_mb_per_token', 0.0) * self._kv_cost_factor(self.base_params, params)
        if kv_mib <= 0:
            return None
        try:
            tested_ctx = int(last.get('-c') or current_ctx)
        except (TypeError, ValueError):
            return None
        free = self._gpu_free_mib(vram)
        shares = self._kv_gpu_shares(params)
        if not free or any(gid not in free for gid in shares):
            return None
        floor = self._vram_floor_mib() if self._enforce_vram_floor else 0.0
        if len(shares) > 1 and self._ts_shares(params):
            tokens = sum(max(0.0, free[gid] - floor) for gid in shares) / kv_mib
        else:
            tokens = min((free[gid] - floor) / (kv_mib * share) for gid, share in shares.items())
        tokens = max(0.0, tokens) * self.CONTEXT_PREDICTION_SAFETY
        return int(tested_ctx + tokens) // 256 * 256

    def _freed_context_tokens(self, params, before_vram, after_vram):
        """
        Context tokens that the VRAM freed between two benchmarks (both measured right after a benchmark)
        can hold with params' KV cache type. Each GPU holds its -ts share of the KV cache (an even share with
        '-sm tensor'), so the GPU that gained least relative to its share sets the limit.
        """
        free_before, free_after = self._gpu_free_mib(before_vram), self._gpu_free_mib(after_vram)
        kv_mib = self.analysis.get('kv_mb_per_token', 0.0) * self._kv_cost_factor(self.base_params, params)
        if not free_before or not free_after or kv_mib <= 0:
            return 0
        shares = self._kv_gpu_shares(params)
        tokens = []
        for gid, share in shares.items():
            if gid not in free_before or gid not in free_after:
                return 0
            tokens.append((free_after[gid] - free_before[gid]) / (kv_mib * share))
        return max(0, int(min(tokens))) if tokens else 0

    def _regrow_context_after_sweep(self, params, sweep_baseline, sweep_result, strategy, target_context):
        """
        Phase 7: the sweep can free VRAM (-ub 512 instead of 1024 freed ~1 GB per GPU on Qwen4, as can a
        smaller KV type or the vision encoder on the CPU), but Phase 4 sized the context before it ran. When
        the user asked for the largest context, grow it again from the tuned value, spending only the VRAM
        the sweep freed, so the free VRAM left by Phase 4.6 stays as it was. Returns (params, result).
        """
        try:
            current_c = int(self._get_param(params, '-c', '--ctx-size', default='0'))
            target = int(target_context or 0)
        except (TypeError, ValueError):
            return params, sweep_result
        if sweep_result is sweep_baseline or not current_c or current_c >= target:
            return params, sweep_result
        freed = int(self._freed_context_tokens(params, sweep_baseline.get('vram'), sweep_result.get('vram'))
                    * self.CONTEXT_REGROW_SAFETY)
        if freed < max(4096, current_c // 10):
            return params, sweep_result
        goal = min(target, (current_c + freed) // 256 * 256)
        yield {'action': 'log', 'message': f"\n[PHASE 7] The sweep freed VRAM for ~{freed} more tokens of context. "
                                           f"Growing the context from {current_c} toward {goal}..."}
        # The editor must hold the winner, resets included; the search then works on the plain values
        yield {'action': 'update_params', 'params': self._editor_params(params)}
        clean = {k: v for k, v in params.items() if v != 'REMOVE'}
        # predict=False: the last load test's VRAM predates the sweep's changes; goal is already the prediction
        grown = yield from self._tune_context_size_adaptive(clean, strategy, goal, start_ctx=current_c,
                                                            back_fill=False, predict=False)
        new_c = int(grown.get('-c', current_c))
        if new_c <= current_c:
            yield {'action': 'log', 'message': f"> No larger context loaded: keeping {current_c}."}
            yield {'action': 'update_params', 'params': self._editor_params(params)}
            return params, sweep_result
        result = yield from self._run_final_benchmark({**params, **grown}, label='Final configuration (larger context)')
        if not result['success']:
            yield {'action': 'log', 'message': f"> The larger context was unstable: keeping {current_c}."}
            yield {'action': 'update_params', 'params': self._editor_params(params)}
            return params, sweep_result
        yield {'action': 'log', 'message': f"> Context {current_c} -> {new_c} with the sweep's settings "
                                           f"({self._format_result(result)})."}
        return {**params, **grown}, result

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