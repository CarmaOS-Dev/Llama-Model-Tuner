# core/fit_params.py
"""
Wrapper around `llama-fit-params` (llama.cpp v0.6+), the tool behind llama-server's `--fit`.

It reads only the GGUF metadata, so it answers in a second or two even for 100 GB models,
instead of loading the weights like a real server launch. Results go to stdout, logs to stderr:

    llama-fit-params -m model.gguf -np 1
    -c 262144 -ngl 65 -ts 31,34                      <- fitted CLI arguments

    (no -c: since llama.cpp v1.1.1 an explicit '-c 0' means "full context, never reduce it")

    llama-fit-params -m model.gguf -c 4096 -fitp on
    CUDA0 7252 205 268                               <- device, model, context, compute (MiB)
    Host 682 0 116

The tuning wizard uses it as a fast KV-cost probe and to show llama.cpp's own fit suggestion.
"""

import os
import re
import subprocess

from .llama_cli import find_tool
from .platform_utils import get_subprocess_kwargs

TOOL_NAME = 'llama-fit-params'
_TIMEOUT_S = 60

# Value-taking options forwarded from the model command: they change what gets allocated.
# Context size, layer counts, KV types and slot count are set by the callers.
_FORWARD_VALUE_FLAGS = {
    '-m', '--model', '-md', '--model-draft', '--spec-draft-model',
    '-dev', '--device', '-sm', '--split-mode', '-mg', '--main-gpu',
    '-ot', '--override-tensor', '-ncmoe', '--n-cpu-moe', '-ncffn', '--n-cpu-ffn', '--moe-cache-mib',
    '-ub', '--ubatch-size', '-b', '--batch-size', '-fa', '--flash-attn',
    '--spec-type', '--spec-draft-n-max', '-ngld', '--spec-draft-ngl', '--gpu-layers-draft', '--n-gpu-layers-draft',
    '-devd', '--spec-draft-device', '--device-draft',
    '-ctkd', '--cache-type-k-draft', '--spec-draft-type-k', '-ctvd', '--cache-type-v-draft', '--spec-draft-type-v',
    '--spec-draft-n-ubatch', '--moe-cache-cpu-share',
    # Loading: lazy PLE tables are mapped from disk instead of allocated; extra shards add tensors
    '-lm', '--load-mode', '-lzm', '--lazy-mode', '--shard', '--ple',
}
_FORWARD_SWITCHES = {'-cmoe', '--cpu-moe', '-nkvo', '--no-kv-offload', '--swa-full', '-nr', '--no-repack'}

_FITP_LINE = re.compile(r'^\s*(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$')
_FITTED_LINE = re.compile(r'^\s*(-c\s+\S+.*)$')


def find_executable(llamacpp_dir):
    return find_tool(llamacpp_dir, TOOL_NAME)


def _forwarded_args(params):
    """params: {flag: value} as used by the tuning wizard (None = switch, 'REMOVE' = absent)."""
    args = []
    for key, value in params.items():
        if value == 'REMOVE':
            continue
        if key in _FORWARD_SWITCHES:
            args.append(key)
        elif key in _FORWARD_VALUE_FLAGS and value not in (None, ''):
            args += [key, str(value)]
    return args


def run_fit_params(llamacpp_dir, params, extra_args, timeout=_TIMEOUT_S):
    """Runs llama-fit-params with the model options from params plus extra_args. Returns stdout or None."""
    executable = find_executable(llamacpp_dir)
    if not executable:
        return None
    try:
        proc = subprocess.run([executable] + _forwarded_args(params) + list(extra_args),
                              capture_output=True, text=True, encoding='utf-8', errors='ignore',
                              timeout=timeout, cwd=os.path.dirname(executable), **get_subprocess_kwargs())
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout or ''


def parse_fitp(stdout):
    """'-fitp on' output -> {device: {'model': MiB, 'context': MiB, 'compute': MiB}}."""
    result = {}
    for line in (stdout or '').splitlines():
        match = _FITP_LINE.match(line)
        if match:
            result[match.group(1)] = {'model': int(match.group(2)), 'context': int(match.group(3)),
                                      'compute': int(match.group(4))}
    return result


def parse_fitted_args(stdout):
    """'-c 262144 -ngl 65 -ts 31,34' -> {'-c': '262144', '-ngl': '65', '-ts': '31,34'}."""
    for line in (stdout or '').splitlines():
        match = _FITTED_LINE.match(line)
        if match:
            tokens = match.group(1).split()
            args, i = {}, 0
            while i < len(tokens):
                if tokens[i].startswith('-') and not re.match(r'^-\d', tokens[i]):
                    has_value = i + 1 < len(tokens) and not (tokens[i + 1].startswith('-')
                                                             and not re.match(r'^-\d', tokens[i + 1]))
                    args[tokens[i]] = tokens[i + 1] if has_value else None
                    i += 2 if has_value else 1
                else:
                    i += 1
            return args
    return {}


def fit_suggestion(llamacpp_dir, params, kv_type_k=None, kv_type_v=None):
    """llama.cpp's own fitted -c/-ngl/-ts(/-ncmoe...) for the model, or {} if unavailable."""
    # No -c: llama.cpp starts from the trained context and reduces it to fit (down to --fit-ctx)
    extra = ['-np', '1']
    if kv_type_k:
        extra += ['-ctk', kv_type_k]
    if kv_type_v:
        extra += ['-ctv', kv_type_v]
    return parse_fitted_args(run_fit_params(llamacpp_dir, params, extra))


def estimate_kv_cost(llamacpp_dir, params, ctx_a=8192, ctx_b=16384):
    """
    KV cost of the model with an f16 cache, from the context memory llama.cpp would allocate at two
    context sizes. Returns (mib_per_token, fixed_context_mib) or None.

    The slope is the per-token KV cost; the intercept is context memory that does not grow with -c
    (recurrent state of hybrid models, SWA window caches). Sizes above common SWA windows are used
    so the slope only reflects full-attention layers.
    """
    totals = []
    for ctx in (ctx_a, ctx_b):
        stdout = run_fit_params(llamacpp_dir, params, ['-c', str(ctx), '-np', '1', '-ngl', 'all', '-fit', 'off',
                                                       '-ctk', 'f16', '-ctv', 'f16', '-fitp', 'on'])
        devices = parse_fitp(stdout)
        if not devices:
            return None
        totals.append(sum(d['context'] for d in devices.values()))
    slope = (totals[1] - totals[0]) / float(ctx_b - ctx_a)
    if slope <= 0:
        return None
    return slope, max(0.0, totals[0] - slope * ctx_a)
