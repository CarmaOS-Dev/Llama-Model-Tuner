# core/gguf_reader.py
"""
Minimal, dependency-free GGUF metadata reader.

Reads only the header (key/value metadata and the tensor table, not tensor data), so it is
instant even for 100 GB models. Used to detect model features before launching the server:

  * Multi-Token-Prediction layers needed by `--spec-type draft-mtp` (llama-server aborts when the
    model does not have them),
  * per-layer embedding tables (PLE / "engram", e.g. Qwen4) that llama.cpp keeps in the CPU or
    reads lazily from disk, so they must not be counted as VRAM,
  * whether `-sm tensor` (tensor parallelism) is available for the architecture.
"""

import os
import re
import struct

_GGUF_MAGIC = b'GGUF'

# GGUF value types
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL, _STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(13)

_SCALAR_FORMATS = {
    _UINT8: '<B', _INT8: '<b', _UINT16: '<H', _INT16: '<h', _UINT32: '<I', _INT32: '<i',
    _FLOAT32: '<f', _BOOL: '<?', _UINT64: '<Q', _INT64: '<q', _FLOAT64: '<d',
}

# Arrays longer than this (tokenizer vocab, merges...) are skipped instead of decoded.
_MAX_ARRAY_ITEMS = 64

_SPLIT_RE = re.compile(r'^(.*)-(\d{5})-of-(\d{5})\.gguf$', re.IGNORECASE)

# Per-layer token embedding table. llama.cpp creates it as a layer-INPUT tensor, so it always lives in
# the CPU (RAM, or mapped from disk when lazy) and never in VRAM.
PLE_TENSOR = 'per_layer_token_embd.weight'

# Architectures whose loader flags the PLE table with TENSOR_READ_LAZY (llama.cpp v1.1.1, src/models/*.cpp).
# With --lazy-mode on (or auto and the tensor > 4 GiB) its rows are read from disk on demand.
LAZY_PLE_ARCHS = {'qwen4exp', 'gemma4', 'deepseek41', 'hy_v4_flash'}

# llm_arch_supports_sm_tensor() == false in llama.cpp v1.1.1 (src/llama-arch.cpp): '-sm tensor' aborts the load.
SM_TENSOR_UNSUPPORTED_ARCHS = {
    'apertus', 'bailingmoe3', 'bitnet', 'bloom', 'clover_moe', 'deepseek2', 'deepseek32', 'dots3note', 'falcon-h1',
    'flint', 'gemma3n', 'glm-dsa', 'granitehybrid', 'grok', 'hy_v4', 'hy_v4_flash', 'inkling2', 'inkling2_loop',
    'jais', 'jamba', 'kimi-k3', 'kimi-k31', 'kimi-linear', 'laguna', 'limite', 'mamba', 'mamba2', 'mellum',
    'minicpm3', 'minimax-01', 'minimax-m2', 'minimax-m3', 'mistral-large4', 'mistral4', 'mpt', 'nemotron_h',
    'nemotron_h_moe', 'olmo2', 'olmoe', 'plamo2', 'qwen3tts', 'raon1', 'refact', 't5', 'xing4_0', 'zaya1',
}


class _Reader:
    def __init__(self, fh):
        self.fh = fh

    def read(self, fmt):
        size = struct.calcsize(fmt)
        data = self.fh.read(size)
        if len(data) != size:
            raise ValueError('Unexpected end of GGUF header')
        return struct.unpack(fmt, data)[0]

    def string(self):
        length = self.read('<Q')
        return self.fh.read(length).decode('utf-8', errors='replace')

    def skip_string(self):
        self.fh.seek(self.read('<Q'), 1)

    def value(self, vtype):
        if vtype in _SCALAR_FORMATS:
            return self.read(_SCALAR_FORMATS[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            item_type = self.read('<I')
            count = self.read('<Q')
            if count > _MAX_ARRAY_ITEMS:
                self._skip_array(item_type, count)
                return f'<array of {count}>'
            return [self.value(item_type) for _ in range(count)]
        raise ValueError(f'Unknown GGUF value type {vtype}')

    def _skip_array(self, item_type, count):
        if item_type in _SCALAR_FORMATS:
            self.fh.seek(struct.calcsize(_SCALAR_FORMATS[item_type]) * count, 1)
        elif item_type == _STRING:
            for _ in range(count):
                self.skip_string()
        else:
            for _ in range(count):
                self.value(item_type)


def _read_file(path, with_tensors=False):
    """Returns (metadata, {tensor name: bytes} or None). ({}, None) if the file cannot be read."""
    try:
        with open(path, 'rb') as fh:
            if fh.read(4) != _GGUF_MAGIC:
                return {}, None
            reader = _Reader(fh)
            version = reader.read('<I')
            if version < 2:
                return {}, None
            tensor_count = reader.read('<Q')
            kv_count = reader.read('<Q')
            metadata = {}
            for _ in range(kv_count):
                key = reader.string()
                metadata[key] = reader.value(reader.read('<I'))
            if not with_tensors:
                return metadata, None
            infos = []
            for _ in range(tensor_count):
                name = reader.string()
                n_dims = reader.read('<I')
                fh.seek(8 * n_dims + 4, 1)  # dims (uint64 each) + ggml type (uint32)
                infos.append((reader.read('<Q'), name))
            alignment = metadata.get('general.alignment', 32) or 32
            data_start = (fh.tell() + alignment - 1) // alignment * alignment
            data_size = os.path.getsize(path) - data_start
            # Tensor data is laid out by offset; each tensor's size (padding included) is the gap to the next.
            infos.sort()
            sizes = {}
            for idx, (offset, name) in enumerate(infos):
                end = infos[idx + 1][0] if idx + 1 < len(infos) else data_size
                sizes[name] = max(0, end - offset)
            return metadata, sizes
    except (OSError, ValueError, struct.error, MemoryError):
        return {}, None


def read_metadata(path):
    """Returns the GGUF key/value metadata as a dict, or {} if the file cannot be read."""
    return _read_file(path)[0]


def shard_paths(path):
    """All existing files of a split model (model-00001-of-00003.gguf ...), or [path] for a single file."""
    match = _SPLIT_RE.match(path or '')
    if not match:
        return [path]
    base, _, total = match.groups()
    paths = [f'{base}-{i:05d}-of-{total}.gguf' for i in range(1, int(total) + 1)]
    existing = [p for p in paths if os.path.isfile(p)]
    return existing or [path]


def read_tensor_sizes(path):
    """{tensor name: bytes} over every shard of the model, or None if the tensor table cannot be read."""
    sizes = {}
    for shard in shard_paths(path):
        _, shard_sizes = _read_file(shard, with_tensors=True)
        if shard_sizes is None:
            return None
        sizes.update(shard_sizes)
    return sizes


class ModelFeatures:
    """Performance-relevant facts about a GGUF model."""

    def __init__(self, metadata, tensor_sizes=None):
        self.metadata = metadata
        self.tensor_sizes = tensor_sizes
        self.architecture = metadata.get('general.architecture', '')
        arch = self.architecture

        def arch_key(name, default=None):
            return metadata.get(f'{arch}.{name}', default)

        self.block_count = arch_key('block_count', 0) or 0
        self.context_length = arch_key('context_length', 0) or 0
        self.expert_count = arch_key('expert_count', 0) or 0
        self.expert_used_count = arch_key('expert_used_count', 0) or 0
        self.mtp_layers = arch_key('nextn_predict_layers', 0) or 0
        self.name = metadata.get('general.name', '')
        # Hadamard-folded weights (prism.hadamard) refuse '-sm tensor' (llama.cpp v1.1.1)
        self.hadamard_folded = 'prism.hadamard.version' in metadata
        # Sampling defaults embedded by the converter (applied by llama.cpp when no --temp/--top-p... is given)
        self.sampling_defaults = {k[len('general.sampling.'):]: v for k, v in metadata.items()
                                  if k.startswith('general.sampling.')}

        sizes = tensor_sizes or {}
        self.ple_bytes = sizes.get(PLE_TENSOR, 0)
        # 'blk.40.nextn.eh_proj.weight' (trunk + MTP layer), 'nextn.pre_projection.weight' (MTP assistant files)
        self.mtp_tensors_present = any('nextn' in name for name in sizes) if tensor_sizes is not None else None

    @property
    def is_valid(self):
        return bool(self.architecture)

    @property
    def is_moe(self):
        return self.expert_count > 1

    @property
    def has_mtp(self):
        """MTP layers that llama.cpp can load. A trunk-only file (MTP head shipped as a separate sidecar GGUF)
        declares nextn_predict_layers but has no NextN tensors, and '--spec-type draft-mtp' aborts on it."""
        return self.mtp_layers > 0 and self.mtp_tensors_present is not False

    @property
    def mtp_in_sidecar(self):
        return self.mtp_layers > 0 and self.mtp_tensors_present is False

    @property
    def has_ple(self):
        return self.ple_bytes > 0

    @property
    def ple_lazy_capable(self):
        """The PLE table can be read on demand from disk with --lazy-mode."""
        return self.has_ple and self.architecture in LAZY_PLE_ARCHS

    @property
    def supports_sm_tensor(self):
        return bool(self.architecture) and self.architecture not in SM_TENSOR_UNSUPPORTED_ARCHS and not self.hadamard_folded


def get_model_features(path, with_tensors=True):
    """Features of the model at path (first shard of a split model is enough; every shard's tensor table is read)."""
    paths = shard_paths(path)
    metadata = read_metadata(paths[0]) if paths else {}
    if not metadata and path not in paths:
        metadata = read_metadata(path)
    tensor_sizes = read_tensor_sizes(path) if with_tensors and metadata else None
    return ModelFeatures(metadata, tensor_sizes)
