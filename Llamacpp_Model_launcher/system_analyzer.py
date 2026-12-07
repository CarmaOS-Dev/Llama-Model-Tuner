# system_analyzer.py

import os
import re
import subprocess
import platform

from Llamacpp_Model_launcher.core.platform_utils import IS_WINDOWS, IS_MACOS, get_subprocess_kwargs
from Llamacpp_Model_launcher.core.gguf_reader import get_model_features

# --- Optional Dependencies ---
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import pynvml
    PYNVML_AVAILABLE = True
    # --- FIX: REMOVED pynvml.nvmlInit() from module level ---
except ImportError:
    PYNVML_AVAILABLE = False
except Exception as e:
    # Handle cases where NVML might be present but fails to init (e.g., driver issues)
    print(f"[ANALYZER WARNING] pynvml could not be imported: {e}")
    PYNVML_AVAILABLE = False


# --- NEW: Centralized lifecycle management functions ---
def initialize_pynvml():
    """Initializes the NVML library. To be called once at app start."""
    global PYNVML_AVAILABLE
    if PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            print("[HARDWARE] PYNVML Initialized successfully.")
        except Exception as e:
            print(f"[ANALYZER WARNING] pynvml initialization failed: {e}")
            PYNVML_AVAILABLE = False

def shutdown_pynvml():
    """Shuts down the NVML library. To be called once at app exit."""
    global PYNVML_AVAILABLE
    # Check if the module was imported and our flag is still true
    if 'pynvml' in globals() and PYNVML_AVAILABLE:
        try:
            pynvml.nvmlShutdown()
            print("[HARDWARE] PYNVML Shutdown successfully.")
        except Exception as e:
            print(f"[ANALYZER WARNING] pynvml shutdown failed: {e}")
# --- END NEW ---


def normalize_pci_bus_id(bus_id):
    """'00000000:01:00.0' (NVML/nvidia-smi) and '0000:01:00.0' (llama.cpp) -> '01:00.0'."""
    parts = (bus_id or '').strip().lower().split(':')
    return ':'.join(parts[-2:]) if len(parts) >= 2 else ''


def _to_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def query_nvidia_smi(fields):
    """Returns a list of {field: value} per GPU (NVML index order), or None if the query fails."""
    try:
        process = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, check=True, timeout=15, **get_subprocess_kwargs())
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    rows = []
    for line in process.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(',')]
        if len(values) == len(fields):
            rows.append(dict(zip(fields, values)))
    return rows


class SystemAnalyzer:
    """
    A class to probe the user's system for hardware specs and analyze a GGUF model file.
    Designed to be used as a generator to provide real-time feedback.
    """
    def __init__(self):
        self.results = {
            "cpu_physical_cores": None,
            "cpu_logical_cores": None,
            "ram": {},
            "gpus": [],
            "model_size_gb": None,
            "model_architecture": "Unknown",
        }

    def _get_cpu_info(self):
        """Gets CPU core count."""
        yield "[ANALYSIS] Probing for CPU and RAM details..."
        if PSUTIL_AVAILABLE:
            self.results["cpu_logical_cores"] = psutil.cpu_count(logical=True)
            self.results["cpu_physical_cores"] = psutil.cpu_count(logical=False)
            yield f"> Found {self.results['cpu_physical_cores']} physical and {self.results['cpu_logical_cores']} logical CPU cores."
        else:
            self.results["cpu_logical_cores"] = os.cpu_count()
            yield f"> Found {self.results['cpu_logical_cores']} logical CPU cores (psutil not installed, physical count unavailable)."

    def _get_ram_info(self):
        """Gets total, used, and free system RAM."""
        if PSUTIL_AVAILABLE:
            ram_info = psutil.virtual_memory()
            total_gb = round(ram_info.total / (1024 ** 3), 2)
            used_gb = round(ram_info.used / (1024 ** 3), 2)
            free_gb = round(ram_info.available / (1024 ** 3), 2)
            self.results["ram"] = {"total_gb": total_gb, "used_gb": used_gb, "free_gb": free_gb}
            yield f"> Found {total_gb} GB of system RAM ({free_gb} GB available)."
        else:
            yield "> Could not determine system RAM (psutil library not installed)."

    def _get_gpu_info_pynvml(self):
        """Gets GPU info using the pynvml library (preferred for NVIDIA)."""
        # --- FIX: Removed nvmlInit() call. It is now managed globally. ---
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count == 0:
            yield "> pynvml found 0 NVIDIA GPUs."
            return

        yield f"> pynvml found {device_count} NVIDIA GPU(s)."
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_gb = round(mem_info.total / (1024 ** 3), 2)
            used_gb = round(mem_info.used / (1024 ** 3), 2)
            free_gb = round(mem_info.free / (1024 ** 3), 2)

            # Fetch Compute Capability (Try pynvml, fail silently to 0.0)
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                compute_cap = float(f"{major}.{minor}")
            except (AttributeError, pynvml.NVMLError):
                compute_cap = 0.0

            # PCI bus id + display flag: the only way to tell identical GPUs apart
            try:
                bus_id = pynvml.nvmlDeviceGetPciInfo(handle).busId
                pci_bus_id = normalize_pci_bus_id(bus_id.decode() if isinstance(bus_id, bytes) else bus_id)
            except (AttributeError, pynvml.NVMLError):
                pci_bus_id = ''
            try:
                display_active = bool(pynvml.nvmlDeviceGetDisplayActive(handle))
            except (AttributeError, pynvml.NVMLError):
                display_active = False

            vram_details = {"total_gb": total_gb, "used_gb": used_gb, "free_gb": free_gb}
            self.results["gpus"].append({"id": i, "name": name.strip(), "vram": vram_details, "compute_cap": compute_cap,
                                         "pci_bus_id": pci_bus_id, "display_active": display_active})
            yield f"  - GPU {i}: {name.strip()} [PCI {pci_bus_id or '?'}] ({total_gb} GB VRAM, {free_gb} GB free)"

    def _get_gpu_info_fallback(self):
        """Fallback method using nvidia-smi if pynvml is unavailable."""
        try:
            rows = query_nvidia_smi(['name', 'memory.total', 'memory.used', 'pci.bus_id', 'display_active',
                                     'compute_cap'])
            if rows is None:  # older drivers do not know compute_cap
                rows = query_nvidia_smi(['name', 'memory.total', 'memory.used', 'pci.bus_id', 'display_active'])
            if rows is None:
                rows = query_nvidia_smi(['name', 'memory.total', 'memory.used'])
            if rows is None:
                yield "> nvidia-smi not found. Could not detect NVIDIA GPUs."
                return
            if not rows:
                yield "> nvidia-smi found 0 NVIDIA GPUs."
                return

            yield f"> nvidia-smi found {len(rows)} NVIDIA GPU(s)."
            for i, row in enumerate(rows):
                total_gb = round(_to_float(row.get('memory.total')) / 1024, 2)
                used_gb = round(_to_float(row.get('memory.used')) / 1024, 2)
                free_gb = round(total_gb - used_gb, 2)
                pci_bus_id = normalize_pci_bus_id(row.get('pci.bus_id', ''))
                vram_details = {"total_gb": total_gb, "used_gb": used_gb, "free_gb": free_gb}
                self.results["gpus"].append({
                    "id": i, "name": row.get('name', 'GPU').strip(), "vram": vram_details,
                    "compute_cap": _to_float(row.get('compute_cap')),
                    "pci_bus_id": pci_bus_id,
                    "display_active": row.get('display_active', '').strip().lower() == 'enabled',
                })
                yield f"  - GPU {i}: {row.get('name', 'GPU').strip()} [PCI {pci_bus_id or '?'}] ({total_gb} GB VRAM, {free_gb} GB free)"

        except (FileNotFoundError, subprocess.CalledProcessError):
            yield "> nvidia-smi not found. Could not detect NVIDIA GPUs."
        except Exception as e:
            yield f"> An error occurred while running nvidia-smi: {e}"

    def _get_gpu_info_macos(self):
        """Detects Apple Silicon GPU info using unified memory."""
        if platform.machine() != "arm64":
            yield "> Intel Mac detected. GPU acceleration via Metal is limited on Intel Macs."
            return

        try:
            chip_result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, check=True
            )
            chip_name = chip_result.stdout.strip()
        except Exception:
            chip_name = "Apple Silicon"

        if PSUTIL_AVAILABLE:
            ram_info = psutil.virtual_memory()
            total_gb = round(ram_info.total / (1024 ** 3), 2)
            used_gb = round(ram_info.used / (1024 ** 3), 2)
            free_gb = round(ram_info.available / (1024 ** 3), 2)
        else:
            total_gb, used_gb, free_gb = 0.0, 0.0, 0.0

        vram_details = {"total_gb": total_gb, "used_gb": used_gb, "free_gb": free_gb}
        self.results["gpus"].append({
            "id": 0, "name": f"{chip_name} (Metal)", "vram": vram_details, "compute_cap": 0.0
        })
        yield f"  - GPU 0: {chip_name} (Metal) — {total_gb} GB unified memory ({free_gb} GB available)"

    def _get_gpu_info(self):
        """Detects GPU information, preferring pynvml on Windows and Metal on macOS."""
        yield "[ANALYSIS] Probing for available GPUs and VRAM..."

        if IS_MACOS:
            yield from self._get_gpu_info_macos()
        elif IS_WINDOWS:
            if PYNVML_AVAILABLE:
                try:
                    yield from self._get_gpu_info_pynvml()
                except Exception as e:
                    yield f"> pynvml failed with an error: {e}. Trying fallback..."
                    self.results["gpus"] = []
                    yield from self._get_gpu_info_fallback()
            else:
                yield "> pynvml library not installed. Falling back to nvidia-smi..."
                yield from self._get_gpu_info_fallback()
        else:
            yield "> GPU detection is not yet supported on this platform."

        if not self.results["gpus"]:
            yield "> No compatible GPUs detected on the system."

    def _get_model_info(self, model_path):
        """Gets model file size and architecture from the model's filename."""
        yield f"[ANALYSIS] Accessing model file at: {model_path}..."
        try:
            filename = os.path.basename(model_path)
            directory = os.path.dirname(model_path)

            multi_part_pattern = re.compile(r'-\d{5}-of-\d{5}\.gguf$', re.IGNORECASE)

            if multi_part_pattern.search(filename):
                yield "> Multi-part model pattern detected. Calculating total size..."
                base_name = multi_part_pattern.split(filename)[0]
                total_size_bytes = 0
                part_count = 0

                if not os.path.isdir(directory):
                    yield f"> ERROR: Model directory not found at '{directory}'."
                    self.results["model_architecture"] = "Directory Not Found"
                    return

                for part_filename in os.listdir(directory):
                    if part_filename.lower().startswith(base_name.lower()) and part_filename.lower().endswith('.gguf'):
                        part_path = os.path.join(directory, part_filename)
                        try:
                            size = os.path.getsize(part_path)
                            total_size_bytes += size
                            part_count += 1
                            yield f"  - Found part: {part_filename} ({round(size / (1024 ** 3), 2)} GB)"
                        except FileNotFoundError:
                            yield f"  - Warning: Could not access part {part_filename}"

                self.results["model_size_gb"] = round(total_size_bytes / (1024 ** 3), 2)
                yield f"> Found {part_count} parts. Total model size is {self.results['model_size_gb']} GB."

            else:
                yield "> Single-file model detected."
                file_size_bytes = os.path.getsize(model_path)
                self.results["model_size_gb"] = round(file_size_bytes / (1024 ** 3), 2)
                yield f"> Model file size is {self.results['model_size_gb']} GB."

            features = get_model_features(model_path)
            if features.is_valid:
                yield "[ANALYSIS] Reading architecture from GGUF metadata..."
                self.results["model_architecture"] = "Mixture of Experts (MoE)" if features.is_moe else "Dense"
                self.results["model_has_mtp"] = features.has_mtp
                self.results["model_gguf_arch"] = features.architecture
                yield (f"> GGUF architecture '{features.architecture}': {features.block_count} blocks"
                       + (f", {features.expert_count} experts ({features.expert_used_count} active)" if features.is_moe else "")
                       + (f", {features.mtp_layers} MTP layer(s) for speculative decoding" if features.has_mtp else ""))
                if features.mtp_in_sidecar:
                    yield ("> Model declares MTP layers but this GGUF has no MTP tensors (the MTP head is a separate "
                           "sidecar file). Add it with -md to use --spec-type draft-mtp.")
                if features.has_ple:
                    # The per-layer embedding table is a layer-input tensor: llama.cpp keeps it in the CPU (or reads
                    # it lazily from disk) and never offloads it. Size every VRAM calculation without it.
                    file_gb = self.results["model_size_gb"] or 0
                    ple_gb = round(features.ple_bytes / (1024 ** 3), 2)
                    self.results["model_file_size_gb"] = file_gb
                    self.results["model_ple_gb"] = ple_gb
                    self.results["model_ple_lazy"] = features.ple_lazy_capable
                    self.results["model_size_gb"] = round(max(0.1, file_gb - ple_gb), 2)
                    yield (f"> Per-layer embedding table (PLE/engram): {ple_gb} GB, kept off the GPU"
                           + (" and read from disk on demand with --lazy-mode" if features.ple_lazy_capable else " (system RAM)")
                           + f". GPU-offloadable weights: {self.results['model_size_gb']} GB.")
            else:
                yield "[ANALYSIS] Determining architecture from filename..."
                lower_filename = filename.lower()
                if ('moe' in lower_filename or
                        'mixture' in lower_filename or
                        'gpt-oss' in lower_filename or
                        re.search(r'a\d+b', lower_filename)):
                    self.results["model_architecture"] = "Mixture of Experts (MoE)"
                else:
                    self.results["model_architecture"] = "Dense"

            yield f"> Model architecture identified as: {self.results['model_architecture']}."

        except FileNotFoundError:
            yield f"> ERROR: Model file not found at '{model_path}'."
            self.results["model_architecture"] = "File Not Found"
        except Exception as e:
            yield f"> ERROR: Could not read model file. Reason: {e}"
            self.results["model_architecture"] = "Read Error"

    def get_live_ram_usage(self):
        """Returns free system RAM in GB as a float."""
        if PSUTIL_AVAILABLE:
            try:
                return round(psutil.virtual_memory().available / (1024 ** 3), 2)
            except Exception:
                return 0.0
        return 0.0

    def get_live_vram_usage(self):
        """
        Gets the current VRAM usage. Uses pynvml on Windows (NVIDIA),
        or unified memory stats on macOS Apple Silicon.
        Returns a dictionary or None if unavailable.
        """
        if IS_MACOS and platform.machine() == "arm64" and PSUTIL_AVAILABLE:
            try:
                ram_info = psutil.virtual_memory()
                return {0: {
                    "used_gb": round(ram_info.used / (1024 ** 3), 2),
                    "total_gb": round(ram_info.total / (1024 ** 3), 2)
                }}
            except Exception:
                return None

        if not PYNVML_AVAILABLE:
            # Same NVML index order as pynvml, so wizard nvml_id mappings stay valid
            rows = query_nvidia_smi(['memory.used', 'memory.total']) if IS_WINDOWS else None
            if not rows:
                return None
            return {i: {"used_gb": round(_to_float(r['memory.used']) / 1024, 2),
                        "total_gb": round(_to_float(r['memory.total']) / 1024, 2)}
                    for i, r in enumerate(rows)}

        try:
            device_count = pynvml.nvmlDeviceGetCount()
            vram_stats = {}
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                vram_stats[i] = {
                    "used_gb": round(mem_info.used / (1024 ** 3), 2),
                    "total_gb": round(mem_info.total / (1024 ** 3), 2)
                }
            return vram_stats
        except Exception as e:
            print(f"[ANALYZER ERROR] Could not get live VRAM usage: {e}")
            return None

    def run_analysis(self, model_path):
        """
        Runs the full system and model analysis process.
        This is a generator that yields status strings for live UI updates.
        """
        yield "[ANALYSIS STARTED]"
        yield from self._get_cpu_info()
        yield from self._get_ram_info()
        yield from self._get_gpu_info()
        if model_path:
            yield from self._get_model_info(model_path)
        else:
            yield "[ANALYSIS] Skipped model analysis because no path was provided."

        yield "[ANALYSIS COMPLETE]"
        return self.results