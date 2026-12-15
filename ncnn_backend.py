"""ncnn Vulkan inference using the existing DBV4 preprocessing and metadata."""

import importlib.util
import atexit
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
import platform
import queue as queue_module
import subprocess
import sys
import threading
import weakref
from typing import Sequence

import numpy as np
from PIL import Image

from dbv4 import DBV4Metadata, DBV4Preprocessor, infer_output_to_probabilities

_runtimes = weakref.WeakSet()


def _shutdown_vulkan(ncnn) -> None:
    # Windows can unload the Vulkan DLL before ncnn's native static destructor.
    # Release nets while the device still exists, then destroy the instance.
    for runtime in list(_runtimes):
        runtime.close()
    ncnn.destroy_gpu_instance()


def _register_vulkan_shutdown(ncnn) -> None:
    if (platform.system() == 'Windows'
            and callable(getattr(ncnn, 'destroy_gpu_instance', None))
            and not getattr(ncnn, '_dbv4_shutdown_registered', False)):
        atexit.register(_shutdown_vulkan, ncnn)
        ncnn._dbv4_shutdown_registered = True


def configure_vulkan_environment() -> None:
    """Apply the measured RADV synchronization workaround before instance creation."""
    if platform.system() != 'Linux':
        return
    for vendor in Path('/sys/class/drm').glob('card*/device/vendor'):
        try:
            is_amd = vendor.read_text().strip().lower() == '0x1002'
        except OSError:
            continue
        if is_amd:
            flags = [flag for flag in os.environ.get('RADV_DEBUG', '').split(',') if flag]
            if 'syncshaders' not in flags:
                flags.append('syncshaders')
                os.environ['RADV_DEBUG'] = ','.join(flags)
                print('[INFO] ncnn AMD RADV: shader同期を有効にします (syncshaders)。')
            return


def vulkan_device(ncnn, gpu_index: int) -> str:
    if not all(callable(getattr(ncnn, name, None)) for name in ('get_gpu_count', 'get_gpu_info')):
        raise RuntimeError('ncnn Python bindingにVulkan GPU APIがありません。Vulkan有効のビルドが必要です。')
    if gpu_index < 0:
        raise ValueError("GPU device index must be non-negative")
    _register_vulkan_shutdown(ncnn)
    count = ncnn.get_gpu_count()
    if gpu_index >= count:
        raise RuntimeError(f"ncnn Vulkan GPU {gpu_index} を利用できません (検出数: {count})")
    info = ncnn.get_gpu_info(gpu_index)
    name = info.device_name()
    # Reject ncnn CPU devices and known Mesa software implementations.
    if info.type() == 3 or any(part in name.lower() for part in ("llvmpipe", "softpipe", "lavapipe")):
        raise RuntimeError(f"ncnn Vulkan {gpu_index} はソフトウェアデバイスです: {name}")
    return name


_VK_DEVICE_LOCAL = 0x00000001
_VK_HOST_VISIBLE = 0x00000002
_VK_HOST_COHERENT = 0x00000004
_VK_HOST_CACHED = 0x00000008


def _is_ps4_radv_device(device_name: str) -> bool:
    return any(part in (device_name or '').lower()
               for part in ('liverpool', 'playstation 4', 'radv oberon'))


def select_fast_gtt_memory_type(memory_types, heap_flags) -> int | None:
    """First host-visible coherent GTT type that RADV serves at full bandwidth.

    On Liverpool the only uncached shared type (HOST_VISIBLE|HOST_COHERENT,
    neither DEVICE_LOCAL nor HOST_CACHED, on a non-device-local heap) streams
    at about 134 GiB/s even when physically in GTT, while the cached shared
    type and the host-visible device-local type spilled into GTT both stream
    at about 14 GiB/s (measured 2026-12-15). Activation
    buffers dominate inference traffic, so ncnn's stock blob type choice
    (device-local host-visible, spilling to GTT once VRAM fills) costs most
    of the 512 MiB-PS4 slowdown; weights alone cost little.
    """
    for index, (flags, heap_index) in enumerate(memory_types):
        if heap_index >= len(heap_flags) or heap_flags[heap_index] & _VK_DEVICE_LOCAL:
            continue
        if (flags & (_VK_HOST_VISIBLE | _VK_HOST_COHERENT)) == _VK_HOST_VISIBLE | _VK_HOST_COHERENT \
                and not flags & (_VK_DEVICE_LOCAL | _VK_HOST_CACHED):
            return index
    return None


def _query_vulkan_memory_types(gpu_index: int):
    """Enumerate Vulkan memory types via libvulkan; None when unavailable."""
    if platform.system() != 'Linux':
        return None
    try:
        import ctypes
        import struct

        vk = ctypes.CDLL('libvulkan.so.1')

        class InstanceCreateInfo(ctypes.Structure):
            _fields_ = [('sType', ctypes.c_uint32), ('pNext', ctypes.c_void_p),
                        ('flags', ctypes.c_uint32), ('pApplicationInfo', ctypes.c_void_p),
                        ('enabledLayerCount', ctypes.c_uint32),
                        ('ppEnabledLayerNames', ctypes.c_void_p),
                        ('enabledExtensionCount', ctypes.c_uint32),
                        ('ppEnabledExtensionNames', ctypes.c_void_p)]

        instance = ctypes.c_void_p()
        if vk.vkCreateInstance(ctypes.byref(InstanceCreateInfo(1, None, 0, None, 0, None, 0, None)),
                               None, ctypes.byref(instance)) != 0:
            return None
        try:
            count = ctypes.c_uint32(0)
            if vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count)) != 0 or not count.value:
                return None
            devices = (ctypes.c_void_p * count.value)()
            if vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices) != 0:
                return None
            chosen = devices[gpu_index] if gpu_index < count.value else devices[0]
            for handle in devices:
                props = ctypes.create_string_buffer(4096)
                vk.vkGetPhysicalDeviceProperties(handle, props)
                if 'liverpool' in props.raw[20:276].split(b'\0', 1)[0].decode(errors='ignore').lower():
                    chosen = handle
                    break
            raw = ctypes.create_string_buffer(2048)
            vk.vkGetPhysicalDeviceMemoryProperties(chosen, raw)
            type_count = struct.unpack_from('<I', raw, 0)[0]
            types = [struct.unpack_from('<II', raw, 4 + 8 * i) for i in range(min(type_count, 32))]
            heap_count = struct.unpack_from('<I', raw, 4 + 32 * 8)[0]
            heap_flags = [struct.unpack_from('<QII', raw, 8 + 32 * 8 + 16 * i)[1]
                          for i in range(min(heap_count, 32))]
            return types, heap_flags
        finally:
            vk.vkDestroyInstance(instance, None)
    except Exception:
        return None


def fast_gtt_memory_type_index(gpu_index: int) -> int | None:
    queried = _query_vulkan_memory_types(gpu_index)
    if queried is None:
        return None
    types, heap_flags = queried
    return select_fast_gtt_memory_type(types, heap_flags)


def _make_fast_gtt_blob_allocators(ncnn, gpu_index: int) -> list:
    """Preset blob/workspace allocators to the fast GTT type, when available."""
    allocator_type = getattr(ncnn, 'VkBlobAllocator', None)
    get_device = getattr(ncnn, 'get_gpu_device', None)
    if allocator_type is None or not callable(get_device):
        return []
    type_index = fast_gtt_memory_type_index(gpu_index)
    if type_index is None:
        print('[INFO] ncnn PS4 RADV: 高速な共有メモリタイプが見つからないため'
              '標準の活性化配置を使います。', flush=True)
        return []
    try:
        device = get_device(gpu_index)
        pair = []
        for _ in range(2):
            allocator = allocator_type(device)
            allocator.buffer_memory_type_index = type_index
            allocator.mappable = True
            allocator.coherent = True
            pair.append(allocator)
        probe = pair[0].fastMalloc(1024)
        if probe is None:
            raise RuntimeError('高速な共有メモリタイプで割り当てできません')
        pair[0].fastFree(probe)
    except Exception as exc:
        print(f'[WARN] ncnn PS4 RADV: 活性化配置の変更に失敗したため標準配置を使います: {exc}',
              flush=True)
        return []
    print(f'[INFO] ncnn PS4 RADV: 活性化バッファを高速な共有メモリタイプ '
          f'(type={type_index}) に配置します。', flush=True)
    return pair


def _attach_fast_gtt_blob_allocators(net, allocators) -> None:
    if not allocators:
        return
    opt = getattr(net, 'opt', None)
    if opt is None:
        return
    if hasattr(opt, 'blob_vkallocator'):
        opt.blob_vkallocator = allocators[0]
    if hasattr(opt, 'workspace_vkallocator') and len(allocators) > 1:
        opt.workspace_vkallocator = allocators[1]


def _amd_integrated_gpu_free_mib(ncnn, gpu_index: int) -> int | None:
    """Free VRAM+GTT on an integrated AMD device, or None if not applicable.

    RADV reports a visible-VRAM heap holding a redistributed fraction
    (2/3) of VRAM+GTT on APUs, and ncnn's heap budget follows that heap
    only. Integrated-GPU allocations can nevertheless be placed in
    either domain, so the kernel-reported total is the usable budget.
    """
    if platform.system() != 'Linux':
        return None
    vendor_id = device_id = gpu_type = None
    get_info = getattr(ncnn, 'get_gpu_info', None)
    if callable(get_info):
        try:
            info = get_info(gpu_index)
            vendor_id = info.vendor_id()
            device_id = info.device_id()
            gpu_type = info.type()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            vendor_id = device_id = gpu_type = None
    if gpu_type == 0:
        # Discrete GPU: keep the device-local heap budget; GTT is staging only.
        return None
    chosen = None
    for device in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
        if not (device / 'mem_info_vram_total').is_file():
            continue
        if vendor_id is not None:
            try:
                if (int((device / 'vendor').read_text().strip(), 0) != vendor_id
                        or int((device / 'device').read_text().strip(), 0) != device_id):
                    continue
            except (OSError, ValueError):
                continue
        chosen = device
        break
    if chosen is None:
        return None
    try:
        total = sum(int((chosen / name).read_text()) for name in
                    ('mem_info_vram_total', 'mem_info_gtt_total'))
        used = sum(int((chosen / name).read_text()) for name in
                   ('mem_info_vram_used', 'mem_info_gtt_used'))
    except (OSError, ValueError):
        return None
    free_mib = (total - used) // 1048576
    return free_mib if free_mib > 0 else None


def memory_budgets_mib(ncnn=None, gpu_index: int = 0) -> tuple[int | None, int | None]:
    """Read available RAM and the selected device's usable GPU memory.

    The GPU figure is ncnn's heap budget, raised to the total free
    VRAM+GTT on integrated AMD devices (see _amd_integrated_gpu_free_mib).
    """
    ram = gpu = None
    try:
        if platform.system() == 'Linux':
            fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
            ram = int(fields['MemAvailable'].split()[0]) // 1024
        elif platform.system() == 'Windows':
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        'total_phys', 'avail_phys', 'total_page', 'avail_page',
                        'total_virtual', 'avail_virtual', 'avail_extended')]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                ram = status.avail_phys // 1048576
        else:
            ram = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') // 1048576
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    if ncnn is not None:
        try:
            # Native ncnn reports this budget in MiB, for this device only.
            value = int(ncnn.get_gpu_device(gpu_index).get_heap_budget())
            gpu = value if value > 0 else None
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
        total_free = _amd_integrated_gpu_free_mib(ncnn, gpu_index)
        if total_free is not None:
            gpu = total_free if gpu is None else max(gpu, total_free)
    return ram, gpu


def resolve_part_size_mib(device_name: str, requested: int | None,
                          model_prefix: Path | None = None, ncnn=None,
                          gpu_index: int = 0) -> int:
    """Choose streaming from memory headroom and actual FP32 weight size."""
    if requested is not None:
        if requested < 0:
            raise ValueError('--ncnn-part-size-mib must be nonnegative')
        return requested
    ps4_radv = platform.system() == 'Linux' and _is_ps4_radv_device(device_name)
    ram, gpu = memory_budgets_mib(ncnn, gpu_index)
    try:
        weights = model_prefix.with_suffix('.ncnn.bin').stat().st_size / 1048576 if model_prefix else None
    except OSError:
        weights = None
    if weights is not None:
        # Reserve room for activations, staging and CPU-side weight loading.
        # Measured FP32 resident peaks (PS4 ultra): process RSS grows by
        # about 0.5x the weight size while loading and device memory by
        # the weights plus activation pools (about 360 MiB). The factors
        # below keep roughly 2x headroom over those peaks; the former
        # 1.5x RAM estimate never selected residency on PS4.
        ram_needed, gpu_needed = weights + 1024, weights * 1.25 + 256
        limited = [budget for budget, needed in ((ram, ram_needed), (gpu, gpu_needed))
                   if budget is not None and budget < needed]
        size = 0
        if limited:
            # Choose the largest power-of-two target that fits the measured
            # budget, rather than splitting every small-memory device at 128.
            targets = []
            if ram is not None:
                targets.append(float(ram - 1024))
            if gpu is not None:
                targets.append((gpu - 256) / 1.25)
            target = max(64, min(targets))
            size = 64
            while size * 2 <= target:
                size *= 2
        if ps4_radv and weights > 128 and size > 128:
            # Liverpool reset during a 1024 MiB target / 1215 MiB section,
            # despite the reported RAM/GPU budgets, so positive section
            # targets stay capped at the measured 128 MiB. Residency (0)
            # is not capped: the full FP32 set was measured resident and
            # stable on this device, and the budget check above already
            # requires it to fit with headroom.
            size = 128
            print('[INFO] ncnn PS4 RADV: 大きな区間でGPUリセットが報告されたため、'
                  '自動分割目安を実機検証済みの128 MiB以下に制限します。', flush=True)
        print(f'[INFO] ncnn メモリ自動設定: 空きRAM={ram if ram is not None else "不明"} MiB, '
              f'GPUメモリ予算={gpu if gpu is not None else "不明"} MiB, 重み={weights:.0f} MiB; '
              f'分割目安={size} MiB (0=常駐)。', flush=True)
        return size
    if ps4_radv:
        print('[INFO] ncnn PS4 RADV: 省メモリ分割推論を自動選択します (128 MiB)。', flush=True)
        return 128
    return 0


def ensure_ncnn_model(model_prefix: Path, source_repo: str,
                      input_size: int, label_count: int) -> None:
    param = model_prefix.with_suffix(".ncnn.param")
    weights = model_prefix.with_suffix(".ncnn.bin")
    manifest = model_prefix.with_suffix(".ncnn.json")
    if param.is_file() and weights.is_file():
        if manifest.is_file():
            cached = json.loads(manifest.read_text(encoding="utf-8"))
            if (cached.get("source_repo") == source_repo
                    and cached.get("input_size") == input_size
                    and cached.get("label_count") == label_count
                    and cached.get("fp16") is False):
                return
    if not source_repo:
        raise FileNotFoundError(f"ncnnモデルがありません: {param}, {weights}")
    # DBV4_NCNN_CONVERTER selects the conversion route: "auto" (default:
    # onnx2ncnn when its binaries are available, otherwise pnnx; onnx2ncnn
    # failure falls back to pnnx), "pnnx" (existing route only), or
    # "onnx2ncnn" (official ONNX via onnx2ncnn + ncnnoptimize, no fallback).
    converter = os.environ.get("DBV4_NCNN_CONVERTER", "auto")
    if converter not in ("pnnx", "onnx2ncnn", "auto"):
        raise ValueError(
            "DBV4_NCNN_CONVERTERはpnnx/onnx2ncnn/autoのいずれかです: " + converter
        )
    if converter != "pnnx":
        from convert_onnx2ncnn_model import (ONNX_REPOS, convert_onnx,
                                             find_ncnnoptimize, find_onnx2ncnn)

        tools_ready = (
            source_repo in ONNX_REPOS
            and find_onnx2ncnn() is not None
            and find_ncnnoptimize() is not None
        )
        if tools_ready:
            print(f"[INFO] ncnn変換: onnx2ncnn経路を試します (DBV4_NCNN_CONVERTER={converter})。", flush=True)
            try:
                convert_onnx(source_repo, model_prefix.parent, input_size, label_count)
                return
            except Exception as exc:
                if converter == "onnx2ncnn":
                    raise RuntimeError(
                        f"onnx2ncnn変換に失敗しました ({source_repo}): {exc}"
                    ) from exc
                print(f"[WARN] ncnn変換: onnx2ncnn経路に失敗したためpnnx経路へフォールバックします: {exc}", flush=True)
        elif converter == "onnx2ncnn":
            raise RuntimeError(
                "onnx2ncnn変換に必要なONNX repo対応または"
                "onnx2ncnn/ncnnoptimize実行ファイルがありません: " + source_repo
            )
        else:
            print("[INFO] ncnn変換: onnx2ncnnを利用できないためpnnx経路を使います。", flush=True)
    try:
        if (importlib.util.find_spec("torch") is None
                and platform.system() == "Linux"
                and platform.machine() == "x86_64"):
            print("[INFO] ncnn変換用のCPU版PyTorchを導入します。", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "torch", "torchvision",
                            "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
        dependencies = [name for name in ("torch", "timm", "pnnx")
                        if importlib.util.find_spec(name) is None]
        if dependencies:
            print("[INFO] ncnn初回変換用ライブラリを導入します: " + ", ".join(dependencies), flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", *dependencies], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "ncnn初回変換用ライブラリの導入に失敗しました。別のマシンで"
            "convert_ncnn_model.pyを実行し、model.ncnn.param/binを"
            f"{model_prefix.parent}へコピーできます: {exc}"
        ) from exc
    from convert_ncnn_model import convert

    try:
        convert(source_repo, model_prefix.parent, input_size, label_count)
    except Exception as exc:
        raise RuntimeError(
            f"ncnnモデル変換に失敗しました ({source_repo}): {exc}。"
            "Hugging Faceのアクセス権、空きメモリ、pnnxの演算対応を確認してください。"
        ) from exc


class NcnnRuntimeModel:
    """Expose the same prediction methods as the ONNX Runtime model."""

    batch_limit = 1  # pnnx exports a fixed batch-one graph.

    def __init__(self, metadata: DBV4Metadata, preprocessor: DBV4Preprocessor,
                 model_prefix: Path, gpu_index: int = 0,
                 precision: str = "fp32") -> None:
        configure_vulkan_environment()
        try:
            import ncnn
        except ImportError as exc:
            raise RuntimeError("ncnn Python bindingがありません。ncnnをインストールしてください。") from exc
        device_name = vulkan_device(ncnn, gpu_index)
        self.device_name = device_name
        self.gpu_index = gpu_index
        self._vk_blob_allocators = []
        binding = getattr(ncnn, 'ncnn', ncnn)
        self.binding_info = {
            'version': getattr(ncnn, '__version__', getattr(binding, '__version__', None)),
            'package_path': getattr(ncnn, '__file__', None),
            'binding_path': getattr(binding, '__file__', None),
        }
        binding_path = self.binding_info['binding_path']
        if binding_path and Path(binding_path).is_file():
            self.binding_info['sha256'] = hashlib.sha256(Path(binding_path).read_bytes()).hexdigest()
        param = model_prefix.with_suffix(".ncnn.param")
        weights = model_prefix.with_suffix(".ncnn.bin")
        missing = [str(path) for path in (param, weights) if not path.is_file()]
        if missing:
            raise FileNotFoundError("ncnnモデルがありません: " + ", ".join(missing))
        self.metadata = metadata
        self.preprocessor = preprocessor
        self.net = ncnn.Net()
        _runtimes.add(self)
        self.net.opt.use_vulkan_compute = True
        self.net.opt.use_fp16_storage = precision != "fp32"
        self.net.opt.use_fp16_packed = precision in ("fp16-packed", "fp16-arithmetic")
        self.net.opt.use_fp16_arithmetic = precision == "fp16-arithmetic"
        self.net.set_vulkan_device(gpu_index)
        self._apply_fast_gtt_blob_allocators(self.net, ncnn)
        if self.net.load_param(str(param)) != 0:
            raise RuntimeError(f"ncnn paramの読み込みに失敗しました: {param}")
        if self.net.load_model(str(weights)) != 0:
            raise RuntimeError(f"ncnn binの読み込みに失敗しました: {weights}")
        self.options = {name: bool(getattr(self.net.opt, name)) for name in (
            'use_vulkan_compute', 'use_fp16_storage', 'use_fp16_packed', 'use_fp16_arithmetic',
            'use_packing_layout', 'use_subgroup_ops', 'use_winograd_convolution',
            'use_sgemm_convolution', 'use_bf16_storage', 'use_bf16_packed',
            'use_shader_local_memory', 'use_local_pool_allocator')
            if hasattr(self.net.opt, name)}
        inputs = list(self.net.input_names())
        outputs = list(self.net.output_names())
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"ncnnモデルは単一入出力が必要です: inputs={inputs}, outputs={outputs}")
        self.input_name, self.output_name = inputs[0], outputs[0]
        print(f"[INFO] ncnn Vulkan GPU {gpu_index} ({device_name}): {metadata.profile_name}, "
              f"{precision}, ラベル数 {metadata.label_count}")

    def _apply_fast_gtt_blob_allocators(self, net, ncnn_module) -> None:
        """On PS4 RADV, keep the preset allocators alive for the net's lifetime."""
        if not _is_ps4_radv_device(getattr(self, 'device_name', '')):
            return
        allocators = _make_fast_gtt_blob_allocators(
            ncnn_module, getattr(self, 'gpu_index', 0))
        _attach_fast_gtt_blob_allocators(net, allocators)
        keep = getattr(self, '_vk_blob_allocators', None)
        if keep is None:
            keep = self._vk_blob_allocators = []
        keep.extend(allocators)

    def predict_images(self, images: Sequence[Image.Image]):
        return self.predict_preprocessed(
            np.stack([self.preprocessor(image) for image in images])
        ) if images else []

    def close(self) -> None:
        net = getattr(self, 'net', None)
        if net is not None:
            net.clear()
            self.net = None
        allocators = getattr(self, '_vk_blob_allocators', None)
        if allocators:
            allocators.clear()

    def predict_preprocessed(self, batch_nchw: np.ndarray):
        import ncnn

        results = []
        for sample in batch_nchw:
            # ncnn.Mat borrows NumPy storage; keep this array alive through extract.
            sample = np.ascontiguousarray(sample, dtype=np.float32)
            if sample.ndim != 3 or sample.shape[0] != 3:
                raise ValueError(f"ncnn入力はCHW 3チャネルが必要です: {sample.shape}")
            extractor = self.net.create_extractor()
            try:
                status = extractor.input(self.input_name, ncnn.Mat(sample))
                if status != 0:
                    raise RuntimeError(f"ncnn入力に失敗しました: status={status}")
                status, output = extractor.extract(self.output_name)
                if status != 0:
                    raise RuntimeError(f"ncnn推論に失敗しました: status={status}")
                # Retain only NumPy-owned output across validation errors.
                raw = np.asarray(output).reshape(-1).copy()
            finally:
                output = None
                extractor = None
            if raw.size != self.metadata.label_count:
                raise ValueError(
                    f"ncnn出力ラベル数が一致しません: {raw.size} != {self.metadata.label_count}"
                )
            results.append(infer_output_to_probabilities(raw))
        return results


class StreamingNcnnRuntimeModel(NcnnRuntimeModel):
    """Execute unchanged graph sections with one section resident at a time.

    Each section is reused across up to four images before it is released.
    The loader thread builds the next section while the GPU works on the
    current one. When the whole weight set fits the RAM and device budgets,
    every section stays resident so later cycles never re-read or rebuild.
    This trades model reloads and CPU/GPU transfers for a lower memory peak.
    Memory-based selection or an explicit size enables this runtime.
    """

    batch_limit = 4  # Reuse each loaded section across a bounded logical batch.

    def __init__(self, metadata, preprocessor, model_prefix, gpu_index=0,
                 precision='fp32', part_size_mib=128, batch_limit=4):
        from partition_ncnn_model import partition_model

        if batch_limit is None or int(batch_limit) < 1:
            raise ValueError('Streaming batch limit must be a positive integer')
        self.batch_limit = int(batch_limit)
        self.part_directory, self.parts = partition_model(model_prefix, part_size_mib)
        self.gpu_index = gpu_index
        # Read budgets before the provisional first-section load below:
        # freed Vulkan buffers stay in the driver BO cache briefly, which
        # depresses both the heap budget and sysfs free memory right
        # after close() and would wrongly disable residency.
        budgets = None
        try:
            import ncnn as _ncnn

            budgets = memory_budgets_mib(_ncnn, gpu_index)
        except Exception:
            budgets = None
        first = self.part_directory / self.parts[0]['param']
        super().__init__(metadata, preprocessor,
                         Path(str(first)[:-len('.ncnn.param')]), gpu_index, precision)
        self.close()
        self._prepare_streaming_state(budgets=budgets)
        print(f'[INFO] ncnn streaming: {len(self.parts)} sections, '
              f'largest {max(p["bytes"] for p in self.parts) / 1048576:.1f} MiB weights',
              flush=True)

    def _prepare_streaming_state(self, prefetch: bool | None = None,
                                 budgets: tuple[int | None, int | None] | None = None) -> None:
        """Create the section loader state; tests may set up without a GPU."""
        self._prefetch_stop = object()
        self._inference_lock = threading.Lock()
        self._prefetch_queue = queue_module.Queue()
        self._slot_lock = threading.Lock()
        self._slot_index = None
        self._slot_net = None
        self._slot_error = None
        self._prefetch_enabled = False
        self._loader = None
        # Resident cache: released section nets stay loaded while they fit in
        # the RAM budget so later images skip their weight transfers/parsing.
        self._resident_budget_mib = 0
        self._resident_bytes = 0
        self._resident_lock = threading.Lock()
        self._resident_cache = OrderedDict()
        if prefetch is None:
            if budgets is None:
                import ncnn

                budgets = memory_budgets_mib(ncnn, self.gpu_index)
            ram_mib, gpu_budget = budgets
            largest_mib = max(part['bytes'] for part in self.parts) / 1048576
            # The loader keeps at most one more section resident; devices that
            # cannot report a budget stay on the synchronous execution path.
            if gpu_budget is None:
                print('[INFO] ncnn streaming: GPUメモリ予算を取得できないため先読みは無効です。', flush=True)
            elif gpu_budget >= largest_mib * 2 + 512 and len(self.parts) > 1:
                self._prefetch_enabled = True
                print(f'[INFO] ncnn streaming: GPUメモリ予算 {gpu_budget} MiBで'
                      f'次区間の重み転送 (最大 {largest_mib:.0f} MiB) を先読みし、GPU実行と並行させます。',
                      flush=True)
            else:
                print(f'[INFO] ncnn streaming: GPUメモリ予算 {gpu_budget} MiBでは'
                      f'2区間分 ({largest_mib * 2:.0f} MiB) の先読みが保持できません。'
                      '同期ロードで実行します。', flush=True)
            # Measured on the PS4: the win comes only from eliminating every
            # reload, so cache all sections or none (partial caching still
            # rebuilds sections and shows no gain). Require one section of
            # headroom on the device budget for activations/slot, and allow
            # the RAM side to read slightly below the weight total because
            # resident pages are the (reclaimable) partition file cache.
            if len(self.parts) > 1:
                total_mib = sum(part['bytes'] for part in self.parts) / 1048576
                device_fits = gpu_budget is not None and total_mib + 512 <= gpu_budget
                ram_fits = ram_mib is None or total_mib <= ram_mib + 512
                if device_fits and ram_fits:
                    self._resident_budget_mib = int(total_mib) + 1
                    print(f'[INFO] ncnn streaming: 全区間 {total_mib:.0f} MiBの重みを'
                          '常駐させ、再循環時の再読み込みを排除します。', flush=True)
                else:
                    print(f'[INFO] ncnn streaming: 全区間 {total_mib:.0f} MiBの常駐は'
                          f'空きRAM {ram_mib} MiB / GPU予算 {gpu_budget} MiBには'
                          '収まらないため無効です。先読みのみで実行します。', flush=True)
        else:
            self._prefetch_enabled = bool(prefetch)
        if self._prefetch_enabled and self._loader is None:
            self._loader = threading.Thread(target=self._prefetch_loop, daemon=True,
                                            name='dbv4-ncnn-prefetch')
            self._loader.start()

    def _build_section_net(self, index: int):
        import ncnn

        part = self.parts[index]
        net = ncnn.Net()
        try:
            for name, value in self.options.items():
                setattr(net.opt, name, value)
            net.set_vulkan_device(self.gpu_index)
            self._apply_fast_gtt_blob_allocators(net, ncnn)
            if net.load_param(str(self.part_directory / part['param'])) != 0:
                raise RuntimeError(f'Cannot load ncnn section {index}')
            if net.load_model(str(self.part_directory / part['bin'])) != 0:
                raise RuntimeError(f'Cannot load ncnn section weights {index}')
            return net
        except Exception:
            try:
                net.clear()
            except Exception:
                pass
            raise

    def _prefetch_loop(self) -> None:
        """Build the next section into the free slot while inference runs."""
        while True:
            index = self._prefetch_queue.get()
            # Drain to the most recent request; superseded builds are skipped.
            while True:
                try:
                    newest = self._prefetch_queue.get_nowait()
                except queue_module.Empty:
                    break
                if newest is self._prefetch_stop:
                    return
                index = newest
            if index is self._prefetch_stop:
                return
            try:
                net = self._build_section_net(index)
            except Exception as exc:  # Publish so the main thread can fall back.
                with self._slot_lock:
                    self._slot_index, self._slot_net, self._slot_error = index, None, exc
                continue
            with self._slot_lock:
                self._slot_index, self._slot_net, self._slot_error = index, net, None

    def _drop_stale_slot(self, wanted: int) -> None:
        with self._slot_lock:
            index, net = self._slot_index, self._slot_net
            if index is None or index == wanted:
                return
            self._slot_index, self._slot_net, self._slot_error = None, None, None
        if net is not None:
            self._discard_net(net)

    def _acquire_section_net(self, index: int):
        if self._prefetch_enabled:
            with self._slot_lock:
                slot_index, slot_net, slot_error = (
                    self._slot_index, self._slot_net, self._slot_error)
                if slot_index == index:
                    self._slot_index, self._slot_net, self._slot_error = None, None, None
            if slot_index == index:
                if slot_net is not None:
                    # A cached copy of the same section must not stack budget.
                    self._drop_resident(index)
                    return slot_net
                print(f'[WARN] ncnn streaming: 区間 {index} の先読みに失敗したため'
                      f'同期ロードに切り替えます: {slot_error}', flush=True)
        with self._resident_lock:
            net = self._resident_cache.pop(index, None)
            if net is not None:
                self._resident_bytes -= self.parts[index]['bytes']
        if net is not None:
            return net
        return self._build_section_net(index)

    def _drop_resident(self, index: int) -> None:
        with self._resident_lock:
            net = self._resident_cache.pop(index, None)
            if net is not None:
                self._resident_bytes -= self.parts[index]['bytes']
        if net is not None:
            self._discard_net(net)

    def _release_section_net(self, index: int, net) -> None:
        if self._resident_budget_mib <= 0:
            self._discard_net(net)
            return
        evicted = []
        with self._resident_lock:
            stale = self._resident_cache.get(index)
            if stale is not None and stale is not net:
                evicted.append(stale)
                self._resident_bytes -= self.parts[index]['bytes']
            self._resident_cache[index] = net
            self._resident_bytes += self.parts[index]['bytes']
            while self._resident_bytes > self._resident_budget_mib * 1048576:
                oldest_index, oldest = self._resident_cache.popitem(last=False)
                if oldest is net:
                    # Only the just-used section remains; accept it without
                    # eviction so the cache can never loop forever.
                    self._resident_cache[oldest_index] = oldest
                    break
                self._resident_bytes -= self.parts[oldest_index]['bytes']
                evicted.append(oldest)
                if not self._resident_cache:
                    break
        for oldest in evicted:
            self._discard_net(oldest)

    def _request_prefetch(self, index: int) -> None:
        if not self._prefetch_enabled:
            return
        with self._resident_lock:
            if index in self._resident_cache:
                return
        self._prefetch_queue.put(index)

    def _discard_net(self, net) -> None:
        try:
            net.clear()
        except Exception:  # Native teardown is best effort.
            pass

    def predict_preprocessed(self, batch_nchw):
        # Server workers share this runtime. Reloading/clearing a section must
        # finish before another request can replace the same native net.
        with self._inference_lock:
            return self._predict_sections(batch_nchw)

    def _predict_sections(self, batch_nchw):
        import ncnn

        samples = list(batch_nchw)
        results = []
        # Bound intermediate CPU activations even for direct callers with large batches.
        for offset in range(0, len(samples), self.batch_limit):
            tensors = [np.ascontiguousarray(sample, dtype=np.float32)
                       for sample in samples[offset:offset + self.batch_limit]]
            for tensor in tensors:
                if tensor.ndim != 3 or tensor.shape[0] != 3:
                    raise ValueError(f'ncnn入力はCHW 3チャネルが必要です: {tensor.shape}')
            sections = len(self.parts)
            for index, part in enumerate(self.parts):
                print(f'[ncnn streaming] section {index + 1}/{sections} '
                      f'({len(tensors)} images)', flush=True)
                self._drop_stale_slot(index)
                net = self._acquire_section_net(index)
                self._request_prefetch((index + 1) % sections)
                extractor = output = mat = None
                try:
                    for sample_index, tensor in enumerate(tensors):
                        try:
                            extractor = net.create_extractor()
                            # ncnn.Mat borrows NumPy storage; the list keeps the
                            # array alive through extract, so no clone is needed.
                            mat = ncnn.Mat(tensor)
                            if extractor.input(part['input'], mat) != 0:
                                raise RuntimeError(f'Cannot input ncnn section {index}')
                            status, output = extractor.extract(part['output'])
                            if status != 0:
                                raise RuntimeError(f'ncnn section {index} failed: {status}')
                            tensors[sample_index] = np.asarray(output).copy()
                        finally:
                            output = extractor = mat = None
                finally:
                    # Retain (or release) the net right after its last readback;
                    # the resident budget bounds how many sections may stack.
                    self._release_section_net(index, net)
                    net = None
            for tensor in tensors:
                raw = tensor.reshape(-1)
                if raw.size != self.metadata.label_count:
                    raise ValueError(f'ncnn label count mismatch: {raw.size} != {self.metadata.label_count}')
                results.append(infer_output_to_probabilities(raw))
        return results

    def close(self) -> None:
        loader = getattr(self, '_loader', None)
        if loader is not None:
            try:
                self._prefetch_queue.put(self._prefetch_stop)
            except Exception:
                pass
            if loader is not threading.current_thread():
                loader.join(timeout=2)
            self._loader = None
        net = getattr(self, '_slot_net', None)
        if net is not None:
            self._discard_net(net)
            self._slot_net = self._slot_index = self._slot_error = None
        cache = getattr(self, '_resident_cache', None)
        if cache:
            for net in list(cache.values()):
                if net is not None:
                    self._discard_net(net)
            cache.clear()
        self._resident_bytes = 0
        net = getattr(self, 'net', None)
        if net is not None:
            net.clear()
            self.net = None
        allocators = getattr(self, '_vk_blob_allocators', None)
        if allocators:
            allocators.clear()
