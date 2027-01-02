import argparse
import base64
import csv
import datetime
import glob
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
import webbrowser
import zlib
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import gpu_runtime
import memory_policy

import numpy as np
import onnxruntime as ort
from PIL import Image, features
from huggingface_hub import (
    get_hf_file_metadata,
    get_token,
    hf_hub_download,
    hf_hub_url,
    login,
)
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pillow_avif = None

try:
    import make_report
except ImportError:
    make_report = None

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda iterable, **kwargs: iterable

from dbv4 import (
    DBV4Metadata,
    DBV4Preprocessor,
    DBV4_RATING_NAMES,
    MODEL_PROFILES,
    adapt_input_layout,
    clone_profile,
    get_model_profile,
    infer_output_to_probabilities,
    select_output_name,
)

warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub.*")

SYSTEM_OS = platform.system()
IS_WINDOWS = SYSTEM_OS == "Windows"
IS_LINUX = SYSTEM_OS == "Linux"

if IS_WINDOWS:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "config.json")
REPORT_LOG_FILE = os.path.join(os.getcwd(), "report_log.json")
VALID_EXTS = (".webp", ".jpg", ".jpeg", ".png", ".bmp", ".avif")
# EX_NOPERM: Provider固有の失敗ではないため、自動選択の候補を落とさず停止する。
PROFILE_ACCESS_EXIT_CODE = 77


class ProfileAccessError(RuntimeError):
    pass

RATING_TAGS = {
    "general",
    "sensitive",
    "questionable",
    "explicit",
    *(f"sensitive_{i}" for i in range(10)),
    *(f"questionable_{i}" for i in range(10)),
    "sensitive_mild",
    "sensitive_high",
    *(f"sensitive_lvl{i}" for i in range(1, 7)),
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_profile": "ultra",
    "model_profiles": MODEL_PROFILES,
    "server_hosts": ["localhost", "google-colab", "100.xxx.xxx.xxx"],
    "server_port": 5000,
    "server_workers": 2,
    "server_max_request_mib": 128,
    "server_max_batch_images": 8,
    "server_tensorrt_batch_size": 2,
    "server_max_image_pixels": 80000000,
    "client_max_request_mib": 128,
    "client_upload_mode": "preprocessed",
    "client_timeout": 15,
    "client_startup_wait_seconds": 1800,
    "client_batch_timeout": 120,
    "openvino_gpu_device": "GPU.0",
    "general_threshold": 0.40,
    "rating_sublevel_thresholds_5way": [0.20, 0.40, 0.60, 0.80],
    "rating_severity_sensitive_upper_reference": 25.0,
    "rating_severity_questionable_upper_reference": 40.0,
    "record_rating_percentages": True,
    "record_raw_score": True,
    "raw_score_format": "{rating}_score:{raw_score:.4f}",
    "percentage_format": "{rating}:{percentage}%",
    "wallgen_move_min_rating": "R-15_0",
    "folder_names": {
        "general": "R-00",
        "sensitive_0": "R-15_0",
        "sensitive_1": "R-15_1",
        "sensitive_2": "R-15_2",
        "sensitive_3": "R-15_3",
        "sensitive_4": "R-15_4",
        "questionable_0": "R-17_0",
        "questionable_1": "R-17_1",
        "questionable_2": "R-17_2",
        "questionable_3": "R-17_3",
        "questionable_4": "R-17_4",
        "explicit": "R-18",
    },
}

APP_CONFIG: Dict[str, Any] = {}


class Colors:
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    MAGENTA = "\033[35m"
    RED = "\033[31m"
    GREY = "\033[90m"
    CYAN = "\033[36m"
    RESET = "\033[0m"


def safe_write(message: str, end: str = "\n") -> None:
    try:
        tqdm.write(message, end=end)
    except Exception:
        try:
            sys.stdout.write(message + end)
            sys.stdout.flush()
        except Exception:
            pass


def merge_defaults(target: Dict[str, Any], source: Dict[str, Any]) -> bool:
    changed = False
    for key, value in source.items():
        if key not in target:
            target[key] = json.loads(json.dumps(value))
            changed = True
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            changed = merge_defaults(target[key], value) or changed
    return changed


def migrate_legacy_config(config: Dict[str, Any]) -> bool:
    changed = False
    if not config.get("default_model_profile_ultra_migrated", False):
        if config.get("model_profile") == "balanced":
            config["model_profile"] = "ultra"
            print("[INFO] 旧デフォルトモデル balanced を ultra に更新しました。")
        config["default_model_profile_ultra_migrated"] = True
        changed = True
    if config.get("server_max_image_pixels") == 20000000:
        config["server_max_image_pixels"] = 80000000
        changed = True
    if config.get("client_upload_mode") == "optimized":
        config["client_upload_mode"] = "original"
        changed = True
    profiles = config.get("model_profiles", {})
    if not isinstance(profiles, dict):
        return changed
    migrations = {
        "lightweight": {
            "animetimm/mobilenetv4_conv_small.dbv4-full",
            "animetimm/caformer_m36.dbv4-full",
        },
        "balanced": {"animetimm/convformer_s36.dbv4-full"},
        "high": {"animetimm/swinv2_base_window8_256.dbv4-full"},
        "ultra": {"animetimm/convnextv2_huge.dbv4-full"},
    }
    for profile_name, legacy_repositories in migrations.items():
        profile = profiles.get(profile_name, {})
        if isinstance(profile, dict) and profile.get("repo_id") in legacy_repositories:
            replacement = MODEL_PROFILES[profile_name]
            profile["repo_id"] = replacement["repo_id"]
            if profile_name == "ultra":
                profile["metadata_repo_id"] = replacement["metadata_repo_id"]
                profile["model_external_files"] = clone_profile(
                    replacement["model_external_files"]
                )
                profile["vram_warning"] = replacement["vram_warning"]
            changed = True
    legacy_large = profiles.get("large", {})
    if (
        config.get("model_profile") == "large"
        and isinstance(legacy_large, dict)
        and legacy_large.get("repo_id") == "animetimm/eva02_large_patch14_448.dbv4-full"
    ):
        config["model_profile"] = "high"
        changed = True
    ultra_profile = profiles.get("ultra", {})
    current_ultra = MODEL_PROFILES["ultra"]
    if (
        isinstance(ultra_profile, dict)
        and ultra_profile.get("repo_id") == current_ultra["repo_id"]
        and ultra_profile.get("vram_warning") != current_ultra["vram_warning"]
    ):
        ultra_profile["vram_warning"] = current_ultra["vram_warning"]
        changed = True
    return changed


def load_config() -> Dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if not os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            print(f"[INFO] DBV4用コンフィグを生成しました: {CONFIG_FILE}")
        except OSError as exc:
            print(f"[WARN] config.jsonを生成できません: {exc}")
        return config
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            user_config = json.load(f)
        if not isinstance(user_config, dict):
            raise ValueError("config.json のルートがオブジェクトではありません")
        changed = merge_defaults(user_config, DEFAULT_CONFIG)
        changed = migrate_legacy_config(user_config) or changed
        if changed:
            try:
                with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                    json.dump(user_config, f, indent=4, ensure_ascii=False)
                print(f"[INFO] DBV4設定を更新しました: {CONFIG_FILE}")
            except OSError as exc:
                print(f"[WARN] config.jsonの更新を保存できません: {exc}")
        return user_config
    except Exception as exc:
        print(f"[WARN] config.jsonを読み込めないためデフォルト設定を使用します: {exc}")
        return config


APP_CONFIG = load_config()


def get_bar(probability: float, color: str, width: int = 5) -> str:
    filled = max(0, min(width, int(probability * width)))
    return f"{color}{'█' * filled}{Colors.GREY}{'░' * (width - filled)}{Colors.RESET}"


def resolve_exiftool_cmd(command: str) -> str:
    resolved = shutil.which(command) if not os.path.isabs(command) else command
    return resolved or command


# 既存XMPが壊れていて解析できないときにExifToolが返す診断。
# ファイル側の問題で、書き込み時にXMPを作り直せば解消するため、
# 表示せずに検出だけして自動修復へ回す。
XMP_CORRUPTION_DIAGNOSTIC = re.compile(
    r"^(?:Warning|Error): (?:(?:XMP format error \([^)]+\))|Invalid XMP|\[[Mm]inor\] Empty XMP)"
    r" - (?P<path>.+)$"
)


class ExifToolWrapper:
    def __init__(self, command: str = "exiftool") -> None:
        self.raw_command = command
        self.command = resolve_exiftool_cmd(command)
        self.process = None
        self.running = False
        self._stderr_thread = None
        self._corrupt_xmp_paths = set()
        self._state_lock = threading.Lock()

    def start(self) -> None:
        if self.running:
            return
        try:
            startupinfo = subprocess.STARTUPINFO() if IS_WINDOWS else None
            if IS_WINDOWS:
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            self.process = subprocess.Popen(
                [
                    self.command,
                    "-stay_open",
                    "True",
                    "-@",
                    "-",
                    "-common_args",
                    "-charset",
                    "filename=utf8",
                    "-lang",
                    "en",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                # ExifToolの診断出力をコマンド結果へ混ぜない。stderrをstdoutへ
                # 結合すると、Perlのlocale警告などが既存タグとして解釈される。
                # stderrは専用スレッドで読み続けてパイプ詰まりを防ぎ、XMP破損の
                # 診断だけを記録して書き込み時の自動修復に使う。
                stderr=subprocess.PIPE,
                startupinfo=startupinfo,
            )
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                name="exiftool-stderr",
                daemon=True,
            )
            self._stderr_thread.start()
            self.running = True
        except Exception as exc:
            print(f"[ERROR] ExifToolの起動に失敗しました: {exc}")

    def _drain_stderr(self) -> None:
        process = self.process
        stream = process.stderr if process else None
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                text = raw.decode("utf-8", errors="ignore").strip()
                if not text or self._note_diagnostic(text):
                    continue
                safe_write(f"[exiftool] {text}")
        except Exception:
            return

    def _note_diagnostic(self, line: str) -> bool:
        """既知のXMP破損診断を記録して非表示にする。表示すべき行はFalseを返す。"""
        match = XMP_CORRUPTION_DIAGNOSTIC.match(line)
        if not match:
            return False
        key = self._path_key(match.group("path"))
        with self._state_lock:
            self._corrupt_xmp_paths.add(key)
        return True

    @staticmethod
    def _path_key(path: str) -> str:
        return os.path.normcase(os.path.abspath(path))

    def _take_corrupt_flag(self, path: str) -> bool:
        key = self._path_key(path)
        with self._state_lock:
            if key in self._corrupt_xmp_paths:
                self._corrupt_xmp_paths.discard(key)
                return True
        return False

    def stop(self) -> None:
        if not self.running:
            return
        try:
            if self.process and self.process.stdin:
                self.process.stdin.write(b"-stay_open\nFalse\n")
                self.process.stdin.flush()
                self.process.stdin.close()
            if self.process:
                try:
                    self.process.wait(timeout=2)
                except Exception:
                    self.process.kill()
        except Exception:
            pass
        finally:
            thread = self._stderr_thread
            self._stderr_thread = None
            if thread is not None:
                thread.join(timeout=2)
            with self._state_lock:
                self._corrupt_xmp_paths.clear()
            self.process = None
            self.running = False

    def execute(self, arguments: Sequence[str]) -> str:
        if not self.running:
            self.start()
        if not self.running or not self.process or not self.process.stdin or not self.process.stdout:
            return ""
        try:
            for argument in arguments:
                self.process.stdin.write(str(argument).encode("utf-8") + b"\n")
            self.process.stdin.write(b"-execute\n")
            self.process.stdin.flush()
            output = []
            while True:
                line = self.process.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="ignore").strip()
                if text == "{ready}":
                    break
                output.append(text)
            return "\n".join(output)
        except Exception as exc:
            safe_write(f"[ERROR] ExifTool通信エラー: {exc}")
            self.stop()
            return ""

    def get_tags(self, path: str) -> List[str]:
        output = self.execute(["-XMP:Subject", "-s3", "-sep", ", ", "-fast", path])
        if not output or any(token in output for token in ("Error", "Warning", "File not found")):
            return []
        return [tag.strip() for tag in output.split(",") if tag.strip()]

    def write_tags(self, path: str, tags: Sequence[str]) -> bool:
        if not tags:
            return False
        common = ["-overwrite_original", "-P", "-m", "-sep", ", "]
        subject = f"-XMP:Subject={', '.join(tags)}"
        if self._take_corrupt_flag(path):
            # 読み取り時にXMP破損を検出済み。直接書き込むと
            # 「weren't updated due to errors」または無言のunchangedで
            # 失敗するため、最初から作り直す。
            return self._rebuild_and_write(path, common, subject)
        output = self.execute(common + [subject, path])
        if self._write_updated_files(output):
            return True
        if self._write_reported_errors(output):
            return self._rebuild_and_write(path, common, subject)
        if self._write_reported_unchanged(output):
            return True
        safe_write(f"[WARN] タグ書き込み失敗 ({os.path.basename(path)}): {output}")
        return False

    def _rebuild_and_write(self, path: str, common: Sequence[str], subject: str) -> bool:
        """壊れた既存XMPを捨ててXMP:Subjectを新規に書き込む。XMP以外は保持される。"""
        output = self.execute(list(common) + ["-XMP:all=", subject, path])
        if self._write_updated_files(output):
            safe_write(
                f"[INFO] 破損したXMPを再構築して書き込みました ({os.path.basename(path)})"
            )
            return True
        safe_write(f"[WARN] タグ書き込み失敗 ({os.path.basename(path)}): {output}")
        return False

    @staticmethod
    def _write_updated_files(output: str) -> bool:
        # 「0 image files updated」を成功と誤判定しないよう更新数を確認する。
        match = re.search(r"(?m)^\s*(\d+) image files? updated\s*$", output)
        return bool(match and int(match.group(1)) > 0)

    @staticmethod
    def _write_reported_unchanged(output: str) -> bool:
        return bool(re.search(r"(?m)^\s*\d+ image files? unchanged\s*$", output))

    @staticmethod
    def _write_reported_errors(output: str) -> bool:
        return "weren't updated due to errors" in output

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass


et_wrapper = ExifToolWrapper()


def build_providers(use_gpu: bool, provider=None, gpu_index=0,
                    directml_device_index=0, openvino_device=None,
                    tensorrt_lib_dir=None, target_vendor=None) -> List[Any]:
    names = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider",
             "tensorrt": "TensorrtExecutionProvider", "intel": "OpenVINOExecutionProvider",
             "directml": "DmlExecutionProvider", "migraphx": "MIGraphXExecutionProvider",
             "rocm": "ROCMExecutionProvider"}
    if provider == "webgpu":
        return []
    if provider == "cpu" or (not use_gpu and not provider):
        return ["CPUExecutionProvider"]
    if min(gpu_index, directml_device_index) < 0:
        raise ValueError("GPU device indices must be non-negative")
    available = ort.get_available_providers()
    if provider:
        candidates = [names[provider]]
    elif IS_WINDOWS:
        candidates = [names["directml"], names["tensorrt"], names["cuda"], names["intel"]]
    else:
        candidates = [names["intel"], names["tensorrt"], names["cuda"],
                      "ROCMExecutionProvider", names["migraphx"]]
    providers = []
    for name in candidates:
        if name not in available:
            if provider:
                raise RuntimeError(f"{name} unavailable: {available}")
            continue
        try:
            options = {"device_id": str(gpu_index)}
            if name == names["tensorrt"]:
                gpu_runtime.prepare_tensorrt(tensorrt_lib_dir)
                options = gpu_runtime.tensorrt_provider_options(gpu_index)
            elif name == names["cuda"]:
                gpu_runtime.prepare_cuda()
            elif name == names["intel"]:
                device = openvino_device or APP_CONFIG.get("openvino_gpu_device", "GPU.0")
                actual_name = gpu_runtime.prepare_openvino(device)
                print(f"[INFO] OpenVINO {device}: {actual_name}")
                # The GPU's default FP16 produced non-finite DBV4 outputs.
                # Keep the ONNX model's FP32 precision on the selected GPU.
                options = {"device_type": device, "load_config": json.dumps({
                    "GPU": {"INFERENCE_PRECISION_HINT": "f32",
                            "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1"}})}
            elif name == names["directml"]:
                gpu_runtime.validate_directml(directml_device_index, target_vendor)
                options = {"device_id": str(directml_device_index)}
            if target_vendor and name in (names["cuda"], names["tensorrt"]) and target_vendor != "nvidia":
                raise RuntimeError("CUDA/TensorRT require target vendor nvidia")
            if target_vendor and name == names["intel"] and target_vendor != "intel":
                raise RuntimeError("OpenVINO requires target vendor intel")
            if target_vendor and name in (names["migraphx"], "ROCMExecutionProvider") and target_vendor != "amd":
                raise RuntimeError("ROCm/MIGraphX require target vendor amd")
            providers.append((name, options))
            if provider == "tensorrt" and names["cuda"] in available:
                providers.append((names["cuda"], {"device_id": str(gpu_index)}))
        except (RuntimeError, OSError) as exc:
            if provider:
                raise
            print(f"[WARN] {name}を使用できません: {exc}")
    if not providers:
        raise RuntimeError("GPUプロバイダーを初期化できませんでした。")
    providers.append("CPUExecutionProvider")
    return providers


class RuntimeModel:
    def __init__(
        self,
        metadata: DBV4Metadata,
        preprocessor: DBV4Preprocessor,
        session: ort.InferenceSession,
        openvino_ultra_batch_limit: Optional[int] = None,
        available_ram_bytes: Optional[int] = None,
    ) -> None:
        self.metadata = metadata
        self.preprocessor = preprocessor
        self.session = session
        input_meta = session.get_inputs()[0]
        self.input_name = input_meta.name
        self.input_shape = input_meta.shape
        self.output_name = select_output_name(session.get_outputs(), metadata.label_count)
        self._openvino_ultra = (
            getattr(metadata, "profile_name", None) == "ultra"
            and "OpenVINOExecutionProvider" in session.get_providers()
        )
        # Concurrent runs would each hold their own activations on the shared
        # GPU memory, so inference stays serialized even when the batch
        # limit below allows several images in one run.
        self._serial_inference = self._openvino_ultra
        # Dynamic batches amplify activation memory on shared-memory Intel
        # GPUs. The loader sizes this cap from available RAM measured before
        # the model loads; without that measurement, stay at one image.
        self._batch_limit_cap = (
            max(1, int(openvino_ultra_batch_limit))
            if self._openvino_ultra and openvino_ultra_batch_limit is not None
            else (1 if self._openvino_ultra else None)
        )
        self._available_ram_bytes = available_ram_bytes
        self._inference_lock = threading.Lock()

    @property
    def batch_limit(self) -> Optional[int]:
        if not self.input_shape:
            return None
        value = self.input_shape[0]
        fixed = int(value) if isinstance(value, (int, np.integer)) else None
        return fixed if fixed is not None else self._batch_limit_cap

    def preprocess_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        batch = np.stack([self.preprocessor(image) for image in images], axis=0).astype(np.float32)
        return adapt_input_layout(batch, self.input_shape)

    def predict_images(self, images: Sequence[Image.Image]) -> List[np.ndarray]:
        if not images:
            return []
        return self._predict_input(self.preprocess_batch(images), len(images))

    def predict_preprocessed(self, batch_nchw: np.ndarray) -> List[np.ndarray]:
        batch = adapt_input_layout(batch_nchw, self.input_shape)
        for actual, expected in zip(batch.shape, self.input_shape):
            if isinstance(expected, int) and actual != expected:
                raise ValueError(f"前処理済みテンソルの形状がモデル入力と一致しません: {batch.shape}")
        return self._predict_input(batch, len(batch_nchw))

    def _predict_input(self, batch: np.ndarray, count: int) -> List[np.ndarray]:
        if self._serial_inference:
            # Enforce the limit here too, for callers outside the CLI/Server.
            limit = self.batch_limit
            if limit is not None and count > limit:
                raise ValueError(
                    f"OpenVINO ultraのバッチ上限は空きRAM判定で{limit}枚です。"
                    f"{count}枚は推論できません。"
                )
            with self._inference_lock:
                return self._run_input(batch, count)
        return self._run_input(batch, count)

    def _run_input(self, batch: np.ndarray, count: int) -> List[np.ndarray]:
        raw = self.session.run(
            [self.output_name],
            {self.input_name: batch},
        )[0]
        raw = np.asarray(raw)
        if raw.ndim == 1:
            raw = raw[None, :]
        if raw.ndim != 2:
            raise ValueError(f"DBV4 outputは2次元を想定しています: shape={raw.shape}")
        expected_shape = (count, self.metadata.label_count)
        if raw.shape != expected_shape:
            raise ValueError(
                f"DBV4 output shape mismatch: model={raw.shape}, expected={expected_shape}, "
                f"output={self.output_name}"
            )
        return [infer_output_to_probabilities(row) for row in raw]


def preprocessor_environment() -> Dict[str, str]:
    result = {"Pillow": Image.__version__, "NumPy": np.__version__}
    for name in ("jpg", "webp", "libtiff", "zlib"):
        result[name] = str(features.version(name))
    result["AVIF"] = str(getattr(pillow_avif, "__version__", "none"))
    return result


def sync_client_preprocessor_packages(server_environment: Any) -> None:
    if not isinstance(server_environment, dict):
        raise ClientCompatibilityError("Serverにライブラリ版情報がありません。Serverを更新してください。")
    if sys.prefix == sys.base_prefix:
        raise ClientCompatibilityError("Clientを仮想環境から起動してください。自動版合わせは仮想環境内だけで行います。")
    if os.environ.get("DBV4_PREPROCESS_SYNCED") == "1":
        raise ClientCompatibilityError("ライブラリを揃えた後も前処理結果が一致しません。画像コーデックの環境差を確認してください。")
    client_environment = preprocessor_environment()
    packages = []
    for key, package in (("Pillow", "Pillow"), ("NumPy", "numpy"),
                         ("AVIF", "pillow-avif-plugin")):
        version = server_environment.get(key)
        if version != client_environment[key]:
            if key == "AVIF" and version == "none":
                raise ClientCompatibilityError("ServerにはAVIFプラグインがありません。自動版合わせはできません。")
            if not isinstance(version, str) or not re.fullmatch(r"\d+(?:\.\d+){1,3}(?:\.post\d+)?", version):
                raise ClientCompatibilityError(f"Serverの{key}版情報が不正です。")
            packages.append(f"{package}=={version}")
    if not packages:
        raise ClientCompatibilityError("ライブラリの版は一致していますが前処理結果が異なります。画像コーデックを確認してください。")
    print(f"[INFO] Client仮想環境の前処理ライブラリをServerに合わせます: {', '.join(packages)}", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", *packages], check=True, timeout=180)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ClientCompatibilityError(f"前処理ライブラリの自動更新に失敗しました: {exc}") from exc
    os.environ["DBV4_PREPROCESS_SYNCED"] = "1"
    print("[INFO] 更新したライブラリを読み込むためClientを再起動します。", flush=True)
    try:
        os.execv(sys.executable, [sys.executable, *sys.argv])
    except OSError as exc:
        raise ClientCompatibilityError(f"Clientの再起動に失敗しました: {exc}") from exc
    raise ClientCompatibilityError("Clientの再起動に失敗しました。")


def preprocessor_probe_hash(preprocessor: DBV4Preprocessor, include_codecs: bool = True) -> str:
    digest = hashlib.sha256(b"dbv4-preprocess-probe-v2")
    for height, width in ((53, 67), (71, 43), (448, 448)):
        y, x = np.indices((height, width), dtype=np.uint16)
        pixels = np.stack(((x * 7 + y * 11) % 256, (x * 13 + y * 3) % 256,
                           (x * 5 + y * 17) % 256), axis=2).astype(np.uint8)
        tensor = preprocessor(Image.fromarray(pixels, "RGB")).astype("<f4")
        digest.update(np.asarray(tensor.shape, dtype="<i4").tobytes())
        digest.update(tensor.tobytes(order="C"))
    if include_codecs:
        environment = preprocessor_environment()
        digest.update(
            f"|Codecs:{environment['jpg']},{environment['webp']},"
            f"{environment['libtiff']},{environment['zlib']}|AVIF:{environment['AVIF']}".encode("ascii")
        )
    return digest.hexdigest()[:16]


def legacy_preprocessor_probe_hash(preprocessor: DBV4Preprocessor,
                                   server_environment: Dict[str, str]) -> str:
    """Compare with servers that included package versions in the core probe."""
    y, x = np.indices((53, 67), dtype=np.uint16)
    pixels = np.stack(((x * 7 + y * 11) % 256, (x * 13 + y * 3) % 256,
                       (x * 5 + y * 17) % 256), axis=2).astype(np.uint8)
    tensor = preprocessor(Image.fromarray(pixels, "RGB")).astype("<f4")
    versions = (f"Pillow:{server_environment['Pillow']}|"
                f"NumPy:{server_environment['NumPy']}").encode("ascii")
    return hashlib.sha256(versions + tensor.tobytes(order="C")).hexdigest()[:16]


def compatible_preprocess_format(path: str, client: Any, server: Any) -> bool:
    if not isinstance(client, dict) or not isinstance(server, dict):
        return False
    extension = os.path.splitext(path)[1].lower()
    image_format = {
        ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP",
        ".png": "PNG", ".avif": "AVIF", ".bmp": "BMP",
    }.get(extension)
    if os.path.isfile(path):
        try:
            with Image.open(path) as image:
                image_format = image.format
        except (OSError, ValueError):
            return False
    codec = {"JPEG": "jpg", "WEBP": "webp", "PNG": "zlib", "AVIF": "AVIF"}.get(image_format)
    if image_format == "BMP":
        return True
    return bool(codec and client.get(codec) and client.get(codec) == server.get(codec))


def load_runtime_model(
    use_gpu: bool,
    profile_name: str,
    model_repo: Optional[str] = None,
    model_file: Optional[str] = None,
    tags_file: Optional[str] = None,
    use_webgpu: bool = False,
    provider: Optional[str] = None,
    gpu_index: int = 0,
    directml_device_index: int = 0,
    webgpu_device_index: Optional[int] = None,
    openvino_device: Optional[str] = None,
    tensorrt_lib_dir: Optional[str] = None,
    target_vendor: Optional[str] = None,
    ncnn_precision: str = "fp32",
    status_callback: Optional[Any] = None,
    ncnn_part_size_mib: Optional[int] = None,
) -> RuntimeModel:
    if use_webgpu and provider not in (None, "webgpu"):
        raise ValueError("--webgpu conflicts with --provider")
    provider = "webgpu" if use_webgpu else provider
    use_webgpu = provider == "webgpu"
    use_gpu = provider != "cpu" and (use_gpu or provider is not None)
    # Size the OpenVINO ultra batch cap from headroom before the model,
    # its weights and GPU allocations consume that headroom themselves.
    available_ram = (
        memory_policy.available_ram_bytes() if profile_name == "ultra" else None
    )
    profiles = APP_CONFIG.get("model_profiles", MODEL_PROFILES)
    profile = get_model_profile(profile_name, profiles)
    if not profile.get("available", True):
        raise RuntimeError(str(profile.get("unavailable_reason", "このprofileは現在利用できません。")))
    if profile.get("access_notice"):
        print(f"[WARN] {profile_name}: {profile['access_notice']}")
    if profile.get("runtime_warning"):
        print(f"[WARN] {profile['runtime_warning']}")
    if status_callback:
        status_callback("モデルと前処理情報を読み込んでいます")
    ensure_profile_access(profile_name, profile)
    if use_gpu and profile.get("vram_warning"):
        print(f"[WARN] {profile['vram_warning']}")
    if provider == "ncnn":
        from pathlib import Path
        from ncnn_backend import (NcnnRuntimeModel, configure_vulkan_environment,
                                  ensure_ncnn_model, vulkan_device, resolve_part_size_mib)

        metadata = DBV4Metadata.load(
            profile, base_dir=SCRIPT_DIR, model_repo_override=model_repo,
            tags_file_override=tags_file, load_model=False,
        )
        preprocessor = DBV4Preprocessor.from_metadata(metadata)
        prefix = Path(model_file) if model_file else Path(SCRIPT_DIR) / ".dbv4" / "models" / profile_name / "model"
        if not prefix.is_absolute():
            prefix = Path(SCRIPT_DIR) / prefix
        if str(prefix).endswith(".ncnn.param"):
            prefix = Path(str(prefix)[:-len(".ncnn.param")])
        elif str(prefix).endswith(".ncnn.bin"):
            prefix = Path(str(prefix)[:-len(".ncnn.bin")])
        if status_callback:
            status_callback("ncnn Vulkanモデルを初期化しています")
        configure_vulkan_environment()
        try:
            import ncnn
        except ImportError as exc:
            raise RuntimeError("ncnn Python bindingがありません。ncnnをインストールしてください。") from exc
        device_name = vulkan_device(ncnn, gpu_index)
        if model_file is None:
            sample = preprocessor(Image.new("RGB", (640, 480), (127, 63, 191)))
            if sample.ndim != 3 or sample.shape[0] != 3 or sample.shape[1] != sample.shape[2]:
                raise ValueError(f"ncnn変換には正方形CHW入力が必要です: {sample.shape}")
            source_repo = model_repo or profile.get("metadata_repo_id", profile["repo_id"])
            ensure_ncnn_model(prefix, source_repo, int(sample.shape[1]), metadata.label_count)
        ncnn_part_size_mib = resolve_part_size_mib(
            device_name, ncnn_part_size_mib, prefix, ncnn, gpu_index)
        if ncnn_part_size_mib:
            from ncnn_backend import StreamingNcnnRuntimeModel
            runtime = StreamingNcnnRuntimeModel(metadata, preprocessor, prefix,
                                               gpu_index, ncnn_precision, ncnn_part_size_mib)
        else:
            runtime = NcnnRuntimeModel(metadata, preprocessor, prefix, gpu_index, ncnn_precision)
        runtime.part_size_mib = ncnn_part_size_mib
        runtime.predict_images([Image.new("RGB", (640, 480), (127, 63, 191))])
        return runtime
    metadata = DBV4Metadata.load(
        profile,
        base_dir=SCRIPT_DIR,
        model_repo_override=model_repo,
        model_file_override=model_file,
        tags_file_override=tags_file,
        load_model=True,
    )
    preprocessor = DBV4Preprocessor.from_metadata(metadata)
    providers = build_providers(
        use_gpu, provider, gpu_index, directml_device_index, openvino_device,
        tensorrt_lib_dir, target_vendor)
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    if use_webgpu:
        hardware = gpu_runtime.configure_webgpu(session_options, webgpu_device_index, target_vendor)
        print(f"[INFO] WebGPU選択デバイス: {hardware}")
    provider_names = {item[0] if isinstance(item, tuple) else item for item in providers}
    if "DmlExecutionProvider" in provider_names:
        gpu_runtime.configure_directml(session_options)
    if "OpenVINOExecutionProvider" in provider_names:
        gpu_runtime.configure_openvino(session_options)
    # A short startup probe verifies actual node execution, then profiling stops.
    profile_dir = tempfile.TemporaryDirectory(prefix="dbv4-gpu-") if use_gpu else None
    if profile_dir:
        session_options.enable_profiling = True
        session_options.profile_file_prefix = os.path.join(profile_dir.name, "ort")
    if status_callback:
        status_callback("GPU実行プロバイダを初期化しています" if use_gpu else "モデルを初期化しています")
    try:
        if use_webgpu:
            session = ort.InferenceSession(metadata.model_path, sess_options=session_options)
        else:
            session = ort.InferenceSession(
                metadata.model_path,
                sess_options=session_options,
                providers=providers,
            )
    except Exception as exc:
        if use_gpu:
            if profile_dir:
                profile_dir.cleanup()
            raise RuntimeError(f"DBV4 GPUプロバイダの初期化に失敗しました: {exc}") from exc
        session = ort.InferenceSession(
            metadata.model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
    session.disable_fallback()
    active = session.get_providers()
    family_label = "WD14 V3" if metadata.family == "wd14_v3" else "DBV4"
    print(f"[INFO] {family_label}モデル: {metadata.repo_id} ({metadata.profile_name})")
    print(f"[INFO] ラベル数: {metadata.label_count}")
    print(f"[INFO] metadata version: {metadata.metadata_version}")
    print(f"[INFO] 入力 shape: {session.get_inputs()[0].shape}")
    print(f"[INFO] アクティブプロバイダ: {active}")
    runtime = RuntimeModel(
        metadata, preprocessor, session,
        openvino_ultra_batch_limit=memory_policy.openvino_ultra_batch_limit(available_ram),
        available_ram_bytes=available_ram,
    )
    if getattr(runtime, "_openvino_ultra", False) is True:
        limit = runtime.batch_limit
        if runtime.input_shape and isinstance(runtime.input_shape[0], (int, np.integer)):
            print("[INFO] OpenVINO ultra: 固定バッチ入力のため入力仕様を維持し、推論を直列化します。")
        elif available_ram is None:
            print("[INFO] OpenVINO ultra省メモリ設定: 空きRAMを判定できないため、"
                  "推論を直列化し動的バッチを1枚に制限します。")
        else:
            message = (
                f"[INFO] OpenVINO ultraバッチ判定: 起動時の空きRAM "
                f"{available_ram / memory_policy.GIB:.1f} GiBのため"
                f"動的バッチ上限{limit}枚、推論は直列化します。"
            )
            if limit is not None and limit < memory_policy.OPENVINO_ULTRA_MAX_BATCH:
                required = memory_policy.openvino_ultra_required_available(limit + 1)
                message += f"（{limit + 1}枚には空きRAM {required / memory_policy.GIB:.1f} GiB必要）"
            print(message)
    if use_gpu:
        expected = {"WebGpuExecutionProvider"} if use_webgpu else {
            item[0] if isinstance(item, tuple) else item for item in providers
            if (item[0] if isinstance(item, tuple) else item) != "CPUExecutionProvider"}
        if provider == "tensorrt":
            expected = {"TensorrtExecutionProvider"}
        stopped = False
        try:
            if not expected.intersection(active):
                raise RuntimeError(f"Requested GPU EP unavailable: expected={expected}, active={active}")
            if "TensorrtExecutionProvider" in active:
                if status_callback:
                    status_callback("TensorRTエンジンを構築・検証しています")
                print("[INFO] TensorRTの起動検証中です。初回はエンジン構築が完了するまでServerは接続を受け付けません。", flush=True)
            elif status_callback:
                status_callback("GPUの起動検証を実行しています")
            # Verify node execution with one image; a dynamic batch cap is
            # headroom for real work, not a reason to allocate it at startup.
            probe_shape = session.get_inputs()[0].shape
            probe_count = (
                int(probe_shape[0])
                if probe_shape and isinstance(probe_shape[0], (int, np.integer))
                else 1
            )
            runtime.predict_images([Image.new("RGB", (640, 480), (127, 63, 191))]
                                   * probe_count)
            path = session.end_profiling()
            stopped = True
            executed = gpu_runtime.executed_providers(path)
            if not expected.intersection(executed):
                raise RuntimeError(f"Requested GPU EP executed no nodes: {executed}")
            print(f"[INFO] 起動検証で実行されたEP: {executed}")
        finally:
            if not stopped:
                session.end_profiling()
            profile_dir.cleanup()
    return runtime


def runtime_cli_options(args):
    return {name: getattr(args, name, None) for name in (
        "provider", "webgpu_device_index", "openvino_device", "tensorrt_lib_dir", "target_vendor")
    } | {name: getattr(args, name, 0) for name in ("gpu_index", "directml_device_index")} | {
        "ncnn_precision": getattr(args, "ncnn_precision", "fp32"),
        "ncnn_part_size_mib": getattr(args, "ncnn_part_size_mib", None)}


def _is_profile_access_denied(exc: RepositoryNotFoundError) -> bool:
    # 期限切れトークンではgated repoが401のRepositoryNotFoundErrorになる。
    # 本当に存在しないrepo/fileの404とは区別する。
    if isinstance(exc, GatedRepoError):
        return True
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) in (401, 403)


def ensure_profile_access(profile_name: str, profile: Dict[str, Any]) -> None:
    metadata_repo_id = profile.get("metadata_repo_id")
    if not profile.get("requires_manual_approval") and not metadata_repo_id:
        return
    repo_id = str(metadata_repo_id or profile["repo_id"])
    model_filename = str(
        profile.get("tags_file", "selected_tags.csv")
        if metadata_repo_id
        else profile.get("model_file", "model.onnx")
    )
    model_page_url = f"https://huggingface.co/{repo_id}"

    if not get_token():
        print("[INFO] Hugging Faceへ未ログインのため、ログインを開始します。")
        try:
            login(skip_if_logged_in=True)
        except Exception as exc:
            raise ProfileAccessError(
                f"Hugging Faceのログインに失敗しました: {exc}"
            ) from exc

    artifact_url = hf_hub_url(repo_id=repo_id, filename=model_filename)
    try:
        get_hf_file_metadata(artifact_url, token=True)
    except RepositoryNotFoundError as exc:
        if not _is_profile_access_denied(exc):
            raise
        opened = webbrowser.open(model_page_url, new=2)
        if opened:
            print(f"[INFO] アクセス申請・同意ページをブラウザで開きました: {model_page_url}")
        else:
            print(f"[WARN] ブラウザを開けませんでした。次のページを開いてください: {model_page_url}")
        print("[INFO] 利用条件への同意後、Hugging Faceへ再ログインしてください。")
        try:
            login(skip_if_logged_in=False)
            get_hf_file_metadata(artifact_url, token=True)
        except RepositoryNotFoundError as retry_exc:
            if not _is_profile_access_denied(retry_exc):
                raise
            raise ProfileAccessError(
                f"{profile_name}へアクセスできません。トークンの期限切れ、"
                "未承認または承認待ちの可能性があります。"
                "ブラウザで申請・同意を完了し、管理者の承認後に再実行してください。"
            ) from retry_exc
        except Exception as retry_exc:
            raise ProfileAccessError(
                f"Hugging Faceの再ログインまたはアクセス確認に失敗しました: {retry_exc}"
            ) from retry_exc


def warmup_runtime(runtime: RuntimeModel, batch_size: int) -> float:
    session = getattr(runtime, "session", None)
    active = session.get_providers() if session is not None else []
    compiling = {
        "TensorrtExecutionProvider",
        "OpenVINOExecutionProvider",
        "MIGraphXExecutionProvider",
        "DmlExecutionProvider",
    }
    if not any(
        (provider[0] if isinstance(provider, tuple) else provider) in compiling
        for provider in active
    ):
        return 0.0
    print(f"[INFO] コンパイル系EPのウォームアップ推論を実行します (batch={batch_size})...")
    started = time.time()
    image = Image.new("RGB", (512, 512), (0, 0, 0))
    runtime.predict_images([image] * max(1, batch_size))
    if batch_size > 1:
        runtime.predict_images([image])
    elapsed = time.time() - started
    print(f"[INFO] ウォームアップ完了 (所要時間: {elapsed:.2f}秒)。エンジンの準備が整いました。")
    return elapsed


def calculate_rating_severity(
    scores: Dict[str, float],
    base_rating: str,
    sensitive_reference: float,
    questionable_reference: float,
) -> float:
    values = [max(1e-6, min(1.0 - 1e-6, float(scores[name]))) for name in DBV4_RATING_NAMES]
    gen, sen, que, exp = values

    def pairwise_position(upper: float, lower: float) -> float:
        upper_logit = np.log(upper / (1.0 - upper))
        lower_logit = np.log(lower / (1.0 - lower))
        return float(1.0 / (1.0 + np.exp(-(upper_logit - lower_logit))))

    def score_position(score: float, reference_percent: float) -> float:
        return float(np.clip(np.log1p(score * 100.0) / np.log1p(reference_percent), 0.0, 1.0))

    if base_rating == "sensitive":
        lower = pairwise_position(sen, gen)
        upper = score_position(que, sensitive_reference)
        band = 1
    elif base_rating == "questionable":
        lower = pairwise_position(que, sen)
        upper = score_position(exp, questionable_reference)
        band = 2
    else:
        return 0.0 if base_rating == "general" else 1.0

    return float(np.clip((band + np.sqrt(lower * upper)) / 4.0, 0.0, 1.0))


def determine_rating_sublevel(base_rating: str, severity: float) -> str:
    if base_rating not in ("sensitive", "questionable"):
        return base_rating
    thresholds = APP_CONFIG.get("rating_sublevel_thresholds_5way", [0.20, 0.40, 0.60, 0.80])
    if len(thresholds) != 4:
        raise ValueError("rating_sublevel_thresholds_5way must contain exactly 4 values")
    band = 1 if base_rating == "sensitive" else 2
    local = float(np.clip(severity * 4.0 - band, 0.0, np.nextafter(1.0, 0.0)))
    for index, threshold in enumerate(thresholds):
        if local < float(threshold):
            return f"{base_rating}_{index}"
    return f"{base_rating}_4"


def calculate_rating(
    metadata: DBV4Metadata,
    probabilities: Sequence[float],
    rating_thresh: Optional[float],
    ignore_sensitive: bool,
    general_threshold: float,
    fname_disp: str = "",
) -> str:
    scores = metadata.get_rating_scores(probabilities)
    if scores["general"] >= general_threshold:
        base = "general"
    elif rating_thresh is not None:
        non_general = sum(scores[name] for name in DBV4_RATING_NAMES[1:])
        base = max(DBV4_RATING_NAMES[1:], key=scores.get) if non_general > rating_thresh else "general"
    else:
        base = max(DBV4_RATING_NAMES, key=scores.get)

    rating = base
    if base in ("sensitive", "questionable"):
        rating = determine_rating_sublevel(
            base,
            calculate_rating_severity(
                scores,
                base,
                float(APP_CONFIG.get("rating_severity_sensitive_upper_reference", 25.0)),
                float(APP_CONFIG.get("rating_severity_questionable_upper_reference", 40.0)),
            ),
        )
    if ignore_sensitive and rating.startswith("sensitive_"):
        rating = "general"

    if fname_disp:
        values = [scores[name] for name in DBV4_RATING_NAMES]
        bars = [
            get_bar(values[0], Colors.GREEN),
            get_bar(values[1], Colors.YELLOW),
            get_bar(values[2], Colors.MAGENTA),
            get_bar(values[3], Colors.RED),
        ]
        folder = folder_name_for_rating(rating)
        color = Colors.CYAN
        if rating == "general":
            color = Colors.GREEN
        elif rating.startswith("sensitive"):
            color = Colors.YELLOW
        elif rating.startswith("questionable"):
            color = Colors.MAGENTA
        elif rating == "explicit":
            color = Colors.RED
        safe_write(
            f"[{fname_disp}] Gen:{bars[0]}{values[0] * 100:04.1f}% "
            f"Sen:{bars[1]}{values[1] * 100:04.1f}% "
            f"Que:{bars[2]}{values[2] * 100:04.1f}% "
            f"Exp:{bars[3]}{values[3] * 100:04.1f}% "
            f"=> {color}[{folder}]{Colors.RESET}"
        )
    return rating


def format_score_tags(metadata: DBV4Metadata, probabilities: Sequence[float]) -> List[str]:
    scores = metadata.get_rating_scores(probabilities)
    result: List[str] = []
    raw_enabled = bool(APP_CONFIG.get("record_raw_score", True))
    pct_enabled = bool(APP_CONFIG.get("record_rating_percentages", True))
    raw_format = APP_CONFIG.get("raw_score_format", "{rating}_score:{raw_score:.4f}")
    pct_format = APP_CONFIG.get("percentage_format", "{rating}:{percentage}%")
    result.append(metadata.rating_tags_marker)
    for name in DBV4_RATING_NAMES:
        score = scores[name]
        if raw_enabled:
            try:
                result.append(raw_format.format(rating=name, cat=name, raw_score=score))
            except Exception:
                result.append(f"{name}_score:{score:.4f}")
        if pct_enabled:
            percentage = f"{score * 100:.1f}"
            try:
                result.append(pct_format.format(rating=name, cat=name, percentage=percentage))
            except Exception:
                result.append(f"{name}:{percentage}%")
    return result


def is_score_tag(tag: str) -> bool:
    return bool(
        re.match(r"^(general|sensitive|questionable|explicit)_score:[0-9.]+$", tag)
        or re.match(r"^(general|sensitive|questionable|explicit):[0-9.]+%$", tag)
    )


def extract_raw_rating_scores(
    metadata: DBV4Metadata,
    tags: Sequence[str],
) -> Optional[List[float]]:
    if metadata.rating_tags_marker not in tags:
        return None
    scores: Dict[str, float] = {}
    pattern = re.compile(r"^(general|sensitive|questionable|explicit)_score:([0-9.]+)$")
    for tag in tags:
        match = pattern.match(tag.strip())
        if match:
            try:
                scores[match.group(1)] = float(match.group(2))
            except ValueError:
                pass
    if any(name not in scores for name in DBV4_RATING_NAMES):
        return None
    return [scores[name] for name in DBV4_RATING_NAMES]


def preserve_existing_tags(tags: Sequence[str]) -> List[str]:
    return [
        tag.strip()
        for tag in tags
        if tag.strip()
        and tag.strip() not in RATING_TAGS
        and not is_score_tag(tag.strip())
        and not tag.strip().startswith("dbv4_model:")
    ]


def folder_name_for_rating(rating: str) -> str:
    mapping = APP_CONFIG.get("folder_names", {})
    folder_name = mapping.get(rating)
    if folder_name is None and isinstance(rating, str) and "_" in rating:
        folder_name = mapping.get(rating.split("_", 1)[0])
    return str(folder_name if folder_name is not None else rating)


def organize_file(
    file_path: str,
    rating: str,
    is_wallgen_unsorted: bool = False,
    base_dirs: Optional[Sequence[str]] = None,
) -> Tuple[bool, str]:
    folder_name = folder_name_for_rating(rating)
    try:
        source = os.path.abspath(file_path)
        source_dir = os.path.dirname(source)
        filename = os.path.basename(source)
        target_dir = os.path.join(source_dir, folder_name)
        target_path = os.path.join(target_dir, filename)
        if is_wallgen_unsorted and base_dirs:
            matches = [os.path.abspath(base) for base in base_dirs
                       if os.path.commonpath([source, os.path.abspath(base)]) == os.path.abspath(base)]
            if matches:
                base = max(matches, key=len)
                relative = os.path.relpath(source, base)
                target_path = os.path.join(
                    os.path.dirname(base),
                    os.path.basename(os.path.normpath(base)) + "_" + folder_name,
                    relative,
                )
                target_dir = os.path.dirname(target_path)
        if os.path.abspath(source_dir) == os.path.abspath(target_dir):
            return False, source
        os.makedirs(target_dir, exist_ok=True)
        if os.path.exists(target_path):
            stem, ext = os.path.splitext(filename)
            target_path = os.path.join(target_dir, f"{stem}_{uuid.uuid4().hex[:6]}{ext}")
        shutil.move(source, target_path)
        return True, target_path
    except Exception as exc:
        safe_write(f"[WARN] 移動失敗 {file_path}: {exc}")
        return False, file_path


def collect_images(paths: Sequence[str], recursive: bool = True) -> List[str]:
    collected: List[str] = []
    for raw_path in paths:
        candidates = glob.glob(raw_path, recursive=recursive) if "*" in raw_path or "?" in raw_path else [raw_path]
        for candidate in candidates:
            if os.path.isdir(candidate):
                print(f"[INFO] ディレクトリをスキャン中 (再帰={recursive}): {candidate}")
                if recursive:
                    for root, _, files in os.walk(candidate):
                        collected.extend(
                            os.path.join(root, name)
                            for name in files
                            if name.lower().endswith(VALID_EXTS)
                        )
                else:
                    try:
                        collected.extend(
                            os.path.join(candidate, name)
                            for name in os.listdir(candidate)
                            if os.path.isfile(os.path.join(candidate, name))
                            and name.lower().endswith(VALID_EXTS)
                        )
                    except OSError:
                        pass
            elif os.path.isfile(candidate) and candidate.lower().endswith(VALID_EXTS):
                collected.append(candidate)
    return sorted(set(collected))


def collect_wallgen_unsorted_image_groups(paths: Sequence[str]) -> Dict[str, List[str]]:
    groups: Dict[str, set] = {}
    excluded_dirs = {
        str(folder_name)
        for folder_name in APP_CONFIG.get("folder_names", {}).values()
        if folder_name
    }

    def add_group(directory: str, files: Sequence[str]) -> None:
        image_paths = [
            os.path.abspath(os.path.join(directory, name))
            for name in files
            if name.lower().endswith(VALID_EXTS)
        ]
        if image_paths:
            groups.setdefault(os.path.abspath(directory), set()).update(image_paths)

    for raw_path in paths:
        candidates = glob.glob(raw_path, recursive=True) if "*" in raw_path or "?" in raw_path else [raw_path]
        for candidate in candidates:
            if os.path.isdir(candidate):
                print(f"[INFO] wallgen未整理用の画像フォルダをスキャン中: {candidate}")
                for root, dirnames, files in os.walk(candidate):
                    current_name = os.path.basename(os.path.normpath(root))
                    if current_name in excluded_dirs or any(current_name.endswith("_" + name) for name in excluded_dirs):
                        dirnames[:] = []
                        continue
                    dirnames[:] = [
                        directory
                        for directory in dirnames
                        if directory not in excluded_dirs
                        and not any(directory.endswith("_" + name) for name in excluded_dirs)
                    ]
                    if dirnames:
                        continue
                    add_group(root, files)
            elif os.path.isfile(candidate) and candidate.lower().endswith(VALID_EXTS):
                add_group(os.path.dirname(os.path.abspath(candidate)), [os.path.basename(candidate)])

    return {directory: sorted(file_paths) for directory, file_paths in groups.items()}


WALLGEN_RATING_LEVELS = {
    "R-00": 0,
    **{f"R-15_{level}": 1 + level for level in range(5)},
    **{f"R-17_{level}": 6 + level for level in range(5)},
    "R-18": 11,
}


def wallgen_rating_priority(rating: str) -> int:
    if rating == "general":
        return 0
    if rating == "explicit":
        return 11
    if rating in ("sensitive", "questionable"):
        return 1 if rating == "sensitive" else 6
    match = re.fullmatch(r"(sensitive|questionable)_([0-4])", str(rating))
    if match:
        return (1 if match.group(1) == "sensitive" else 6) + int(match.group(2))
    return -1


def get_wallgen_unsorted_move_rating(
    ratings: Sequence[str], min_rating: Optional[str] = None,
) -> Optional[str]:
    minimum = min_rating or APP_CONFIG.get("wallgen_move_min_rating", "R-15_0")
    if minimum not in WALLGEN_RATING_LEVELS:
        raise ValueError(f"wallgen移動下限が不正です: {minimum}")
    best = max(ratings, key=wallgen_rating_priority, default=None)
    if best is not None and wallgen_rating_priority(best) >= WALLGEN_RATING_LEVELS[minimum]:
        return best
    return None


def organize_wallgen_unsorted_folder(
    file_paths: Sequence[str],
    rating: str,
    base_dirs: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, str], int]:
    if not file_paths or not rating:
        return {}, 0
    source_dirs = {os.path.dirname(os.path.abspath(path)) for path in file_paths}
    if len(source_dirs) != 1:
        raise ValueError("wallgen未整理フォルダ整理では1つの画像フォルダのみ指定してください。")
    source_dir = next(iter(source_dirs))
    moved_paths: Dict[str, str] = {}
    moved_count = 0
    for file_path in file_paths:
        moved, new_path = organize_file(file_path, rating, is_wallgen_unsorted=True, base_dirs=base_dirs)
        if moved:
            moved_count += 1
            moved_paths[os.path.abspath(file_path)] = os.path.abspath(new_path)
    if moved_count == len(file_paths) and os.path.isdir(source_dir):
        try:
            if not os.listdir(source_dir):
                os.rmdir(source_dir)
                safe_write(f"[INFO] wallgen未整理画像フォルダを削除: {source_dir}")
        except OSError as exc:
            safe_write(f"[WARN] 空フォルダの削除に失敗しました ({source_dir}): {exc}")
    return moved_paths, moved_count


class TagServerHandler(BaseHTTPRequestHandler):
    runtime: Optional[RuntimeModel] = None
    startup_stage = "モデルを読み込んでいます"
    startup_error: Optional[str] = None
    batch_limit_override: Optional[int] = None

    def _batch_limit(self) -> int:
        configured = max(1, int(APP_CONFIG.get("server_max_batch_images", 8)))
        model_limit = getattr(self.runtime, "batch_limit", None)
        limits = [configured]
        if model_limit is not None:
            limits.append(model_limit)
        if self.batch_limit_override is not None:
            limits.append(self.batch_limit_override)
        return min(limits)

    def _decode_image(self, data: bytes) -> Image.Image:
        with Image.open(io.BytesIO(data)) as image:
            pixel_limit = max(1, int(APP_CONFIG.get("server_max_image_pixels", 80000000)))
            if image.width * image.height > pixel_limit:
                raise ValueError(f"画像の画素数が上限({pixel_limit})を超えています。")
            return image.convert("RGB")

    def do_GET(self) -> None:
        if self.path != "/metadata":
            self._send_json_response(404, b'{}')
            return
        if not self.runtime:
            status = "error" if self.startup_error else "loading"
            body = json.dumps({"status": status, "stage": self.startup_stage,
                               "error": self.startup_error}, ensure_ascii=False).encode("utf-8")
            self._send_json_response(503, body)
            return
        body = json.dumps({
            **self.runtime.metadata.summary(),
            "batch_supported": True,
            "batch_limit": self._batch_limit(),
            "tensor_batch_supported": hasattr(self.runtime, "preprocessor"),
            "tensor_preprocess_probe_version": 2,
            "tensor_preprocess_hash": (
                preprocessor_probe_hash(self.runtime.preprocessor)
                if hasattr(self.runtime, "preprocessor") else None
            ),
            "tensor_preprocess_core_hash": (
                preprocessor_probe_hash(self.runtime.preprocessor, include_codecs=False)
                if hasattr(self.runtime, "preprocessor") else None
            ),
            "tensor_preprocess_environment": preprocessor_environment(),
        }, ensure_ascii=False).encode("utf-8")
        self._send_json_response(200, body)

    def _send_json_response(self, status: int, body: bytes) -> bool:
        try:
            compressed = "gzip" in getattr(self, "headers", {}).get("Accept-Encoding", "").lower() and len(body) >= 1024
            if compressed:
                body = gzip.compress(body, compresslevel=1)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return True
        except ConnectionError:
            return False

    def _read_request_body(self, length: int, client_ip: str, image_name: str) -> bytes:
        started = time.perf_counter()
        body = self.rfile.read(length)
        elapsed = max(time.perf_counter() - started, 1e-6)
        mib = len(body) / (1024 * 1024)
        original_header = self.headers.get("X-Original-Bytes", "")
        original_mib = int(original_header) / (1024 * 1024) if original_header.isdecimal() else None
        reduction = (
            f" | 原本: {original_mib:.2f} MiB"
            if original_mib is not None and original_mib > mib else ""
        )
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(
            f"[{timestamp}] {client_ip:<15} | File: {image_name} | "
            f"HTTP受信: {mib:.2f} MiB / {elapsed:.3f}s = {mib / elapsed:.2f} MiB/s"
            f"{reduction}",
            flush=True,
        )
        return body

    def do_POST(self) -> None:
        with self.server._worker_slots:
            self._handle_post()

    def _handle_post(self) -> None:
        if not self.runtime:
            body = json.dumps({"status": "error" if self.startup_error else "loading",
                               "stage": self.startup_stage, "error": self.startup_error},
                              ensure_ascii=False).encode("utf-8")
            self._send_json_response(503, body)
            return
        started = time.time()
        client_ip = self.client_address[0]
        image_name = urllib.parse.unquote(self.headers.get("X-Image-Name", "画像"))
        length = int(self.headers.get("Content-Length", "0"))
        size_kb = length / 1024
        size_text = f"{size_kb:.1f} KB" if size_kb <= 1024 else f"{size_kb / 1024:.2f} MB"
        received_at = datetime.datetime.now().strftime("%H:%M:%S")
        print(
            f"[{received_at}] {client_ip:<15} | File: {image_name} | "
            f"Size: {size_text} | Processing...",
            flush=True,
        )
        try:
            if not self.runtime:
                raise RuntimeError("DBV4 runtimeが初期化されていません。")
            max_request = max(1, int(APP_CONFIG.get("server_max_request_mib", 128))) * 1024 * 1024
            if length < 0 or length > max_request:
                self._send_json_response(413, json.dumps({"error": "HTTP本文がサイズ上限を超えています。"}).encode())
                return
            if self.path == "/tensor-batch":
                if self.headers.get("X-Model-Id") != self.runtime.metadata.repo_id:
                    raise ValueError("前処理済みテンソルのmodel_idが一致しません。")
                if self.headers.get("X-Metadata-Version") != self.runtime.metadata.metadata_version:
                    raise ValueError("前処理済みテンソルのmetadata versionが一致しません。")
                shape = json.loads(self.headers.get("X-Tensor-Shape", "null"))
                if not isinstance(shape, list) or len(shape) != 4 or any(
                    not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in shape
                ) or shape[1] != 3 or shape[0] > self._batch_limit():
                    raise ValueError("前処理済みテンソルの形状が不正です。")
                expected_bytes = 4
                for value in shape:
                    expected_bytes *= value
                if expected_bytes > max_request:
                    raise ValueError("前処理済みテンソルがサイズ上限を超えています。")
                encoded = self._read_request_body(length, client_ip, image_name)
                encoding = self.headers.get("X-Tensor-Encoding", "raw")
                if encoding == "zlib":
                    decoder = zlib.decompressobj()
                    data = decoder.decompress(encoded, expected_bytes + 1)
                    if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
                        raise ValueError("前処理済みテンソルの圧縮データが不正です。")
                elif encoding == "raw":
                    data = encoded
                else:
                    raise ValueError("前処理済みテンソルの圧縮形式が不正です。")
                if len(data) != expected_bytes:
                    raise ValueError("前処理済みテンソルのバイト数が一致しません。")
                tensor = np.frombuffer(data, dtype="<f4").reshape(shape)
                print(f"[INFO] {client_ip} | 推論開始: {shape[0]}枚", flush=True)
                inference_started = time.monotonic()
                predictions = self.runtime.predict_preprocessed(tensor)
                print(
                    f"[INFO] {client_ip} | 推論完了: {shape[0]}枚 / "
                    f"{time.monotonic() - inference_started:.2f}s",
                    flush=True,
                )
                body = json.dumps({
                    **self.runtime.metadata.summary(),
                    "probabilities": [prediction.astype(float).tolist() for prediction in predictions],
                }, ensure_ascii=False).encode("utf-8")
                if self._send_json_response(200, body):
                    print(f"[INFO] {client_ip} | 結果送信完了: {shape[0]}枚", flush=True)
                return
            if self.path == "/batch":
                request = json.loads(self._read_request_body(length, client_ip, image_name).decode("utf-8"))
                encoded_images = request.get("images") if isinstance(request, dict) else None
                if not isinstance(encoded_images, list) or not encoded_images:
                    raise ValueError("バッチ画像がありません。")
                limit = self._batch_limit()
                if len(encoded_images) > limit:
                    raise ValueError(f"バッチ上限は{limit}枚です。")
                images = []
                valid_indices = []
                errors = [None] * len(encoded_images)
                for index, encoded in enumerate(encoded_images):
                    try:
                        image = self._decode_image(base64.b64decode(encoded, validate=True))
                    except (OSError, ValueError) as exc:
                        errors[index] = str(exc)
                        print(f"[WARN] {client_ip} | Batch image {index + 1}: {exc}", flush=True)
                        continue
                    images.append(image)
                    valid_indices.append(index)
                predictions = self.runtime.predict_images(images) if images else []
                if len(predictions) != len(images):
                    raise ValueError("推論結果の枚数が一致しません。")
                positional_predictions = [None] * len(encoded_images)
                for index, prediction in zip(valid_indices, predictions):
                    positional_predictions[index] = prediction.astype(float).tolist()
                payload = {
                    **self.runtime.metadata.summary(),
                    "probabilities": positional_predictions,
                }
                if any(errors):
                    payload["errors"] = errors
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_json_response(200, body)
                return
            if self.path != "/":
                self._send_json_response(404, b'{}')
                return
            image = self._decode_image(self._read_request_body(length, client_ip, image_name))
            probabilities = self.runtime.predict_images([image])[0]
            payload = {
                **self.runtime.metadata.summary(),
                "probabilities": probabilities.astype(float).tolist(),
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            elapsed = time.time() - started
            if self._send_json_response(200, body):
                completed_at = datetime.datetime.now().strftime("%H:%M:%S")
                print(
                    f"[{completed_at}] {client_ip:<15} | File: {image_name} | "
                    f"Processed OK ({elapsed:.2f}s)",
                    flush=True,
                )
            else:
                print(
                    f"[WARN] {client_ip} | File: {image_name} | "
                    "推論完了後、Client切断のため応答を送信できませんでした。",
                    flush=True,
                )
        except Exception as exc:
            body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
            if not self._send_json_response(500, body):
                print(
                    f"[WARN] {client_ip} | File: {image_name} | "
                    "Client切断後のためエラー応答を送信できませんでした。",
                    flush=True,
                )
            print(f"[ERROR] {client_ip} | File: {image_name} | {exc}", flush=True)

    def log_message(self, format: str, *args: Any) -> None:
        return


class ParallelTagServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], handler_class: Any, workers: int) -> None:
        self._worker_slots = threading.BoundedSemaphore(workers)
        self._connection_slots = threading.BoundedSemaphore(workers + 8)
        super().__init__(server_address, handler_class)

    def process_request(self, request: Any, client_address: Any) -> None:
        self._connection_slots.acquire()
        try:
            super().process_request(request, client_address)
        except Exception:
            self._connection_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()


def run_server(args: argparse.Namespace) -> None:
    workers = 1 if getattr(args, "low_memory", False) else max(1, int(APP_CONFIG.get("server_workers", 2)))
    handler = type("ActiveTagServerHandler", (TagServerHandler,), {
        "runtime": None,
        "startup_stage": "モデル読み込み・GPU起動検証中",
        "startup_error": None,
        "batch_limit_override": 1 if getattr(args, "low_memory", False) else None,
    })
    server = ParallelTagServer(("0.0.0.0", args.port), handler, workers)
    if getattr(args, "preloaded_runtime", None) is None:
        print(f"\n[INFO] Port: {server.server_port} で待受開始。モデル読み込み中はClientを待機させます。", flush=True)
    else:
        print(f"\n[INFO] Port: {server.server_port} で待受開始。検証済みモデルを再利用します。", flush=True)

    def load_model() -> None:
        try:
            runtime = getattr(args, "preloaded_runtime", None)
            if runtime is None:
                runtime = load_runtime_model(
                    args.gpu, args.model_profile, args.model_repo, args.model_file,
                    args.tags_file, use_webgpu=getattr(args, "webgpu", False),
                    status_callback=lambda stage: setattr(handler, "startup_stage", stage),
                    **runtime_cli_options(args),
                )
            session = getattr(runtime, "session", None)
            if session and "TensorrtExecutionProvider" in session.get_providers():
                batch_limit = min(
                    max(1, int(APP_CONFIG.get("server_max_batch_images", 8))),
                    max(1, int(APP_CONFIG.get("server_tensorrt_batch_size", 2))),
                    runtime.batch_limit or 2,
                )
                handler.startup_stage = f"TensorRTの{batch_limit}枚バッチを準備しています"
                print(f"[INFO] {handler.startup_stage}。完了後にClientの処理を開始します。", flush=True)
                started = time.monotonic()
                image = Image.new("RGB", (512, 512), (0, 0, 0))
                runtime.predict_images([image] * batch_limit)
                print(
                    f"[INFO] TensorRTバッチ準備完了: {batch_limit}枚 / "
                    f"{time.monotonic() - started:.1f}s",
                    flush=True,
                )
                handler.batch_limit_override = batch_limit
            handler.runtime = runtime
            print(f"\n[INFO] DBV4推論サーバー稼働中 Port: {server.server_port}", flush=True)
            print(f"[INFO] 同時処理数: {workers}")
            print(f"[INFO] model_id={runtime.metadata.repo_id}")
            print(f"[INFO] output_size={runtime.metadata.label_count}")
            print(f"[INFO] metadata_version={runtime.metadata.metadata_version}", flush=True)
        except Exception as exc:
            handler.startup_error = str(exc)
            print(f"[ERROR] モデルの起動に失敗しました: {exc}", flush=True)

    threading.Thread(target=load_model, name="dbv4-model-loader", daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def load_client_metadata(args: argparse.Namespace) -> DBV4Metadata:
    profiles = APP_CONFIG.get("model_profiles", MODEL_PROFILES)
    profile = get_model_profile(args.model_profile, profiles)
    return DBV4Metadata.load(
        profile,
        base_dir=SCRIPT_DIR,
        model_repo_override=args.model_repo,
        model_file_override=args.model_file,
        tags_file_override=args.tags_file,
        load_model=False,
    )


class ClientCompatibilityError(RuntimeError):
    pass


def server_http_error(exc: urllib.error.HTTPError) -> str:
    try:
        payload = json.loads(exc.read().decode("utf-8"))
        detail = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(detail, str) and detail:
            return f"HTTP {exc.code}: {detail}"
    except (OSError, UnicodeError, ValueError):
        pass
    return f"HTTP {exc.code}"


def align_client_model(args: argparse.Namespace) -> DBV4Metadata:
    url = f"http://{args.host}:{args.port}/metadata"
    wait_limit = max(1, int(APP_CONFIG.get("client_startup_wait_seconds", 1800)))
    started = time.monotonic()
    last_stage = None
    while True:
        try:
            with urllib.request.urlopen(url, timeout=int(APP_CONFIG.get("client_timeout", 15))) as response:
                server_info = json.loads(response.read().decode("utf-8"))
            if last_stage is not None:
                print("[INFO] Serverのモデル準備が完了しました。", flush=True)
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise ClientCompatibilityError(
                    "Serverが/metadataに未対応です。新しい版でServerを再起動してください。"
                ) from exc
            if exc.code != 503:
                raise
            try:
                status = json.loads(exc.read().decode("utf-8"))
            except (OSError, UnicodeError, ValueError):
                status = {}
            if isinstance(status, dict) and status.get("status") == "error":
                raise ClientCompatibilityError(
                    f"Serverのモデル起動に失敗しました: {status.get('error') or '原因不明'}"
                ) from exc
            stage = status.get("stage") if isinstance(status, dict) else None
            stage = stage if isinstance(stage, str) and stage else "モデル読み込み中"
            if stage != last_stage:
                print(f"[INFO] Server準備中: {stage}。接続したまま待機します。", flush=True)
                last_stage = stage
            if time.monotonic() - started >= wait_limit:
                raise ClientCompatibilityError(f"Serverの準備が{wait_limit}秒以内に完了しませんでした: {stage}") from exc
            time.sleep(2)
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.gaierror):
                raise ClientCompatibilityError(
                    f"接続先「{args.host}」の名前を解決できません。-H の綴り、DNS、またはIPアドレスを確認してください。"
                ) from exc
            raise ClientCompatibilityError(
                f"サーバー {args.host}:{args.port} に接続できません: {exc.reason}"
            ) from exc
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError) as exc:
            raise ClientCompatibilityError(
                f"サーバー {args.host}:{args.port} の応答が途切れました。"
                "Serverの起動検証が完了し、稼働中 Port のログが出ているか確認してください。"
            ) from exc
    if not isinstance(server_info, dict) or server_info.get("protocol") != 1:
        raise ClientCompatibilityError("Serverのモデル情報またはprotocol versionが不正です。")
    model_id = server_info.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ClientCompatibilityError("Serverのmodel_idが不正です。")

    profiles = APP_CONFIG.get("model_profiles", MODEL_PROFILES)
    if getattr(args, "auto_model_profile", False) and args.model_repo is None:
        matching = [
            name for name, profile in profiles.items()
            if isinstance(profile, dict) and profile.get("repo_id") == model_id
        ]
        preferred = server_info.get("profile")
        if preferred in matching:
            args.model_profile = preferred
        elif matching:
            args.model_profile = matching[0]
        else:
            raise ClientCompatibilityError(
                f"Serverのmodel_id={model_id}に対応するClient profileがありません。"
            )
        print(f"[INFO] Serverのモデルに自動整合: {args.model_profile} ({model_id})")

    metadata = load_client_metadata(args)
    if metadata.repo_id != model_id:
        raise ClientCompatibilityError("サーバーとクライアントのmodel_idが不一致です。")
    if server_info.get("metadata_version") != metadata.metadata_version:
        raise ClientCompatibilityError("サーバーとクライアントのmetadata versionが不一致です。")
    if server_info.get("output_size") != metadata.label_count:
        raise ClientCompatibilityError("サーバーとクライアントのoutput sizeが不一致です。")
    args.client_batch_supported = server_info.get("batch_supported") is True
    args.client_tensor_supported = server_info.get("tensor_batch_supported") is True
    args.client_tensor_hash = server_info.get("tensor_preprocess_hash")
    args.client_tensor_core_hash = server_info.get("tensor_preprocess_core_hash")
    args.client_tensor_probe_version = server_info.get("tensor_preprocess_probe_version")
    args.client_tensor_environment = server_info.get("tensor_preprocess_environment")
    limit = server_info.get("batch_limit")
    args.client_batch_limit = limit if isinstance(limit, int) and limit > 0 else None
    return metadata


def client_predict(
    server_url: str,
    image_path: str,
    metadata: DBV4Metadata,
    timeout: int,
) -> np.ndarray:
    max_request = max(1, int(APP_CONFIG.get("client_max_request_mib", 128))) * 1024 * 1024
    data = client_upload_image(image_path)
    if len(data) > max_request:
        raise ValueError(f"画像がClientの送信サイズ上限({max_request // (1024 * 1024)} MiB)を超えています。")
    request = urllib.request.Request(server_url, data=data, method="POST")
    request.add_header("Content-Type", "application/octet-stream")
    request.add_header("X-Image-Name", urllib.parse.quote(os.path.basename(image_path)))
    request.add_header("X-Original-Bytes", str(os.path.getsize(image_path)))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if isinstance(payload, list):
        probabilities = np.asarray(payload, dtype=np.float32)
    elif isinstance(payload, dict):
        if payload.get("protocol") != 1:
            raise ClientCompatibilityError("サーバーのDBV4 protocol versionが不一致です。")
        if payload.get("model_id") != metadata.repo_id:
            raise ClientCompatibilityError("サーバーとクライアントのmodel_idが不一致です。")
        if int(payload.get("output_size", -1)) != metadata.label_count:
            raise ClientCompatibilityError("サーバーとクライアントのoutput sizeが不一致です。")
        if payload.get("metadata_version") != metadata.metadata_version:
            raise ClientCompatibilityError("サーバーとクライアントのmetadata versionが不一致です。")
        probabilities = np.asarray(payload.get("probabilities", []), dtype=np.float32)
    else:
        raise ClientCompatibilityError("サーバー応答形式が不正です。")
    if probabilities.shape[0] != metadata.label_count:
        raise ClientCompatibilityError("DBV4 output sizeがmetadataと一致しません。")
    return probabilities


def client_upload_image(image_path: str) -> bytes:
    original_size = os.path.getsize(image_path)
    max_request = max(1, int(APP_CONFIG.get("client_max_request_mib", 128))) * 1024 * 1024
    if original_size > max_request:
        raise ValueError(f"画像がClientの読込サイズ上限({max_request // (1024 * 1024)} MiB)を超えています。")
    with open(image_path, "rb") as image_file:
        return image_file.read()


class PartialBatchPredictions:
    def __init__(self, predictions: List[Optional[np.ndarray]], errors: List[Optional[str]]):
        self.predictions = predictions
        self.errors = errors


def client_predict_batch(
    server_url: str,
    image_paths: Sequence[str],
    metadata: DBV4Metadata,
    timeout: int,
) -> Any:
    max_request = max(1, int(APP_CONFIG.get("client_max_request_mib", 128))) * 1024 * 1024
    images = []
    encoded_size = 16
    original_size = 0
    for path in image_paths:
        original_size += os.path.getsize(path)
        encoded = base64.b64encode(client_upload_image(path)).decode("ascii")
        encoded_size += len(encoded) + 4
        if encoded_size > max_request:
            raise ValueError(f"バッチがClientの送信サイズ上限({max_request // (1024 * 1024)} MiB)を超えています。")
        images.append(encoded)
    body = json.dumps({"images": images}).encode("utf-8")
    request = urllib.request.Request(
        f"{server_url}/batch", data=body,
        headers={"Content-Type": "application/json", "Accept-Encoding": "gzip",
                 "X-Original-Bytes": str(original_size)}, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_body = response.read()
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            response_body = gzip.decompress(response_body)
        payload = json.loads(response_body.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("protocol") != 1:
        raise ClientCompatibilityError("サーバーのDBV4 protocol versionが不一致です。")
    if payload.get("model_id") != metadata.repo_id:
        raise ClientCompatibilityError("サーバーとクライアントのmodel_idが不一致です。")
    if payload.get("metadata_version") != metadata.metadata_version:
        raise ClientCompatibilityError("サーバーとクライアントのmetadata versionが不一致です。")
    if payload.get("output_size") != metadata.label_count:
        raise ClientCompatibilityError("サーバーとクライアントのoutput sizeが不一致です。")
    rows = payload.get("probabilities", [])
    if isinstance(rows, list) and len(rows) == len(image_paths) and any(row is None for row in rows):
        errors = payload.get("errors")
        if not isinstance(errors, list) or len(errors) != len(rows):
            raise ClientCompatibilityError("バッチ画像エラーの形式が不正です。")
        predictions = []
        for row, error in zip(rows, errors):
            if row is None:
                if not isinstance(error, str):
                    raise ClientCompatibilityError("バッチ画像エラーの形式が不正です。")
                predictions.append(None)
            else:
                prediction = np.asarray(row, dtype=np.float32)
                if prediction.shape != (metadata.label_count,) or error is not None:
                    raise ClientCompatibilityError("バッチ推論結果のラベル数が一致しません。")
                predictions.append(prediction)
        return PartialBatchPredictions(predictions, errors)
    probabilities = np.asarray(rows, dtype=np.float32)
    if probabilities.shape != (len(image_paths), metadata.label_count):
        raise ClientCompatibilityError("バッチ推論結果の枚数またはラベル数が一致しません。")
    return probabilities


def client_predict_tensor_batch(
    server_url: str,
    image_paths: Sequence[str],
    metadata: DBV4Metadata,
    preprocessor: DBV4Preprocessor,
    timeout: int,
) -> Any:
    prepared = []
    valid_indices = []
    errors = [None] * len(image_paths)
    for index, path in enumerate(image_paths):
        try:
            with Image.open(path) as image:
                prepared.append(preprocessor(image.convert("RGB")))
            valid_indices.append(index)
        except (OSError, ValueError) as exc:
            errors[index] = str(exc)
    if not prepared:
        return PartialBatchPredictions([None] * len(image_paths), errors)
    batch = np.stack(prepared, axis=0).astype("<f4")
    raw = batch.tobytes(order="C")
    compressed = zlib.compress(raw, level=1)
    body = compressed if len(compressed) < len(raw) else raw
    max_request = max(1, int(APP_CONFIG.get("client_max_request_mib", 128))) * 1024 * 1024
    if len(body) > max_request:
        raise ValueError(f"前処理済みバッチが送信サイズ上限({max_request // (1024 * 1024)} MiB)を超えています。")
    request = urllib.request.Request(
        f"{server_url}/tensor-batch", data=body,
        headers={
            "Content-Type": "application/octet-stream",
            "Accept-Encoding": "gzip",
            "X-Model-Id": metadata.repo_id,
            "X-Metadata-Version": metadata.metadata_version,
            "X-Tensor-Shape": json.dumps(list(batch.shape)),
            "X-Tensor-Encoding": "zlib" if body is compressed else "raw",
            "X-Original-Bytes": str(sum(os.path.getsize(image_paths[index]) for index in valid_indices)),
        }, method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_body = response.read()
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            response_body = gzip.decompress(response_body)
        payload = json.loads(response_body.decode("utf-8"))
    if not isinstance(payload, dict) or payload.get("protocol") != 1:
        raise ClientCompatibilityError("サーバーのDBV4 protocol versionが不一致です。")
    if payload.get("model_id") != metadata.repo_id:
        raise ClientCompatibilityError("サーバーとクライアントのmodel_idが不一致です。")
    if payload.get("metadata_version") != metadata.metadata_version:
        raise ClientCompatibilityError("サーバーとクライアントのmetadata versionが不一致です。")
    if payload.get("output_size") != metadata.label_count:
        raise ClientCompatibilityError("サーバーとクライアントのoutput sizeが不一致です。")
    probabilities = np.asarray(payload.get("probabilities", []), dtype=np.float32)
    if probabilities.shape != (len(valid_indices), metadata.label_count):
        raise ClientCompatibilityError("バッチ推論結果の枚数またはラベル数が一致しません。")
    if len(valid_indices) != len(image_paths):
        positional_predictions = [None] * len(image_paths)
        for index, prediction in zip(valid_indices, probabilities):
            positional_predictions[index] = prediction
        return PartialBatchPredictions(positional_predictions, errors)
    return probabilities


def inference_timing_summary(
    inferred_count: int,
    inferred_time: float,
    batch_history: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    main_count = inferred_count
    main_time = inferred_time
    first_count = 0
    first_time = 0.0
    outlier_detected = False
    if len(batch_history) >= 2:
        first_count = int(batch_history[0]["count"])
        first_time = float(batch_history[0]["time"])
        rest_count = sum(int(batch["count"]) for batch in batch_history[1:])
        rest_time = sum(float(batch["time"]) for batch in batch_history[1:])
        first_per_image = first_time / first_count if first_count else 0.0
        rest_per_image = rest_time / rest_count if rest_count else 0.0
        if rest_count and first_time > 1.0 and first_per_image > 2.0 * rest_per_image:
            outlier_detected = True
            main_count = rest_count
            main_time = rest_time
    return {
        "count": inferred_count,
        "time": inferred_time,
        "main_count": main_count,
        "main_time": main_time,
        "fps": main_count / main_time if main_time else 0.0,
        "ms_per_image": main_time / main_count * 1000.0 if main_count else 0.0,
        "outlier_detected": outlier_detected,
        "first_count": first_count,
        "first_time": first_time,
    }


class ClientBatchPipeline:
    """Keep at most two requests in flight and consume results in input order."""

    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.pending: Deque[Tuple[List[Dict[str, Any]], Future]] = deque()

    def submit(self, items: Sequence[Dict[str, Any]], request: Any, consume: Any) -> None:
        batch = list(items)
        self.pending.append((batch, self.executor.submit(request, batch)))
        if len(self.pending) == 2:
            consume(*self.pending.popleft())

    def finish(self, consume: Any) -> None:
        while self.pending:
            consume(*self.pending.popleft())

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)


def process_images(args: argparse.Namespace) -> None:
    is_client = args.mode == "client"
    try:
        metadata = align_client_model(args) if is_client else None
    except ClientCompatibilityError as exc:
        raise SystemExit(f"[ERROR] {exc}") from exc
    runtime: Optional[RuntimeModel] = None
    if not is_client:
        runtime = getattr(args, "preloaded_runtime", None)
        if runtime is None:
            try:
                runtime = load_runtime_model(
                    args.gpu,
                    args.model_profile,
                    args.model_repo,
                    args.model_file,
                    args.tags_file,
                    use_webgpu=getattr(args, "webgpu", False),
                    **runtime_cli_options(args),
                )
            except ProfileAccessError as exc:
                print(f"[ERROR] {exc}", flush=True)
                raise SystemExit(PROFILE_ACCESS_EXIT_CODE) from exc
        metadata = runtime.metadata

    assert metadata is not None
    upload_mode = str(getattr(args, "client_upload_mode", None) or APP_CONFIG.get("client_upload_mode", "preprocessed"))
    upload_mode = {"p": "preprocessed", "o": "original"}.get(upload_mode, upload_mode)
    if is_client and upload_mode == "optimized":
        print("[WARN] 旧optimized転送は結果が変わり得るため廃止しました。元画像送信に切り替えます。")
        upload_mode = "original"
    if is_client and upload_mode not in {"original", "preprocessed"}:
        raise SystemExit(f"[ERROR] 不明なclient_upload_modeです: {upload_mode}")
    client_tensor_mode = is_client and upload_mode == "preprocessed"
    if client_tensor_mode and not getattr(args, "client_tensor_supported", False):
        print("[WARN] 接続先Serverは前処理済みテンソルに未対応です。元画像送信で続行します。")
        client_tensor_mode = False
    client_preprocessor = None
    client_codec_compatibility = None
    if client_tensor_mode:
        try:
            client_preprocessor = DBV4Preprocessor.from_metadata(metadata)
            core_hash = getattr(args, "client_tensor_core_hash", None)
            probe_hash = preprocessor_probe_hash(
                client_preprocessor, include_codecs=False
            ) if core_hash else preprocessor_probe_hash(client_preprocessor)
        except (OSError, ValueError) as exc:
            print(f"[WARN] Client前処理を準備できません: {exc}。元画像送信で続行します。")
            client_tensor_mode = False
    if client_tensor_mode and probe_hash != (
        core_hash or getattr(args, "client_tensor_hash", None)
    ):
        server_environment = getattr(args, "client_tensor_environment", None)
        if (core_hash and getattr(args, "client_tensor_probe_version", None) is None
                and isinstance(server_environment, dict)
                and all(key in server_environment for key in ("Pillow", "NumPy"))):
            legacy_hash = legacy_preprocessor_probe_hash(client_preprocessor, server_environment)
            if legacy_hash == core_hash:
                probe_hash = core_hash
                print("[INFO] 旧Serverの前処理照合方式で一致しました。", flush=True)
    if client_tensor_mode and probe_hash != (
        core_hash or getattr(args, "client_tensor_hash", None)
    ):
        server_environment = getattr(args, "client_tensor_environment", None)
        client_environment = preprocessor_environment()
        try:
            sync_client_preprocessor_packages(server_environment)
        except ClientCompatibilityError as exc:
            sync_error = str(exc)
        differences = (
            ", ".join(
                f"{key}: Client={client_environment[key]}, Server={server_environment.get(key)}"
                for key in client_environment if client_environment[key] != server_environment.get(key)
            ) if isinstance(server_environment, dict) else "Serverのライブラリ版情報がありません"
        )
        print(
            "[WARN] ClientとServerの前処理結果が一致しません。"
            f"ライブラリ差分: {differences}。"
            f"自動版合わせ: {sync_error}。元画像送信で続行します。"
        )
        client_tensor_mode = False
        client_preprocessor = None
    if client_tensor_mode and core_hash:
        client_environment = preprocessor_environment()
        server_environment = getattr(args, "client_tensor_environment", None)
        client_codec_compatibility = lambda path: compatible_preprocess_format(
            path, client_environment, server_environment
        )
        incompatible = [
            extension for extension in VALID_EXTS
            if not client_codec_compatibility("probe" + extension)
        ]
        if incompatible:
            print(
                "[WARN] 画像コーデックの版が異なる形式は結果保持のため元画像で送信します: "
                + ", ".join(incompatible),
                flush=True,
            )
    if client_tensor_mode:
        print("[INFO] Client前処理モード: モデル入力テンソルを可逆圧縮して送信します。")
    elif is_client:
        print("[INFO] Client転送モード: 元画像をそのまま送信します。")
    need_exiftool = (not args.no_tag) or args.organize
    if need_exiftool:
        et_wrapper.start()

    if args.record_ratio is not None:
        APP_CONFIG["record_raw_score"] = args.record_ratio
        APP_CONFIG["record_rating_percentages"] = args.record_ratio

    is_wallgen_unsorted = bool(args.wallgen_unsorted)
    recursive = args.recursive if args.recursive is not None else not args.organize
    if is_wallgen_unsorted:
        wallgen_unsorted_groups = collect_wallgen_unsorted_image_groups(args.images)
        target_files = sorted(
            file_path
            for group_files in wallgen_unsorted_groups.values()
            for file_path in group_files
        )
        print(
            f"[INFO] wallgen未整理画像グループ: {len(wallgen_unsorted_groups)}フォルダ / "
            f"{len(target_files)}枚"
        )
    else:
        wallgen_unsorted_groups = {}
        target_files = collect_images(args.images, recursive)
    if not target_files:
        print("[WARN] 対象ファイルが見つかりません。")
        if need_exiftool:
            et_wrapper.stop()
        return

    base_dirs = []
    for raw_path in args.images:
        base = os.path.abspath(raw_path.split("*")[0].split("?")[0])
        if not os.path.isdir(base):
            base = os.path.dirname(base)
        base_dirs.append(base)

    requested_batch_size = max(1, args.batch_size)
    batch_size = requested_batch_size
    if is_client and not getattr(args, "client_batch_supported", False):
        batch_size = 1
        if requested_batch_size > 1:
            print("[WARN] 接続先Serverはバッチ通信に未対応です。Serverを更新・再起動するまで1枚ずつ処理します。")
    batch_limit = runtime.batch_limit if runtime else getattr(args, "client_batch_limit", None)
    if batch_limit is not None:
        batch_limit = max(1, batch_limit)
        if batch_size > batch_limit:
            if batch_limit == 1:
                print("[WARN] モデルまたは実行環境のバッチ上限により、batch-size=1に変更します。")
            else:
                print(
                    f"[WARN] batch-sizeがモデル上限({batch_limit})を超えているため、"
                    f"{batch_limit}に変更します。"
                )
            batch_size = batch_limit
    io_workers = 0 if is_client else args.io_workers
    if io_workers == -1:
        io_workers = max(2, min(4, (os.cpu_count() or 1) // 2)) if batch_size > 1 else 0
    elif io_workers < 0:
        io_workers = 0

    if batch_size > 1:
        if is_client:
            print(f"[INFO] DBV4 Client batch-size={batch_size}")
        else:
            print(f"[INFO] DBV4 batch-size={batch_size}, io-workers={io_workers}")

    warmup_time = 0.0
    if runtime:
        try:
            warmup_time = warmup_runtime(runtime, batch_size)
        except Exception as exc:
            print(f"[WARN] ウォームアップ推論をスキップしました: {exc}")

    processed = organized = 0
    wallgen_unsorted_rating_by_path: Dict[str, str] = {}
    wallgen_unsorted_moved_paths: Dict[str, str] = {}
    wallgen_unsorted_target_groups = 0
    wallgen_unsorted_moved_groups = 0
    inferred = skipped = 0
    inferred_time = skipped_time = 0.0
    batch_history: List[Dict[str, Any]] = []
    executor = (
        ThreadPoolExecutor(max_workers=io_workers)
        if runtime and batch_size > 1 and io_workers > 0
        else None
    )
    client_pipeline = ClientBatchPipeline() if is_client and batch_size > 1 else None
    tensor_transfer_failed = threading.Event()
    pending: List[Dict[str, Any]] = []
    report_data: List[Dict[str, Any]] = []
    fatal_client_error: Optional[ClientCompatibilityError] = None
    progress = tqdm(total=len(target_files), unit="img", dynamic_ncols=True)

    def update_progress_postfix() -> None:
        infer_speed = inferred / inferred_time if inferred_time else 0.0
        skip_speed = skipped / skipped_time if skipped_time else 0.0
        progress.set_postfix_str(
            f"推論:{inferred}枚({infer_speed:.1f}/s) "
            f"Skip:{skipped}枚({skip_speed:.1f}/s)"
        )

    def finalize(
        path: str,
        existing_tags: Sequence[str],
        detected_tags: Sequence[str],
        rating: str,
        probabilities: Optional[np.ndarray],
    ) -> None:
        nonlocal processed, organized
        final_path = path
        if detected_tags and (not args.no_tag or args.organize):
            if et_wrapper.write_tags(path, detected_tags):
                processed += 1
        if is_wallgen_unsorted:
            if rating:
                wallgen_unsorted_rating_by_path[os.path.abspath(path)] = rating
        elif args.organize:
            moved, new_path = organize_file(path, rating, False, base_dirs)
            if moved:
                organized += 1
                final_path = new_path
        if probabilities is not None and not args.no_report:
            report_data.append(
                {
                    "path": os.path.abspath(final_path),
                    "rating": rating,
                    "probs": [
                        metadata.get_rating_scores(probabilities)[name]
                        for name in DBV4_RATING_NAMES
                    ],
                    "model_id": metadata.repo_id,
                    "metadata_version": metadata.metadata_version,
                }
            )
        progress.update(1)

    def decode_and_finalize(item: Dict[str, Any], probabilities: np.ndarray) -> None:
        display = os.path.basename(item["path"])
        if len(display) > 20:
            display = display[:17] + "..."
        rating = calculate_rating(
            metadata,
            probabilities,
            args.rating_thresh,
            args.ignore_sensitive,
            float(APP_CONFIG.get("general_threshold", 0.40)),
            display,
        )
        tags = [rating]
        tags.extend(format_score_tags(metadata, probabilities))
        tags.extend(metadata.decode_tags(probabilities, args.thresh))
        for old_tag in preserve_existing_tags(item.get("existing_tags", [])):
            if old_tag not in tags:
                tags.append(old_tag)
        finalize(item["path"], item.get("existing_tags", []), tags, rating, probabilities)

    def load_image(path: str) -> Tuple[Optional[Image.Image], Optional[Exception]]:
        try:
            with Image.open(path) as image:
                return image.convert("RGB"), None
        except Exception as exc:
            return None, exc

    def request_client_batch(items: Sequence[Dict[str, Any]]) -> Tuple[Any, float]:
        started = time.time()
        paths = [item["path"] for item in items]
        timeout = int(APP_CONFIG.get("client_timeout", 15))
        batch_timeout = max(timeout * len(items), int(APP_CONFIG.get("client_batch_timeout", 120)))
        server_url = f"http://{args.host}:{args.port}"
        tensor_indices = [
            index for index, path in enumerate(paths)
            if client_tensor_mode and not tensor_transfer_failed.is_set() and (
                client_codec_compatibility is None or client_codec_compatibility(path)
            )
        ]
        original_indices = [index for index in range(len(paths)) if index not in tensor_indices]
        rows: List[Optional[np.ndarray]] = [None] * len(paths)
        errors: List[Optional[str]] = [None] * len(paths)
        for indices, use_tensor in ((tensor_indices, True), (original_indices, False)):
            if not indices:
                continue
            selected = [paths[index] for index in indices]
            if use_tensor:
                try:
                    result = client_predict_tensor_batch(
                        server_url, selected, metadata, client_preprocessor, batch_timeout
                    )
                except Exception as exc:
                    tensor_transfer_failed.set()
                    safe_write(f"[WARN] 前処理済み転送に失敗しました: {exc}。元画像送信で続行します。")
                    result = client_predict_batch(server_url, selected, metadata, batch_timeout)
            else:
                result = client_predict_batch(server_url, selected, metadata, batch_timeout)
            if isinstance(result, PartialBatchPredictions):
                selected_rows, selected_errors = result.predictions, result.errors
            else:
                selected_rows, selected_errors = result, [None] * len(indices)
            for index, row, error in zip(indices, selected_rows, selected_errors):
                rows[index], errors[index] = row, error
        if any(errors):
            return PartialBatchPredictions(rows, errors), time.time() - started
        return np.stack(rows), time.time() - started

    def request_client_single(path: str, timeout: int) -> np.ndarray:
        server_url = f"http://{args.host}:{args.port}"
        if client_tensor_mode and not tensor_transfer_failed.is_set() and (
            client_codec_compatibility is None or client_codec_compatibility(path)
        ):
            try:
                prediction = client_predict_tensor_batch(
                    server_url, [path], metadata, client_preprocessor, timeout
                )
            except Exception as exc:
                tensor_transfer_failed.set()
                safe_write(f"[WARN] 前処理済み転送に失敗しました: {exc}。元画像送信で続行します。")
            else:
                if isinstance(prediction, PartialBatchPredictions):
                    raise ValueError(prediction.errors[0])
                return prediction[0]
        return client_predict(server_url, path, metadata, timeout)

    def run_batch(items: Sequence[Dict[str, Any]], future: Optional[Future] = None) -> None:
        nonlocal inferred, inferred_time, batch_size
        if not items:
            return
        started = time.time()
        if is_client:
            timeout = int(APP_CONFIG.get("client_timeout", 15))
            batch_timeout = max(
                timeout * len(items),
                int(APP_CONFIG.get("client_batch_timeout", 120)),
            )
            server_url = f"http://{args.host}:{args.port}"
            try:
                predictions, request_elapsed = (
                    future.result() if future is not None else request_client_batch(items)
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    raise ClientCompatibilityError(
                        "Serverが/batchに未対応です。Serverを更新・再起動してください。"
                    ) from exc
                safe_write(f"[WARN] バッチ通信に失敗: {server_http_error(exc)} -> 1枚ずつ再試行します。")
                predictions = None
            except (socket.timeout, TimeoutError):
                safe_write(
                    f"[WARN] {len(items)}枚のバッチ応答が{batch_timeout}秒でタイムアウトしました。"
                    "以降は1枚ずつ処理します。"
                )
                batch_size = 1
                predictions = None
            except urllib.error.URLError as exc:
                if not isinstance(exc.reason, TimeoutError):
                    raise
                safe_write(
                    f"[WARN] {len(items)}枚のバッチ応答が{batch_timeout}秒でタイムアウトしました。"
                    "以降は1枚ずつ処理します。"
                )
                batch_size = 1
                predictions = None
            except ClientCompatibilityError:
                raise
            except Exception as exc:
                safe_write(f"[WARN] バッチ通信に失敗: {exc} -> 1枚ずつ再試行します。")
                predictions = None
            if predictions is None:
                for item in items:
                    single_started = time.time()
                    try:
                        prediction = request_client_single(item["path"], timeout)
                        elapsed = time.time() - single_started
                        inferred += 1
                        inferred_time += elapsed
                        batch_history.append({"count": 1, "time": elapsed})
                        update_progress_postfix()
                        decode_and_finalize(item, prediction)
                    except urllib.error.HTTPError as single_exc:
                        safe_write(f"エラー {os.path.basename(item['path'])}: {server_http_error(single_exc)}")
                        progress.update(1)
                    except (urllib.error.URLError, socket.timeout, ClientCompatibilityError):
                        raise
                    except Exception as single_exc:
                        safe_write(f"エラー {os.path.basename(item['path'])}: {single_exc}")
                        progress.update(1)
                return
            elapsed = request_elapsed
            if isinstance(predictions, PartialBatchPredictions):
                valid_count = sum(prediction is not None for prediction in predictions.predictions)
                prediction_rows = predictions.predictions
                prediction_errors = predictions.errors
            else:
                valid_count = len(items)
                prediction_rows = predictions
                prediction_errors = [None] * len(items)
            inferred += valid_count
            if valid_count:
                inferred_time += elapsed
                batch_history.append({"count": valid_count, "time": elapsed})
            update_progress_postfix()
            for item, prediction, error in zip(items, prediction_rows, prediction_errors):
                if prediction is None:
                    safe_write(f"エラー {os.path.basename(item['path'])}: {error}")
                    progress.update(1)
                    continue
                try:
                    decode_and_finalize(item, prediction)
                except Exception as exc:
                    safe_write(f"エラー {os.path.basename(item['path'])}: {exc}")
                    progress.update(1)
            return
        if executor:
            loaded = list(executor.map(lambda item: load_image(item["path"]), items))
        else:
            loaded = [load_image(item["path"]) for item in items]
        valid_items: List[Dict[str, Any]] = []
        images: List[Image.Image] = []
        for item, (image, error) in zip(items, loaded):
            if error or image is None:
                safe_write(f"エラー {os.path.basename(item['path'])}: {error}")
                progress.update(1)
                continue
            valid_items.append(item)
            images.append(image)
        if not valid_items:
            return
        try:
            predictions = runtime.predict_images(images)
        except Exception as exc:
            safe_write(f"[WARN] DBV4バッチ推論に失敗: {exc} -> 1枚ずつに切り替えます。")
            for item, image in zip(valid_items, images):
                single_started = time.time()
                try:
                    prediction = runtime.predict_images([image])[0]
                    elapsed = time.time() - single_started
                    inferred += 1
                    inferred_time += elapsed
                    batch_history.append({"count": 1, "time": elapsed})
                    update_progress_postfix()
                    decode_and_finalize(item, prediction)
                except Exception as single_exc:
                    safe_write(f"エラー {os.path.basename(item['path'])}: {single_exc}")
                    progress.update(1)
            return

        elapsed = time.time() - started
        inferred += len(valid_items)
        inferred_time += elapsed
        batch_history.append({"count": len(valid_items), "time": elapsed})
        update_progress_postfix()
        for item, prediction in zip(valid_items, predictions):
            try:
                decode_and_finalize(item, prediction)
            except Exception as exc:
                safe_write(f"エラー {os.path.basename(item['path'])}: {exc}")
                progress.update(1)

    aborted = False
    try:
        for image_path in target_files:
            started = time.time()
            try:
                existing_tags = et_wrapper.get_tags(image_path) if need_exiftool else []
                raw_scores = (
                    extract_raw_rating_scores(metadata, existing_tags)
                    if not args.force
                    else None
                )

                if raw_scores is not None and args.rating_thresh is None:
                    probabilities = np.zeros(metadata.label_count, dtype=np.float32)
                    for name, score in zip(DBV4_RATING_NAMES, raw_scores):
                        probabilities[metadata.rating_indices[name]] = score
                    rating = calculate_rating(
                        metadata,
                        probabilities,
                        None,
                        args.ignore_sensitive,
                        float(APP_CONFIG.get("general_threshold", 0.40)),
                    )
                    skipped += 1
                    skipped_time += time.time() - started
                    update_progress_postfix()
                    finalize(image_path, existing_tags, [], rating, None)
                    continue

                item = {"path": image_path, "existing_tags": existing_tags}
                if is_client and batch_size == 1:
                    if client_pipeline:
                        client_pipeline.finish(run_batch)
                    prediction = request_client_single(
                        image_path, int(APP_CONFIG.get("client_timeout", 15))
                    )
                    inferred += 1
                    inferred_time += time.time() - started
                    update_progress_postfix()
                    decode_and_finalize(item, prediction)
                else:
                    pending.append(item)
                    if len(pending) >= batch_size:
                        current_batch = pending[:batch_size]
                        if client_pipeline:
                            client_pipeline.submit(current_batch, request_client_batch, run_batch)
                        else:
                            run_batch(current_batch)
                        pending = pending[len(current_batch):]
            except ClientCompatibilityError as exc:
                safe_write(f"互換性エラー: {exc}")
                safe_write("[ERROR] Server/Clientの構成が一致しないため処理を停止します。")
                fatal_client_error = exc
                aborted = True
                break
            except urllib.error.HTTPError as exc:
                safe_write(f"サーバー処理エラー {os.path.basename(image_path)}: {server_http_error(exc)}")
                progress.update(1)
                continue
            except (urllib.error.URLError, socket.timeout) as exc:
                if is_client:
                    safe_write(f"接続エラー(タイムアウト含む): {exc}")
                    aborted = True
                    break
                safe_write(f"エラー {os.path.basename(image_path)}: {exc}")
                progress.update(1)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                safe_write(f"エラー {os.path.basename(image_path)}: {exc}")
                progress.update(1)
    except KeyboardInterrupt:
        safe_write("\n[INFO] 中断されました。")
        aborted = True
    finally:
        if pending and not aborted:
            if client_pipeline:
                client_pipeline.submit(pending, request_client_batch, run_batch)
            else:
                run_batch(pending)
        if client_pipeline:
            try:
                if not aborted:
                    client_pipeline.finish(run_batch)
            finally:
                client_pipeline.close()
        if executor:
            executor.shutdown(wait=True)
        if need_exiftool:
            et_wrapper.stop()
        progress.close()

    if fatal_client_error is not None:
        raise SystemExit(1)

    if is_wallgen_unsorted and aborted:
        safe_write("[WARN] 処理が中断されたため、wallgen未整理フォルダの移動をスキップします。")
    elif is_wallgen_unsorted:
        for source_dir, group_files in wallgen_unsorted_groups.items():
            absolute_files = [os.path.abspath(path) for path in group_files]
            if not all(path in wallgen_unsorted_rating_by_path for path in absolute_files):
                safe_write(
                    f"[WARN] wallgen未整理画像フォルダは全画像のスキャンが完了していないため移動をスキップ: {source_dir}"
                )
                continue
            wallgen_unsorted_target_groups += 1
            if os.path.basename(os.path.normpath(source_dir)) == "条件未満":
                moved_paths = {}
                moved_count = 0
                for path in absolute_files:
                    target_rating = get_wallgen_unsorted_move_rating([wallgen_unsorted_rating_by_path[path]], getattr(args, "wallgen_move_min_rating", None))
                    if target_rating is None:
                        continue
                    file_moved_paths, file_moved_count = organize_wallgen_unsorted_folder(
                        [path], target_rating, base_dirs
                    )
                    moved_paths.update(file_moved_paths)
                    moved_count += file_moved_count
            else:
                target_rating = get_wallgen_unsorted_move_rating(
                    [wallgen_unsorted_rating_by_path[path] for path in absolute_files],
                    getattr(args, "wallgen_move_min_rating", None),
                )
                if target_rating is None:
                    continue
                moved_paths, moved_count = organize_wallgen_unsorted_folder(
                    absolute_files,
                    target_rating,
                    base_dirs,
                )
            if moved_count:
                wallgen_unsorted_moved_groups += 1
            organized += moved_count
            wallgen_unsorted_moved_paths.update(moved_paths)

        if wallgen_unsorted_moved_paths and report_data:
            for report in report_data:
                original_path = os.path.abspath(report["path"])
                if original_path in wallgen_unsorted_moved_paths:
                    report["path"] = wallgen_unsorted_moved_paths[original_path]

    print("\n[完了] 処理結果サマリー:")
    if warmup_time > 0:
        print(f"  ・ウォームアップ時間 (エンジン事前構築): {warmup_time:.2f} 秒")

    timing = inference_timing_summary(inferred, inferred_time, batch_history)
    if inferred:
        print(
            f"  ・推論実行ファイル (DBV4 AI演算あり): {inferred} 枚 | "
            f"速度: {timing['fps']:.2f} img/s ({timing['ms_per_image']:.1f} ms/img)"
        )
        if timing["outlier_detected"]:
            first_count = int(timing["first_count"])
            first_time = float(timing["first_time"])
            first_ms = first_time / first_count * 1000.0 if first_count else 0.0
            all_speed = inferred / inferred_time if inferred_time else 0.0
            print(
                f"       ├─ 初回バッチ処理時間: {first_time:.2f} 秒 "
                f"({first_ms:.1f} ms/img)"
            )
            print(
                f"       ├─ 初回を含む全推論速度: {all_speed:.2f} img/s "
                f"(合計処理時間: {inferred_time:.2f} 秒)"
            )
            print(
                f"       └─ 初回バッチの遅延 ({first_time:.2f}秒) を"
                "コンパイル外れ値としてメイン速度から除外しました。"
            )
    else:
        print("  ・推論実行ファイル (DBV4 AI演算あり): 0 枚 | 速度: 測定対象なし")

    if skipped:
        skip_speed = skipped / skipped_time if skipped_time else 0.0
        skip_ms = skipped_time / skipped * 1000.0
        print(
            f"  ・演算スキップファイル (DBV4 score): {skipped} 枚 | "
            f"速度: {skip_speed:.2f} img/s ({skip_ms:.1f} ms/img)"
        )
    else:
        print("  ・演算スキップファイル (DBV4 score): 0 枚 | 速度: 測定対象なし")
    if is_wallgen_unsorted:
        print(
            f"  ・wallgen未整理移動対象: {wallgen_unsorted_target_groups}フォルダ / "
            f"移動完了 {wallgen_unsorted_moved_groups}フォルダ"
        )
    print(f"  ・詳細: タグ書き込み {processed} 枚, 整理移動 {organized} 枚")

    if not args.no_report:
        if report_data:
            with open(REPORT_LOG_FILE, "w", encoding="utf-8") as f:
                json.dump(report_data, f, ensure_ascii=False)
            print(f"[INFO] レポート用ログを保存: {REPORT_LOG_FILE}")
            if make_report:
                print("[INFO] HTMLレポートを生成中...")
                make_report.make_report()
            else:
                print("[WARN] make_reportモジュールがないためHTML生成をスキップします。")
        else:
            print("[INFO] レポート対象データがありませんでした。")


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DBV4 Tagger Universal (日本語版)", add_help=False,
        epilog="★は初期設定。通常解析ではタグ付けとレポート作成が有効。転送方式は既存config.jsonがあればその値を使用し、-Uで上書きします。",
    )
    required = parser.add_argument_group("処理時に必要な入力（引数なしは環境構築）")
    values = parser.add_argument_group("値を指定するオプション（<>内の値が必要）")
    switches = parser.add_argument_group("値を指定しないスイッチ")
    required.add_argument("images", nargs="*", help="処理対象の画像またはフォルダパス")
    values.add_argument("-D", "--mode", choices=["standalone", "server", "client"], default="standalone", help="実行モード（★standalone）")
    switches.add_argument("-Z", "--no-tag", action="store_true", help="タグ付け処理を行わない")
    switches.add_argument("-o", "--organize", action="store_true", help="レーティングに基づきフォルダ整理を行う")
    switches.add_argument(
        "-x",
        "--wallgen-unsorted",
        dest="wallgen_unsorted",
        action="store_true",
        help="wallgen未整理モード（未整理内の対象フォルダを指定。既定R-15_0以上を含む末端フォルダの全画像を元フォルダ名_R-〜へ移動）",
    )
    values.add_argument("--wallgen-move-min-rating", choices=list(WALLGEN_RATING_LEVELS),
                        help="wallgen未整理モードの移動下限（★R-15_0、config.jsonで変更可能）")
    switches.add_argument("-z", "--no-report", action="store_true", help="HTMLレポートを作成しない")
    values.add_argument(
        "-q",
        "--thresh",
        type=float,
        default=None,
        help="DBV4のtag best_thresholdを上書きする明示的な閾値",
    )
    switches.add_argument("-g", "--gpu", action="store_true", help="GPUを使用する")
    switches.add_argument("-wg", "--webgpu", action="store_true", help="WebGPUを使用する")
    values.add_argument("-ep", "--provider", choices=["cpu", "cuda", "tensorrt", "intel", "directml", "webgpu", "migraphx", "rocm", "ncnn"], metavar="EP名", help="cpu/cuda/tensorrt/intel/directml/webgpu/migraphx/rocm/ncnn（利用不可時は停止）")
    values.add_argument("-gi", "--gpu-index", type=int, default=0, help="★GPU番号 0")
    values.add_argument("--ncnn-precision", choices=["fp32", "fp16-storage", "fp16-packed", "fp16-arithmetic"], default="fp32", help="ncnn演算精度・保存形式（★fp32）")
    values.add_argument("--ncnn-part-size-mib", type=int, default=None, help="ncnn重みの分割目安MiB（省略時: 空きRAM・GPUメモリ予算・重み量から自動選択。0=分割なし）")
    values.add_argument("-di", "--directml-device-index", type=int, default=0, help="★DirectML番号 0")
    values.add_argument("-wi", "--webgpu-device-index", type=int)
    values.add_argument("-tv", "--target-vendor", choices=["nvidia", "intel", "amd"], metavar="ベンダー名", help="nvidia/intel/amd")
    values.add_argument("-od", "--openvino-device", metavar="GPU.N", help="OpenVINOデバイス（例: GPU.0）")
    values.add_argument("-td", "--tensorrt-lib-dir", metavar="ディレクトリ", help="TensorRT 10ライブラリの場所")
    values.add_argument("-b", "--batch-size", type=int, default=4, help="★推論バッチサイズ 4（モデル上限で調整）")
    values.add_argument("-w", "--io-workers", type=int, default=-1, help="★画像読込みの並列数 -1=自動（Clientは0）")
    switches.add_argument("-lm", "--low-memory", action="store_true", help="低メモリモード（batch-size=1、io-workers=0、Server同時処理=1）")
    switches.add_argument("-f", "--force", action="store_true", help="既存DBV4 scoreを使わず強制再推論")
    switches.add_argument("-r", "--recursive", action="store_const", const=True, default=None, help="再帰検索ON")
    switches.add_argument("-n", "--no-recursive", action="store_const", const=False, dest="recursive", help="再帰検索OFF")
    values.add_argument(
        "-m",
        "--model-profile",
        default=None,
        metavar="NAME",
        help="★ultra。compact_manual/lightweight/medium_manual/balanced/high/ultra（configのカスタム定義も可）",
    )
    values.add_argument("-e", "--model-repo", default=None, metavar="所有者/リポジトリ", help="HFリポジトリID（例: animetimm/caformer_b36.dbv4-full）")
    values.add_argument("-l", "--model-file", default=None, metavar="ファイル", help="ONNXモデルファイル名またはパス（例: model.onnx）")
    values.add_argument("-y", "--tags-file", default=None, metavar="ファイル", help="タグCSV名またはパス（例: selected_tags.csv）")
    values.add_argument("-j", "--host", default=None, metavar="ホスト名/IP", help="Client接続先（例: google-colab）")
    values.add_argument("-U", "-um", "--client-upload-mode",
                        choices=["p", "o", "original", "preprocessed"],
                        help="★初期設定p=互換形式のみ前処理、o=元画像送信")
    values.add_argument("-u", "--port", type=int, default=None, help="★Server/Clientポート 5000")
    values.add_argument(
        "-v",
        "--sensitive-split-mode",
        choices=[2, 4, 6],
        type=int,
        default=None,
        help="旧CLI互換（DBV4ではR-15/R-17の5段階固定）",
    )
    switches.add_argument("-a", "--record-ratio", action="store_true", default=None, help="★rating RAWスコアをXMPへ保存（既定ON、config.jsonで変更可）")
    switches.add_argument("-k", "--no-record-ratio", action="store_false", dest="record_ratio", help="rating RAWスコアのXMP保存をOFF")
    values.add_argument("-d", "--rating-thresh", type=float, default=None, help="非General rating判定閾値（旧CLI互換）")
    switches.add_argument("-i", "--ignore-sensitive", action="store_true", help="Sensitive判定をGeneralとして扱う")
    switches.add_argument("-G", "--gen-config", action="store_true", help="config.jsonを生成・更新")
    switches.add_argument("--probe-provider", action="store_true", help=argparse.SUPPRESS)
    switches.add_argument("--auto-provider-ready-file", help=argparse.SUPPRESS)
    switches.add_argument("-h", "--help", action="help", help="このヘルプを表示")
    return parser


def main() -> None:
    args = create_parser().parse_args()
    if args.webgpu and args.provider not in (None, "webgpu"):
        raise SystemExit("[ERROR] --webgpu conflicts with --provider")
    if args.provider == "cpu":
        args.gpu = False
    elif args.webgpu or args.provider:
        args.gpu = True
    if args.gen_config:
        load_config()
        return

    profiles = APP_CONFIG.get("model_profiles", MODEL_PROFILES)
    args.auto_model_profile = args.model_profile is None
    if args.model_profile is None:
        args.model_profile = APP_CONFIG.get("model_profile", "ultra")
    if args.model_profile not in profiles:
        raise SystemExit(f"[ERROR] 不明なDBV4モデルプロファイルです: {args.model_profile}")
    if args.mode == "client":
        # Clientはモデルを持たないため、低メモリ自動判定も明示指定の強制も適用しない。
        if args.low_memory:
            print("[WARN] Clientモードでは低メモリモードは無効です (Clientはモデルを持たないため)。")
            args.low_memory = False
    elif args.low_memory:
        print("[INFO] 低メモリモードを明示指定しました。")
    else:
        automatic, reasons, ram, vram = memory_policy.detect_low_memory(args)
        if automatic:
            args.low_memory = True
            print(f"[INFO] 低メモリモードを自動有効化: {', '.join(reasons)}")
        elif args.gpu and vram is None:
            print("[WARN] GPUメモリ容量（専用優先・なければ共有）を判定できませんでした。RAM条件のみで自動判定します。")
    if args.low_memory:
        args.batch_size = 1
        args.io_workers = 0
        print("[INFO] 低メモリモード: batch-size=1、io-workers=0、Server同時処理=1")
    if args.probe_provider or args.auto_provider_ready_file:
        try:
            runtime = load_runtime_model(
                args.gpu, args.model_profile, args.model_repo, args.model_file,
                args.tags_file, use_webgpu=args.webgpu, **runtime_cli_options(args),
            )
        except ProfileAccessError as exc:
            print(f"[ERROR] {exc}", flush=True)
            raise SystemExit(PROFILE_ACCESS_EXIT_CODE) from exc
        except (Exception, SystemExit) as exc:
            if not args.auto_provider_ready_file:
                raise
            print(f"[WARN] {args.provider} の起動検証に失敗しました: {exc}", flush=True)
            raise SystemExit(1) from exc
        if args.probe_provider:
            return
        args.preloaded_runtime = runtime
        with open(args.auto_provider_ready_file, "x", encoding="utf-8"):
            pass
        print(f"[INFO] 自動選択しました: {args.provider}", flush=True)

    if args.sensitive_split_mode is not None:
        print("[WARN] --sensitive-split-mode はDBV4移行後は非推奨です。R-15/R-17は5段階固定で処理します。")

    if args.record_ratio is not None:
        APP_CONFIG["record_raw_score"] = bool(args.record_ratio)
        APP_CONFIG["record_rating_percentages"] = bool(args.record_ratio)

    if args.host is None:
        if args.mode == "client":
            hosts = APP_CONFIG.get("server_hosts", ["localhost"])
            hosts = [hosts] if isinstance(hosts, str) else hosts
            if len(hosts) == 1:
                args.host = hosts[0]
            else:
                print(f"{Colors.CYAN}[INFO] 接続先サーバーを選択してください。{Colors.RESET}")
                for index, host in enumerate(hosts, 1):
                    print(f"  {index}: {host}")
                while True:
                    try:
                        index = int(input("番号: ")) - 1
                        if 0 <= index < len(hosts):
                            args.host = hosts[index]
                            break
                    except ValueError:
                        pass
        else:
            args.host = "localhost"
    if args.port is None:
        args.port = int(APP_CONFIG.get("server_port", 5000))

    if args.wallgen_unsorted:
        args.organize = True
        args.recursive = True

    if args.mode == "server":
        run_server(args)
        return
    if not args.images:
        print("[案内] 画像ファイルまたはフォルダを指定してください。")
        create_parser().print_help()
        return
    process_images(args)


if __name__ == "__main__":
    main()
