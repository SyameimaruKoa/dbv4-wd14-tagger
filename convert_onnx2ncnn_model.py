"""Convert an official DBV4 ONNX model to a portable ncnn cache via onnx2ncnn.

This is an alternative to the pnnx route in ``convert_ncnn_model.py``:
the FP32 weights come from the official ONNX export, onnx2ncnn lowers the
graph, and ncnnoptimize applies the ncnn-side layer fusion. The generated
``model.ncnn.param`` / ``model.ncnn.bin`` / ``model.ncnn.json`` use the same
manifest fields (``source_repo`` / ``input_size`` / ``label_count`` /
``fp16 is False``) as the pnnx cache, so ``ncnn_backend`` can load either.

Binary discovery (first match wins):
- ``DBV4_ONNX2NCNN`` / ``DBV4_NCNNOPTIMIZE`` environment variables
- ``.dbv4/runtime/onnx2ncnn`` and ``.dbv4/runtime/ncnnoptimize``
- ``.dbv4/runtime/ncnn-arch/usr/bin/ncnnoptimize`` (Arch ncnn package,
  unpacked without root; its sibling ``usr/lib`` is added to
  ``LD_LIBRARY_PATH`` for the child process)
- ``PATH`` lookup via ``shutil.which``

The upstream ``onnx2ncnn`` binary does not resolve ONNX external-data
tensors, does not handle NHWC MatMul blocks (it would flatten them via
InnerProduct), and expects Reduce axes as an attribute, so the binary
used here must be built with ``patches/onnx2ncnn_external_data.patch``
(external-data loader, NHWC MatMul -> 1x1 Convolution rewrite,
LayerNormalization rename, Reduce axes input -> attribute conversion,
and a bounds guard in the scalar-binaryop fusion; protobuf is the only
link dependency). ``model.onnx`` and ``model.onnx_data`` are
materialized into one real directory via
``dbv4.materialize_external_onnx_bundle`` before conversion.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".dbv4" / "huggingface"))

ROOT = Path(__file__).resolve().parent

# metadata source_repo (pnnx manifest key) -> official ONNX repository.
# Verified against MODEL_PROFILES["ultra"] in dbv4.py: weights are published
# as itterative/convnextv2_huge.dbv4-full-onnx (model.onnx + model.onnx_data)
# while tags/preprocess/categories/thresholds come from the animetimm repo.
ONNX_REPOS = {
    "animetimm/convnextv2_huge.dbv4-full": "itterative/convnextv2_huge.dbv4-full-onnx",
}


def _find_tool(env_name: str, candidates: list[Path], path_name: str) -> Path | None:
    override = os.environ.get(env_name)
    if override:
        candidate = Path(override)
        return candidate if candidate.is_file() else None
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = shutil.which(path_name)
    return Path(found) if found else None


def find_onnx2ncnn() -> Path | None:
    return _find_tool(
        "DBV4_ONNX2NCNN",
        [ROOT / ".dbv4" / "runtime" / "onnx2ncnn"],
        "onnx2ncnn",
    )


def find_ncnnoptimize() -> Path | None:
    return _find_tool(
        "DBV4_NCNNOPTIMIZE",
        [
            ROOT / ".dbv4" / "runtime" / "ncnnoptimize",
            ROOT / ".dbv4" / "runtime" / "ncnn-arch" / "usr" / "bin" / "ncnnoptimize",
        ],
        "ncnnoptimize",
    )


def _tool_env(tool: Path) -> dict:
    """Add the sibling ``lib`` directory of an unpacked Arch tool, if any."""
    env = dict(os.environ)
    lib_dir = tool.parent.parent / "lib"
    if lib_dir.is_dir():
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(lib_dir) + (os.pathsep + existing if existing else "")
    return env


def _check_generated_param(param: Path, input_size: int) -> None:
    lines = param.read_text(encoding="utf-8", errors="strict").splitlines()
    if len(lines) < 3:
        raise RuntimeError(f"onnx2ncnnのparamが不正です: {param}")
    inputs = []
    for line in lines[2:]:
        parts = line.split()
        if parts and parts[0] == "Input":
            inputs.append(parts)
    if len(inputs) != 1:
        raise RuntimeError(f"onnx2ncnn出力のInput層が1つではありません: {len(inputs)}")
    params = {}
    for token in inputs[0][4:]:
        if "=" in token:
            key, value = token.split("=", 1)
            params[key] = value
    for key in ("0", "1"):
        if key in params and int(params[key]) != input_size:
            raise RuntimeError(
                f"onnx2ncnn出力の入力サイズが想定と異なります: {params[key]} != {input_size}"
            )


def convert_onnx(source_repo: str, destination: Path, input_size: int,
                 expected_labels: int) -> tuple[Path, Path]:
    """Convert the official ONNX export for ``source_repo`` to an ncnn cache."""
    onnx_repo = ONNX_REPOS.get(source_repo)
    if onnx_repo is None:
        raise RuntimeError(f"onnx2ncnn経路に対応するONNX repoがありません: {source_repo}")
    onnx2ncnn = find_onnx2ncnn()
    if onnx2ncnn is None:
        raise RuntimeError(
            "onnx2ncnn実行ファイルがありません。DBV4_ONNX2NCNN、"
            ".dbv4/runtime/onnx2ncnn、PATHのいずれかで指定してください。"
        )
    ncnnoptimize = find_ncnnoptimize()
    if ncnnoptimize is None:
        raise RuntimeError(
            "ncnnoptimize実行ファイルがありません。DBV4_NCNNOPTIMIZE、"
            ".dbv4/runtime/ncnnoptimize、.dbv4/runtime/ncnn-arch/usr/bin/ncnnoptimize、"
            "PATHのいずれかで指定してください。"
        )

    from huggingface_hub import hf_hub_download

    from dbv4 import materialize_external_onnx_bundle

    destination.mkdir(parents=True, exist_ok=True)
    param = destination / "model.ncnn.param"
    weights = destination / "model.ncnn.bin"
    manifest = destination / "model.ncnn.json"

    model_path = hf_hub_download(repo_id=onnx_repo, filename="model.onnx")
    external_path = hf_hub_download(repo_id=onnx_repo, filename="model.onnx_data")
    bundled_model = materialize_external_onnx_bundle(
        model_path, [external_path], onnx_repo, str(ROOT / ".dbv4")
    )
    print(f"[INFO] ncnn変換(onnx2ncnn): ONNX {bundled_model}", flush=True)

    # Keep large intermediates outside the published cache and publish the
    # runtime files only after conversion and optimization have succeeded.
    with tempfile.TemporaryDirectory(prefix="dbv4-onnx2ncnn-", dir=destination) as work:
        work_dir = Path(work)
        raw_param = work_dir / "model.ncnn.param"
        raw_weights = work_dir / "model.ncnn.bin"
        try:
            subprocess.run(
                [str(onnx2ncnn), bundled_model, str(raw_param), str(raw_weights)],
                check=True, env=_tool_env(onnx2ncnn),
            )
        except subprocess.CalledProcessError as exc:
            if exc.returncode in (-9, 247):
                raise RuntimeError(
                    "onnx2ncnnが強制終了されました。RAM/swap不足によるOOMの可能性があります。"
                    "空きメモリを確認してください。"
                ) from exc
            raise
        if not raw_param.is_file() or not raw_weights.is_file():
            raise RuntimeError("onnx2ncnnがmodel.ncnn.param/binを生成しませんでした。")
        _check_generated_param(raw_param, input_size)

        optimized_param = work_dir / "model.optimized.ncnn.param"
        optimized_weights = work_dir / "model.optimized.ncnn.bin"
        # flag 0 selects FP32 weight storage in ncnnoptimize.
        subprocess.run(
            [str(ncnnoptimize), str(raw_param), str(raw_weights),
             str(optimized_param), str(optimized_weights), "0"],
            check=True, env=_tool_env(ncnnoptimize),
        )
        if not optimized_param.is_file() or not optimized_weights.is_file():
            raise RuntimeError("ncnnoptimizeが最適化済みparam/binを生成しませんでした。")
        _check_generated_param(optimized_param, input_size)
        shutil.copyfile(optimized_param, param.with_suffix(".param.tmp"))
        shutil.copyfile(optimized_weights, weights.with_suffix(".bin.tmp"))
        os.replace(param.with_suffix(".param.tmp"), param)
        os.replace(weights.with_suffix(".bin.tmp"), weights)
        manifest.write_text(json.dumps({
            "source_repo": source_repo,
            "onnx_repo": onnx_repo,
            "input_size": input_size,
            "label_count": expected_labels,
            "converter": "onnx2ncnn + ncnnoptimize",
            "fp16": False,
            "spatial_linear_convolution": False,
            "spatial_linear_convolution_version": 0,
        }, indent=2) + "\n", encoding="utf-8")
    return param, weights


def main() -> None:
    parser = argparse.ArgumentParser(description="DBV4 official ONNX model to ncnn via onnx2ncnn")
    parser.add_argument(
        "--source-repo", default="animetimm/convnextv2_huge.dbv4-full",
        help="metadata source repository (manifest source_repo)",
    )
    parser.add_argument(
        "--destination", type=Path, default=ROOT / ".dbv4" / "models" / "ultra",
        help="ncnn cache directory (default: .dbv4/models/ultra)",
    )
    parser.add_argument("--input-size", type=int, required=True)
    parser.add_argument("--labels", type=int, required=True)
    args = parser.parse_args()
    print("\n".join(map(str, convert_onnx(
        args.source_repo, args.destination, args.input_size, args.labels))))


if __name__ == "__main__":
    main()
