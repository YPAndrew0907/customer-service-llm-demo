"""Download pinned checkpoints and prepare bounded-memory NumPy weight files.

Only NumPy and the Python standard library are needed. BF16 safetensors are read
as raw uint16 words and widened to IEEE float32, with no torch dependency. The
exported runtime directory contains tokenizer/configuration assets, model cards,
provenance, and memory-mapped int8 (or optional packed int4) matrices / float32
vectors, not source weights. The default models and quantization remain int8.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
from llmdemo.lite_weights import (
    GROUP_INT4_QUANTIZATION_FORMAT, INT4_QUANTIZATION_FORMAT, MANIFEST_VERSION,
    QUANTIZATION_FORMAT, WeightStore, pack_int4,
)

MODELS = (
    ("minuva/MiniLMv2-goemotions-v2", "3e59ad6fd4ae23daec0df463e2734d8ddf0039a8", "lite-minilm"),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac", "lite-smollm"),
)
# Explicit --only is required for an experimental model. It is never added to
# the default production build just because its exporter is available.
OPTIONAL_MODELS = (
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951", "lite-smollm360"),
)
REQUIRED_ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "README.md")
OPTIONAL_ASSETS = ("vocab.json", "merges.txt", "special_tokens_map.json", "generation_config.json",
                   "LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE")
DTYPES = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SafeTensorSource:
    """Validated, read-only raw safetensors mappings, including BF16."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        size = self.path.stat().st_size
        with self.path.open("rb") as source:
            header = source.read(8)
            if len(header) != 8:
                raise ValueError("truncated safetensors file")
            header_length = struct.unpack("<Q", header)[0]
            if header_length > min(16 * 1024 * 1024, size - 8):
                raise ValueError("invalid safetensors header length")
            tensors = json.loads(source.read(header_length))
        self.offset = 8 + header_length
        self.metadata = tensors.pop("__metadata__", {})
        self.tensors = tensors
        intervals = []
        for name, tensor in self.tensors.items():
            dtype = DTYPES.get(tensor["dtype"])
            if dtype is None:
                raise ValueError(f"unsupported source dtype {tensor['dtype']} in {name}")
            shape = tensor["shape"]
            if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError(f"invalid shape for {name}")
            begin, end = tensor["data_offsets"]
            if begin < 0 or end < begin or end - begin != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"invalid data offsets for {name}")
            if self.offset + end > size:
                raise ValueError(f"truncated tensor data for {name}")
            intervals.append((begin, end))
        intervals.sort()
        if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("overlapping safetensors weights")

    def raw(self, name: str) -> np.memmap:
        tensor = self.tensors[name]
        return np.memmap(self.path, mode="r", dtype=DTYPES[tensor["dtype"]],
                         offset=self.offset + tensor["data_offsets"][0], shape=tuple(tensor["shape"]))

    def floats(self, name: str, rows=slice(None)) -> np.ndarray:
        raw = self.raw(name)[rows]
        if self.tensors[name]["dtype"] == "BF16":
            # Every BF16 bit pattern maps exactly to the high 16 float32 bits.
            return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return np.asarray(raw, dtype=np.float32)


def download_file(repo: str, revision: str, name: str, directory: Path, *, optional: bool = False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.is_file() and path.stat().st_size:
        return path
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "llmdemo-lite-export/1"})
    temp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=180) as response, temp.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if not temp.stat().st_size:
            raise RuntimeError(f"empty download: {name}")
        temp.replace(path)
        return path
    except urllib.error.HTTPError as error:
        if optional and error.code == 404:
            return None
        raise
    finally:
        temp.unlink(missing_ok=True)


def export_model(source_dir: Path, destination: Path, model_id: str, revision: str,
                 *, quantization: str = "int8", group_size: int | None = None) -> dict:
    if quantization not in ("int8", "int4"):
        raise ValueError("quantization must be int8 or int4")
    int4 = quantization == "int4"
    if group_size is not None and (not int4 or type(group_size) is not int or group_size < 1):
        raise ValueError("group_size must be positive and is supported only for int4")
    maximum = 7 if int4 else 127
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        (temp / "weights").mkdir()
        source = SafeTensorSource(source_dir / "model.safetensors")
        manifest = {
            "version": MANIFEST_VERSION,
            "model_id": model_id,
            "revision": revision,
            "quantization": (GROUP_INT4_QUANTIZATION_FORMAT if group_size is not None
                             else INT4_QUANTIZATION_FORMAT if int4 else QUANTIZATION_FORMAT),
            "quantization_formula": f"float32_weight[row, col] = {quantization}_weight[row, col] * float32_scale[row]",
            "quantization_rounding": f"numpy.rint (nearest, ties to even), clip [-{maximum}, {maximum}]",
            "license": "apache-2.0",
            "license_source": f"https://huggingface.co/{model_id}/blob/{revision}/README.md",
            "source_sha256": sha256(source_dir / "model.safetensors"),
            "source_parameters": sum(math.prod(tensor["shape"]) for tensor in source.tensors.values()),
            "source_dtypes": sorted({tensor["dtype"] for tensor in source.tensors.values()}),
            "tensors": {},
            "assets": {},
        }
        if int4:
            manifest["packing"] = "two's-complement nibbles: even columns low, odd columns high; odd-width high padding zero"
        if group_size is not None:
            manifest["group_size"] = group_size
            manifest["quantization_formula"] = (
                "float32_weight[row, col] = int4_weight[row, col] * float32_scale[row, col // group_size]"
            )
        for index, (name, tensor) in enumerate(sorted(source.tensors.items())):
            shape = tuple(tensor["shape"])
            entry = {"shape": list(shape), "source_dtype": tensor["dtype"]}
            if len(shape) == 2:
                file = f"weights/{index:04d}.{quantization}.npy"
                scales_file = f"weights/{index:04d}.scales.npy"
                stored_shape = (shape[0], (shape[1] + 1) // 2) if int4 else shape
                quantized = np.lib.format.open_memmap(temp / file, mode="w+",
                                                     dtype=np.uint8 if int4 else np.int8, shape=stored_shape)
                groups = (shape[1] + group_size - 1) // group_size if group_size is not None else None
                scale_shape = (shape[0], groups) if groups is not None else (shape[0],)
                scales = np.lib.format.open_memmap(temp / scales_file, mode="w+", dtype=np.float32, shape=scale_shape)
                for start in range(0, shape[0], 256):
                    stop = min(start + 256, shape[0])
                    values = source.floats(name, slice(start, stop))
                    if not np.isfinite(values).all():
                        raise ValueError(f"non-finite source weight in {name}")
                    if group_size is None:
                        row_scales = np.max(np.abs(values), axis=1) / np.float32(maximum)
                        row_scales[row_scales == 0] = 1.0
                        row_values = np.clip(np.rint(values / row_scales[:, None]), -maximum, maximum).astype(np.int8)
                    else:
                        row_scales = np.empty((stop - start, groups), dtype=np.float32)
                        row_values = np.empty(values.shape, dtype=np.int8)
                        for group in range(groups):
                            begin, end = group * group_size, min((group + 1) * group_size, shape[1])
                            chunk = values[:, begin:end]
                            factor = np.max(np.abs(chunk), axis=1) / np.float32(maximum)
                            factor[factor == 0] = 1.0
                            row_scales[:, group] = factor
                            row_values[:, begin:end] = np.clip(np.rint(chunk / factor[:, None]), -maximum, maximum).astype(np.int8)
                    quantized[start:stop] = pack_int4(row_values) if int4 else row_values
                    scales[start:stop] = row_scales
                quantized.flush()
                scales.flush()
                del quantized, scales
                entry.update(dtype=quantization, file=file, scales=scales_file,
                             sha256=sha256(temp / file), scales_sha256=sha256(temp / scales_file))
                if group_size is not None:
                    entry["group_size"] = group_size
            elif len(shape) == 1:
                file = f"weights/{index:04d}.float32.npy"
                values = source.floats(name)
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite source weight in {name}")
                np.save(temp / file, values, allow_pickle=False)
                entry.update(dtype="float32", file=file, sha256=sha256(temp / file))
            else:
                raise ValueError(f"unsupported source weight rank {len(shape)} for {name}")
            manifest["tensors"][name] = entry
        for name in REQUIRED_ASSETS + OPTIONAL_ASSETS:
            path = source_dir / name
            if path.is_file():
                shutil.copyfile(path, temp / name)
                manifest["assets"][name] = sha256(temp / name)
            elif name in REQUIRED_ASSETS:
                raise FileNotFoundError(path)
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        temp.rename(destination)
        return manifest
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def verify_model(directory: Path, model_id: str, revision: str, *, checksums: bool = True,
                 quantization: str | None = None, group_size: int | None = None) -> dict:
    store = WeightStore(directory)
    manifest = store.manifest
    if manifest.get("model_id") != model_id or manifest.get("revision") != revision:
        raise ValueError(f"model provenance mismatch in {directory}")
    if quantization is not None:
        formats = {"int8": QUANTIZATION_FORMAT,
                   "int4": GROUP_INT4_QUANTIZATION_FORMAT if group_size is not None else INT4_QUANTIZATION_FORMAT}
        if quantization not in formats or manifest["quantization"] != formats[quantization]:
            raise ValueError(f"model quantization mismatch in {directory}")
    if group_size is not None and manifest.get("group_size") != group_size:
        raise ValueError(f"model group size mismatch in {directory}")
    for name in store.keys():
        store[name]  # Checks dtype/shape headers without materializing matrices.
        entry = manifest["tensors"][name]
        if checksums:
            if sha256(directory / entry["file"]) != entry["sha256"]:
                raise ValueError(f"weight checksum mismatch for {name}")
            if "scales" in entry and sha256(directory / entry["scales"]) != entry["scales_sha256"]:
                raise ValueError(f"scale checksum mismatch for {name}")
    for name, digest in manifest["assets"].items():
        if checksums and sha256(directory / name) != digest:
            raise ValueError(f"asset checksum mismatch for {name}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--source-dir", type=Path, help="Download cache; default <models-dir>/.lite-source")
    parser.add_argument("--only", choices=[model[2] for model in MODELS + OPTIONAL_MODELS])
    parser.add_argument("--quantization", choices=("int8", "int4"), default="int8",
                        help="Matrix weight format; int4 is optional and never the default.")
    parser.add_argument("--group-size", type=int, choices=(32, 64),
                        help="For int4, use one scale per group of input columns instead of one per row.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.group_size is not None and args.quantization != "int4":
        parser.error("--group-size requires --quantization int4")
    cache = args.source_dir or args.models_dir / ".lite-source"
    selected = MODELS + OPTIONAL_MODELS if args.only else MODELS
    for repo, revision, folder in selected:
        if args.only and args.only != folder:
            continue
        destination = args.models_dir / folder
        if not args.verify_only and not destination.exists():
            source = cache / f"{folder}-{revision}"
            print(f"Downloading {repo} at {revision}", flush=True)
            for name in ("model.safetensors",) + REQUIRED_ASSETS:
                download_file(repo, revision, name, source)
            for name in OPTIONAL_ASSETS:
                download_file(repo, revision, name, source, optional=True)
            export_model(source, destination, repo, revision, quantization=args.quantization, group_size=args.group_size)
        manifest = verify_model(destination, repo, revision, quantization=args.quantization, group_size=args.group_size)
        size = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
        print(f"Ready: {destination} ({manifest['source_parameters']:,} parameters; {size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
