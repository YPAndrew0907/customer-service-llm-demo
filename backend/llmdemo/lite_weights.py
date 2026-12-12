"""Memory-mapped, row-wise int8 or packed int4 weights for the small CPU models.

Inference uses the dequantized values shown by the demo. A matrix is deliberately
not an ndarray: embedding lookup and output projection must not accidentally
materialize an entire vocabulary table as float32.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

QUANTIZATION_FORMAT = "symmetric-int8-per-output-row-v1"
INT4_QUANTIZATION_FORMAT = "symmetric-int4-packed-per-output-row-v1"
GROUP_INT4_QUANTIZATION_FORMAT = "symmetric-int4-packed-per-group-v1"
MANIFEST_VERSION = 1


def pack_int4(values: np.ndarray) -> np.ndarray:
    """Pack [-7, 7] integers, even columns in the low two's-complement nibble.

    Each row is independent. For odd widths its unused final high nibble is zero.
    Used by the offline exporter; inference only unpacks the selected rows.
    """
    values = np.asarray(values)
    if values.ndim != 2 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("int4 packing requires a 2D integer array")
    if np.any(values < -7) or np.any(values > 7):
        raise ValueError("symmetric int4 values must be between -7 and 7")
    nibbles = values.astype(np.int8).view(np.uint8) & np.uint8(15)
    packed = nibbles[:, ::2].copy()
    packed[:, :values.shape[1] // 2] |= nibbles[:, 1::2] << np.uint8(4)
    return packed


class QuantizedMatrix:
    """Read-only Q * scale, supporting bounded lookup and x @ W.T."""

    def __init__(self, quantized: np.ndarray, scales: np.ndarray, block_rows: int = 128,
                 *, bits: int = 8, shape: tuple[int, int] | None = None,
                 group_size: int | None = None):
        if bits not in (4, 8):
            raise ValueError("quantized weights must use 4 or 8 bits")
        if bits == 8:
            if quantized.ndim != 2 or quantized.dtype != np.int8:
                raise ValueError("quantized weights must be a 2D int8 array")
            if shape is not None and tuple(shape) != quantized.shape:
                raise ValueError("int8 logical shape must match its stored shape")
            shape = quantized.shape
        else:
            if quantized.ndim != 2 or quantized.dtype != np.uint8:
                raise ValueError("packed int4 weights must be a 2D uint8 array")
            if (shape is None or len(shape) != 2 or any(type(n) is not int or n < 0 for n in shape)
                    or quantized.shape != (shape[0], (shape[1] + 1) // 2)):
                raise ValueError("packed int4 logical shape does not match its stored shape")
        if group_size is not None:
            if bits != 4 or type(group_size) is not int or group_size < 1:
                raise ValueError("group_size must be positive and is supported only for int4")
            scale_shape = (shape[0], (shape[1] + group_size - 1) // group_size)
        else:
            scale_shape = (shape[0],)
        if scales.shape != scale_shape or scales.dtype != np.float32:
            raise ValueError(f"scales must be float32 with shape {scale_shape}")
        if block_rows < 1:
            raise ValueError("block_rows must be positive")
        self.quantized = quantized
        self.scales = scales
        self.shape = tuple(shape)
        self.bits = bits
        self.group_size = group_size
        self.ndim = 2
        self.block_rows = int(block_rows)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, rows) -> np.ndarray:
        # Tuple indexing would make broadcasting ambiguous and could hide a
        # full-table conversion. Callers first select rows, then dimensions.
        if isinstance(rows, tuple):
            raise TypeError("select weight rows first, then columns")
        selected = self.quantized[rows]
        if self.bits == 8:
            values = np.asarray(selected, dtype=np.float32)
        else:
            # Arithmetic shifts sign-extend both nibbles without boolean
            # gather/scatter over every model parameter on every token.
            low = (selected << np.uint8(4)).view(np.int8) >> np.int8(4)
            high = selected.view(np.int8) >> np.int8(4)
            values = np.empty((*selected.shape[:-1], self.shape[1]), dtype=np.float32)
            values[..., ::2] = low
            values[..., 1::2] = high[..., :self.shape[1] // 2]
        scales = np.asarray(self.scales[rows], dtype=np.float32)
        if self.group_size is not None:
            # Broadcast each scale within its contiguous group without creating
            # a repeated scale matrix or dequantizing any unselected rows.
            full = self.shape[1] // self.group_size
            split = full * self.group_size
            if full:
                groups = values[..., :split].reshape(*values.shape[:-1], full, self.group_size)
                groups *= scales[..., :full, None]
            if split < self.shape[1]:
                values[..., split:] *= scales[..., full, None]
            return values
        return values * np.expand_dims(scales, axis=-1)

    def matmul(self, x: np.ndarray, *, block_rows: int | None = None) -> np.ndarray:
        """Compute x @ W.T without retaining a float32 copy of W.

        Any leading input dimensions are preserved. At most block_rows weight
        rows are dequantized at once, including for the final vocabulary head.
        """
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 0 or x.shape[-1] != self.shape[1]:
            raise ValueError(f"expected final input dimension {self.shape[1]}, got {x.shape}")
        step = self.block_rows if block_rows is None else int(block_rows)
        if step < 1:
            raise ValueError("block_rows must be positive")
        out = np.empty((*x.shape[:-1], self.shape[0]), dtype=np.float32)
        for start in range(0, self.shape[0], step):
            stop = min(start + step, self.shape[0])
            weights = self[start:stop]
            np.matmul(x, weights.T, out=out[..., start:stop])
            # Otherwise Python keeps the previous block alive while evaluating
            # the next __getitem__, doubling peak dequantized weight storage.
            del weights
        return out

    def __array__(self, dtype=None, copy=None):
        raise TypeError("full weight conversion is disabled; select rows or call matmul")


class WeightStore:
    """Lazily open .npy arrays; no torch, transformers, or network access."""

    def __init__(self, model_dir: str | Path, *, block_rows: int | None = None):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text())
        if self.manifest.get("version") != MANIFEST_VERSION:
            raise ValueError("unsupported lite model manifest version")
        if self.manifest.get("quantization") not in (
            QUANTIZATION_FORMAT, INT4_QUANTIZATION_FORMAT, GROUP_INT4_QUANTIZATION_FORMAT,
        ):
            raise ValueError("unsupported lite model quantization")
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.metadata = {key: value for key, value in self.manifest.items() if key != "tensors"}
        # Larger blocks amortize unpacking and BLAS-call overhead for packed
        # weights. The largest deployed int4 block is 512 × 2560 = 5 MiB.
        self.block_rows = (128 if self.manifest["quantization"] == QUANTIZATION_FORMAT else 512) if block_rows is None else block_rows
        self._loaded: dict[str, QuantizedMatrix | np.ndarray] = {}

    def _open(self, filename: str) -> np.ndarray:
        path = (self.model_dir / filename).resolve()
        if not path.is_relative_to(self.model_dir.resolve()):
            raise ValueError("weight path escapes model directory")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    def __getitem__(self, name: str) -> QuantizedMatrix | np.ndarray:
        if name not in self._loaded:
            entry = self.manifest["tensors"][name]
            values = self._open(entry["file"])
            if entry["dtype"] == "int4":
                format_name = self.manifest["quantization"]
                if format_name not in (INT4_QUANTIZATION_FORMAT, GROUP_INT4_QUANTIZATION_FORMAT):
                    raise ValueError(f"quantization format mismatch for {name}")
                group_size = None
                if format_name == GROUP_INT4_QUANTIZATION_FORMAT:
                    group_size = self.manifest.get("group_size")
                    if group_size is None or entry.get("group_size") != group_size:
                        raise ValueError(f"quantization group size mismatch for {name}")
                value = QuantizedMatrix(values, self._open(entry["scales"]), self.block_rows,
                                        bits=4, shape=tuple(entry["shape"]), group_size=group_size)
            elif list(values.shape) != entry["shape"]:
                raise ValueError(f"shape mismatch for {name}")
            elif entry["dtype"] == "int8":
                if self.manifest["quantization"] != QUANTIZATION_FORMAT:
                    raise ValueError(f"quantization format mismatch for {name}")
                value = QuantizedMatrix(values, self._open(entry["scales"]), self.block_rows)
            elif entry["dtype"] == "float32" and values.dtype == np.float32:
                value = values
            else:
                raise ValueError(f"unsupported weight dtype for {name}")
            self._loaded[name] = value
        return self._loaded[name]

    def __contains__(self, name: str) -> bool:
        return name in self.manifest["tensors"]

    def keys(self):
        return self.manifest["tensors"].keys()

    def get(self, name: str, default=None):
        return self[name] if name in self else default


# Short alias for callers that prefer Store(model_dir).
Store = WeightStore
