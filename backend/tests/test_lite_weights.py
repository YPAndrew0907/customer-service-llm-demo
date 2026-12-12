"""Memory bounds, quantization provenance, and raw BF16 exporter regressions."""
from __future__ import annotations

import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from llmdemo.lite_weights import (
    GROUP_INT4_QUANTIZATION_FORMAT, INT4_QUANTIZATION_FORMAT, QuantizedMatrix, WeightStore, pack_int4,
)

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_lite_models", ROOT / "backend/scripts/prepare_lite_models.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def _safetensors(path, tensors):
    header = {}
    chunks = []
    offset = 0
    for name, (dtype, values) in tensors.items():
        data = values.tobytes()
        header[name] = {"dtype": dtype, "shape": list(values.shape), "data_offsets": [offset, offset + len(data)]}
        chunks.append(data)
        offset += len(data)
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"".join(chunks))


def test_blockwise_matmul_matches_selected_values_and_limits_workspace():
    rng = np.random.default_rng(20261025)
    quantized = rng.integers(-127, 128, size=(19, 7), dtype=np.int8)
    scales = rng.uniform(.001, .1, size=19).astype(np.float32)

    class ObservedMatrix(QuantizedMatrix):
        selections = []

        def __getitem__(self, rows):
            values = super().__getitem__(rows)
            self.selections.append(values.shape)
            return values

    matrix = ObservedMatrix(quantized, scales, block_rows=3)
    for shape in ((7,), (5, 7), (2, 3, 7)):
        x = rng.standard_normal(shape).astype(np.float32)
        expected = x @ (quantized.astype(np.float32) * scales[:, None]).T
        np.testing.assert_allclose(matrix.matmul(x), expected, rtol=2e-6, atol=2e-6)
    assert all(shape[0] <= 3 for shape in matrix.selections)
    np.testing.assert_array_equal(matrix[[1, 8]], quantized[[1, 8]].astype(np.float32) * scales[[1, 8], None])
    np.testing.assert_array_equal(matrix[5], quantized[5].astype(np.float32) * scales[5])
    with pytest.raises(TypeError, match="full weight conversion"):
        np.asarray(matrix)
    with pytest.raises(ValueError, match="final input dimension"):
        matrix.matmul(np.ones(8, dtype=np.float32))


def test_raw_bfloat16_widens_exactly_without_torch(tmp_path):
    # Positive/negative normals, signed zero, smallest BF16 subnormal, infinity,
    # and NaN test the bit conversion itself. The exporter rejects non-finites.
    raw = np.asarray([0x3F80, 0xC020, 0x8000, 0x0001, 0x7F80, 0x7FC0], dtype="<u2")
    path = tmp_path / "source.safetensors"
    _safetensors(path, {"test": ("BF16", raw)})
    values = exporter.SafeTensorSource(path).floats("test")
    np.testing.assert_array_equal(values.view(np.uint32), raw.astype(np.uint32) << 16)
    assert values[0] == 1.0 and values[1] == -2.5
    assert np.signbit(values[2]) and values[3] > 0
    assert np.isinf(values[4]) and np.isnan(values[5])


@pytest.mark.parametrize("quantization", ["int8", "int4"])
def test_export_provenance_quantization_and_checksum(tmp_path, quantization):
    source = tmp_path / "source"
    source.mkdir()
    matrix = np.asarray([[0., 0., 0.], [-2.5, .2, 1.], [.05, .33, -.12]], dtype="<f4")
    bias = np.asarray([.1, -.4, 2.], dtype="<f4")
    _safetensors(source / "model.safetensors", {"matrix": ("F32", matrix), "bias": ("F32", bias)})
    for name in exporter.REQUIRED_ASSETS:
        (source / name).write_text("{}" if name.endswith(".json") else "---\nlicense: apache-2.0\n---\n")
    destination = tmp_path / "export"
    manifest = exporter.export_model(source, destination, "test/model", "test-revision", quantization=quantization)
    assert manifest["source_parameters"] == 12
    assert manifest["source_dtypes"] == ["F32"]
    store = WeightStore(destination)
    assert store["matrix"].bits == (4 if quantization == "int4" else 8)
    if quantization == "int4":
        assert manifest["quantization"] == INT4_QUANTIZATION_FORMAT
        assert store["matrix"].shape == matrix.shape
        assert store["matrix"].quantized.shape == (3, 2)
        assert store["matrix"].quantized.dtype == np.uint8
    assert isinstance(store["bias"], np.memmap)
    assert isinstance(store["matrix"].quantized, np.memmap)
    np.testing.assert_array_equal(store["bias"], bias)
    error = np.abs(store["matrix"][:] - matrix)
    assert (error <= store["matrix"].scales[:, None] / 2 + 1e-6).all()
    exporter.verify_model(destination, "test/model", "test-revision", quantization=quantization)
    with pytest.raises(ValueError, match="quantization mismatch"):
        exporter.verify_model(destination, "test/model", "test-revision",
                              quantization="int8" if quantization == "int4" else "int4")
    with pytest.raises(ValueError, match="provenance mismatch"):
        exporter.verify_model(destination, "different/model", "test-revision")
    matrix_path = destination / manifest["tensors"]["matrix"]["file"]
    with matrix_path.open("r+b") as file:
        file.seek(-1, 2)
        file.write(b"\x01")
    with pytest.raises(ValueError, match="checksum mismatch"):
        exporter.verify_model(destination, "test/model", "test-revision")


def test_safetensors_rejects_out_of_bounds_data(tmp_path):
    path = tmp_path / "truncated.safetensors"
    _safetensors(path, {"test": ("F32", np.ones((2, 3), dtype=np.float32))})
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated tensor data"):
        exporter.SafeTensorSource(path)


def test_shared_runtime_imports_do_not_load_torch_or_transformers():
    script = "import sys; import llmdemo.lite_weights, llmdemo.lite_tokenizer; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], cwd=ROOT / "backend", check=True)


def test_int4_nibble_order_negative_values_zero_and_odd_width_padding():
    values = np.asarray([[-7, -6, -1, 0, 1, 6, 7], [0, 0, 7, -7, 0, -1, 1]], dtype=np.int8)
    packed = pack_int4(values)
    np.testing.assert_array_equal(packed, np.asarray([[0xA9, 0x0F, 0x61, 0x07],
                                                    [0x00, 0x97, 0xF0, 0x01]], dtype=np.uint8))
    matrix = QuantizedMatrix(packed, np.ones(2, dtype=np.float32), bits=4, shape=values.shape)
    np.testing.assert_array_equal(matrix[:], values.astype(np.float32))
    np.testing.assert_array_equal(matrix[0], values[0].astype(np.float32))
    assert (packed[:, -1] >> 4 == 0).all()
    # Padding never leaks into output, even if the ignored high nibble is dirty.
    packed[:, -1] |= np.uint8(0xF0)
    np.testing.assert_array_equal(matrix[:], values.astype(np.float32))


@pytest.mark.parametrize("width", [31, 32])
def test_int4_arithmetic_sign_extension_matches_all_256_byte_values(width):
    packed = np.arange(256, dtype=np.uint8).reshape(16, 16)
    # Integer arithmetic is an independent reference for both signed nibbles,
    # including the reserved -8 encoding and all odd-width padding values.
    expected = np.asarray([
        [value for byte in row for value in (((int(byte) & 15) + 8) % 16 - 8,
                                             ((int(byte) >> 4) + 8) % 16 - 8)]
        for row in packed
    ], dtype=np.float32)[:, :width]
    matrix = QuantizedMatrix(packed, np.ones(16, dtype=np.float32), bits=4, shape=(16, width))
    np.testing.assert_array_equal(matrix[:], expected)
    np.testing.assert_array_equal(matrix[4], expected[4])
    np.testing.assert_array_equal(matrix[[1, 7]], expected[[1, 7]])


@pytest.mark.parametrize("width", [1, 6, 7])
def test_int4_selected_rows_and_blockwise_matmul_are_bounded(width):
    rng = np.random.default_rng(400 + width)
    quantized = rng.integers(-7, 8, size=(17, width), dtype=np.int8)
    scales = rng.uniform(.001, .1, size=17).astype(np.float32)
    expected_weights = quantized.astype(np.float32) * scales[:, None]

    class ObservedMatrix(QuantizedMatrix):
        selections = []

        def __getitem__(self, rows):
            values = super().__getitem__(rows)
            self.selections.append(values.shape)
            return values

    matrix = ObservedMatrix(pack_int4(quantized), scales, bits=4, shape=quantized.shape, block_rows=3)
    np.testing.assert_array_equal(matrix[[9, 3]], expected_weights[[9, 3]])
    np.testing.assert_array_equal(matrix[8], expected_weights[8])
    np.testing.assert_array_equal(matrix[[]], expected_weights[[]])
    matrix.selections.clear()
    for shape in ((width,), (5, width), (2, 3, width)):
        x = rng.standard_normal(shape).astype(np.float32)
        np.testing.assert_allclose(matrix.matmul(x), x @ expected_weights.T, rtol=2e-6, atol=2e-6)
    assert all(shape[0] <= 3 for shape in matrix.selections)
    with pytest.raises(TypeError, match="full weight conversion"):
        np.asarray(matrix)


def test_int4_rejects_invalid_range_and_storage_shape():
    for bad in (-8, 8):
        with pytest.raises(ValueError, match="between -7 and 7"):
            pack_int4(np.asarray([[bad]], dtype=np.int8))
    with pytest.raises(ValueError, match="2D integer"):
        pack_int4(np.asarray([[0.1]], dtype=np.float32))
    with pytest.raises(ValueError, match="logical shape"):
        QuantizedMatrix(np.zeros((2, 3), dtype=np.uint8), np.ones(2, dtype=np.float32),
                        bits=4, shape=(2, 7))


def test_optional_model_is_not_in_default_exports():
    assert [model[2] for model in exporter.MODELS] == ["lite-minilm", "lite-smollm"]
    assert [model[2] for model in exporter.OPTIONAL_MODELS] == ["lite-smollm360"]


@pytest.mark.parametrize("group_size,width", [(32, 1), (32, 65), (64, 65), (64, 128)])
def test_group_int4_scales_selected_rows_and_bounded_matmul(group_size, width):
    rng = np.random.default_rng(640 + width)
    quantized = rng.integers(-7, 8, size=(17, width), dtype=np.int8)
    groups = (width + group_size - 1) // group_size
    scales = rng.uniform(.001, .1, size=(17, groups)).astype(np.float32)
    expected = quantized.astype(np.float32) * np.repeat(scales, group_size, axis=1)[:, :width]

    class ObservedMatrix(QuantizedMatrix):
        selections = []

        def __getitem__(self, rows):
            values = super().__getitem__(rows)
            self.selections.append(values.shape)
            return values

    matrix = ObservedMatrix(pack_int4(quantized), scales, bits=4, shape=quantized.shape,
                            group_size=group_size, block_rows=3)
    np.testing.assert_array_equal(matrix[[9, 3]], expected[[9, 3]])
    np.testing.assert_array_equal(matrix[8], expected[8])
    np.testing.assert_array_equal(matrix[[]], expected[[]])
    matrix.selections.clear()
    for shape in ((width,), (5, width), (2, 3, width)):
        x = rng.standard_normal(shape).astype(np.float32)
        np.testing.assert_allclose(matrix.matmul(x), x @ expected.T, rtol=2e-6, atol=5e-6)
    assert all(shape[0] <= 3 for shape in matrix.selections)


@pytest.mark.parametrize("group_size", [32, 64])
def test_group_int4_export_and_manifest_validate_partial_group(tmp_path, group_size):
    source = tmp_path / "source"
    source.mkdir()
    rng = np.random.default_rng(100)
    matrix = rng.standard_normal((3, 67)).astype(np.float32)
    matrix[0, :] = 0  # All-zero groups must neither divide by zero nor emit NaN.
    matrix[1, 0] = 30  # The first group's outlier must not rescale other groups.
    _safetensors(source / "model.safetensors", {"matrix": ("F32", matrix)})
    for name in exporter.REQUIRED_ASSETS:
        (source / name).write_text("{}" if name.endswith(".json") else "---\nlicense: apache-2.0\n---\n")
    destination = tmp_path / "export"
    manifest = exporter.export_model(source, destination, "test/model", "test-revision",
                                     quantization="int4", group_size=group_size)
    assert manifest["quantization"] == GROUP_INT4_QUANTIZATION_FORMAT
    assert manifest["group_size"] == group_size
    exported = WeightStore(destination)["matrix"]
    assert isinstance(exported.scales, np.memmap)
    assert exported.group_size == group_size
    for group, start in enumerate(range(0, matrix.shape[1], group_size)):
        stop = min(start + group_size, matrix.shape[1])
        expected_scale = np.max(np.abs(matrix[:, start:stop]), axis=1) / np.float32(7)
        expected_scale[expected_scale == 0] = 1
        np.testing.assert_array_equal(exported.scales[:, group], expected_scale)
        errors = np.abs(exported[:][:, start:stop] - matrix[:, start:stop])
        assert (errors <= expected_scale[:, None] / 2 + 1e-6).all()
    exporter.verify_model(destination, "test/model", "test-revision", quantization="int4", group_size=group_size)
    with pytest.raises(ValueError, match="group size mismatch"):
        exporter.verify_model(destination, "test/model", "test-revision", quantization="int4",
                              group_size=64 if group_size == 32 else 32)
    manifest["tensors"]["matrix"]["group_size"] = group_size + 1
    (destination / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="group size mismatch"):
        WeightStore(destination)["matrix"]
