#!/usr/bin/env python3
"""
safetensors_to_r9700bin.py

Shared Hugging Face safetensors -> Arkuna .r9700bin (256-byte aligned)
quantization helpers and binary writer for AMD Radeon AI PRO R9700 (gfx1201).

Uses ROCmFPX's libggml-base.so (rocmfp4_quantize_q4_0_fast + rocmfp4_validate_row_data_fast)
via ctypes for bit-exact, AVX2-accelerated exhaustive-scale ROCmFP4 quantization.
"""

from __future__ import annotations

import ctypes
import json
import math
import mmap
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ============================================================================
# Arkuna .r9700bin Binary Format Constants (matches arkuna/core/weights_format.hpp)
# ============================================================================
ALIGNMENT = 256
MAGIC = b"ARKN9700"
FORMAT_VERSION = 1

TENSOR_TYPE_F32 = 0
TENSOR_TYPE_Q8_0 = 8
TENSOR_TYPE_Q6_K = 14
TENSOR_TYPE_BF16 = 30
TENSOR_TYPE_Q4_0_ROCMFP4_FAST = 101
TENSOR_TYPE_ARKUNA_3B_WPERM_G128 = 121
TENSOR_TYPE_ARKUNA_3B_WPERM_G32 = 122
WEIGHTS_FLAG_INLINE_SPANS = 1

ROCMFP4_BLOCK_ELEMENTS = 32
ROCMFP4_BLOCK_BYTES = 17
Q8_0_BLOCK_ELEMENTS = 32
Q8_0_BLOCK_BYTES = 34

DEFAULT_ROCMFPX_LIB = (
    Path(__file__).resolve().parents[3] / "ROCmFPX" / "build-cpu" / "bin" / "libggml-base.so"
)


def align_up(value: int, align: int = ALIGNMENT) -> int:
    return (value + align - 1) & ~(align - 1)


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    ref_f64 = ref.astype(np.float64, copy=False).ravel()
    err_f64 = ref_f64 - approx.astype(np.float64, copy=False).ravel()
    sig = float(np.dot(ref_f64, ref_f64))
    noise = float(np.dot(err_f64, err_f64))
    if noise <= 0.0:
        return 99.9
    if sig <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig / noise)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def encode_bf16(arr_f32: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    u32 = arr.view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    bf16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return bf16.tobytes()


# ============================================================================
# Fast Pure-NumPy Mmap Sharded Safetensors Reader (Zero PyTorch Dependency)
# ============================================================================
class ShardedSafetensorsReader:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing {index_path}")
        with open(index_path, "r", encoding="utf-8") as f:
            self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        self._shard_cache: Dict[str, Tuple[object, mmap.mmap, int, Dict]] = {}

    def _open_shard(self, shard_name: str):
        if shard_name in self._shard_cache:
            return self._shard_cache[shard_name]
        path = self.model_dir / shard_name
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack("<Q", mm[:8])[0]
        hdr = json.loads(mm[8 : 8 + hdr_len])
        data_base = 8 + hdr_len
        self._shard_cache[shard_name] = (f, mm, data_base, hdr)
        return self._shard_cache[shard_name]

    def has_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def get_raw_u16_or_f32(self, name: str) -> Tuple[np.ndarray, str]:
        shard = self.weight_map[name]
        _, mm, data_base, hdr = self._open_shard(shard)
        meta = hdr[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        buf = memoryview(mm)[data_base + start : data_base + end]
        if dtype == "BF16":
            arr = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return arr, "BF16"
        if dtype == "F32":
            arr = np.frombuffer(buf, dtype=np.float32).reshape(shape)
            return arr, "F32"
        if dtype == "F16":
            arr = np.frombuffer(buf, dtype=np.float16).reshape(shape)
            return arr, "F16"
        if dtype == "I64":
            arr = np.frombuffer(buf, dtype=np.int64).reshape(shape)
            return arr, "I64"
        raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")

    def get_f32(self, name: str) -> np.ndarray:
        arr, dtype = self.get_raw_u16_or_f32(name)
        if dtype == "BF16":
            return bf16_u16_to_f32(arr)
        if dtype == "F32":
            return np.array(arr, dtype=np.float32, copy=True)
        return arr.astype(np.float32)

    def close(self) -> None:
        for f, mm, _, _ in self._shard_cache.values():
            try:
                mm.close()
            except BufferError:
                pass
            f.close()
        self._shard_cache.clear()


# ============================================================================
# ROCmFPX libggml-base.so ctypes Wrapper
# ============================================================================
class RoCmFP4Backend:
    def __init__(self, lib_path: Path = DEFAULT_ROCMFPX_LIB) -> None:
        if not lib_path.exists():
            raise FileNotFoundError(
                f"ROCmFPX libggml-base.so not found at {lib_path}. "
                "Pass --rocmfpx-lib <path>."
            )
        self._lib = ctypes.CDLL(str(lib_path))

        self._quant_fast = self._lib.rocmfp4_quantize_q4_0_fast
        self._quant_fast.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        self._quant_fast.restype = ctypes.c_size_t

        self._dequant_fast = self._lib.rocmfp4_dequantize_row_q4_0_fast
        self._dequant_fast.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        self._dequant_fast.restype = None

        self._validate_fast = self._lib.rocmfp4_validate_row_data_fast
        self._validate_fast.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self._validate_fast.restype = ctypes.c_bool

    def quantize_rocmfp4_fast(
        self, arr_f32: np.ndarray, measure_sqnr: bool = False
    ) -> Tuple[bytes, Optional[float]]:
        arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
        if arr.ndim < 1:
            raise ValueError("Expected >= 1D array for ROCmFP4 quantization")
        k = int(arr.shape[-1])
        if k % ROCMFP4_BLOCK_ELEMENTS != 0:
            raise ValueError(f"Last dim K={k} must be divisible by {ROCMFP4_BLOCK_ELEMENTS}")
        nrows = int(arr.size // k)
        row_bytes = (k // ROCMFP4_BLOCK_ELEMENTS) * ROCMFP4_BLOCK_BYTES
        out_buf = np.empty(nrows * row_bytes, dtype=np.uint8)

        nbytes = self._quant_fast(
            arr.ctypes.data,
            out_buf.ctypes.data,
            nrows,
            k,
            None,
        )
        if nbytes != out_buf.nbytes:
            raise RuntimeError(f"rocmfp4_quantize_q4_0_fast returned {nbytes}, expected {out_buf.nbytes}")

        sample_rows = sorted({0, nrows // 2, nrows - 1})
        for r in sample_rows:
            ptr = out_buf.ctypes.data + r * row_bytes
            if not self._validate_fast(ptr, row_bytes):
                raise RuntimeError(f"rocmfp4_validate_row_data_fast failed at row {r}")

        sqnr = None
        if measure_sqnr:
            n_check = min(nrows, 64)
            step = max(1, nrows // n_check)
            ref_rows = []
            dec_rows = []
            tmp_dec = np.empty(k, dtype=np.float32)
            for r in range(0, nrows, step)[:n_check]:
                self._dequant_fast(out_buf.ctypes.data + r * row_bytes, tmp_dec.ctypes.data, k)
                ref_rows.append(arr.reshape(nrows, k)[r])
                dec_rows.append(tmp_dec.copy())
            sqnr = compute_sqnr_db(np.stack(ref_rows), np.stack(dec_rows))

        return out_buf.tobytes(), sqnr


# ============================================================================
# Q8_0 Quantizer (BlockQ8_0: uint16 fp16 scale + 32 x int8 = 34 bytes)
# ============================================================================
def quantize_q8_0(arr_f32: np.ndarray, measure_sqnr: bool = False) -> Tuple[bytes, Optional[float]]:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    k = int(arr.shape[-1])
    if k % Q8_0_BLOCK_ELEMENTS != 0:
        raise ValueError(f"Last dim K={k} must be divisible by {Q8_0_BLOCK_ELEMENTS}")
    blocks = arr.reshape(-1, Q8_0_BLOCK_ELEMENTS)
    amax = np.max(np.abs(blocks), axis=1)
    d_f32 = amax / 127.0
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)
    inv_d = np.where(d_eff > 0.0, 1.0 / d_eff, 0.0).astype(np.float32)
    qs = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)

    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = qs.view(np.uint8)

    sqnr = None
    if measure_sqnr:
        sample = min(n_blocks, 4096)
        dec = qs[:sample].astype(np.float32) * d_eff[:sample, None]
        sqnr = compute_sqnr_db(blocks[:sample], dec)

    return out.tobytes(), sqnr


def quantize_q8_0_fast_chunked(arr_bf16_u16: np.ndarray, chunk_rows: int = 32768) -> bytes:
    """Fast vectorized BF16 -> Q8_0 for large 2D tables."""
    n_rows, k = arr_bf16_u16.shape
    assert k % Q8_0_BLOCK_ELEMENTS == 0
    n_blocks = k // Q8_0_BLOCK_ELEMENTS
    out = bytearray(n_rows * n_blocks * Q8_0_BLOCK_BYTES)
    out_mv = memoryview(out)
    pos = 0
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        sub_f32 = bf16_u16_to_f32(arr_bf16_u16[r0:r1]).reshape(-1, Q8_0_BLOCK_ELEMENTS)
        max_abs = np.max(np.abs(sub_f32), axis=1)
        d_f32 = max_abs / 127.0
        d_f16 = d_f32.astype(np.float16)
        inv_d = np.where(d_f16 != 0, 1.0 / d_f16.astype(np.float32), 0.0)
        qs = np.clip(np.rint(sub_f32 * inv_d[:, None]), -127, 127).astype(np.int8)
        nb = sub_f32.shape[0]
        blk = np.empty((nb, Q8_0_BLOCK_BYTES), dtype=np.uint8)
        blk[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
        blk[:, 2:34] = qs.view(np.uint8)
        raw = blk.tobytes()
        out_mv[pos : pos + len(raw)] = raw
        pos += len(raw)
    return bytes(out)


# ============================================================================
# .r9700bin Streaming Writer
# ============================================================================
class ArkunaBinWriter:
    def __init__(
        self,
        out_path: Path,
        flags: int = 0,
        rotation_dim: int = 0,
        inline_span_count: int = 0,
    ) -> None:
        self.out_path = out_path
        self.flags = int(flags)
        self.rotation_dim = int(rotation_dim)
        self.inline_span_count = int(inline_span_count)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(out_path, "wb")
        table_bytes = align_up(self.inline_span_count * 24, ALIGNMENT) if (self.flags & WEIGHTS_FLAG_INLINE_SPANS) else 0
        self._f.write(b"\x00" * (ALIGNMENT + table_bytes))
        self._cursor = ALIGNMENT + table_bytes
        self.tensors: List[dict] = []

    def write_tensor(self, name: str, raw_bytes: bytes, type_id: int) -> dict:
        offset = align_up(self._cursor, ALIGNMENT)
        pad = offset - self._cursor
        if pad > 0:
            self._f.write(b"\x00" * pad)
            self._cursor += pad
        self._f.write(raw_bytes)
        n_bytes = len(raw_bytes)
        self._cursor += n_bytes
        info = {
            "name": name,
            "offset": offset,
            "n_bytes": n_bytes,
            "type_id": type_id,
        }
        self.tensors.append(info)
        return info

    def close(self) -> int:
        total_bytes = align_up(self._cursor, ALIGNMENT)
        final_pad = total_bytes - self._cursor
        if final_pad > 0:
            self._f.write(b"\x00" * final_pad)
            self._cursor += final_pad
        header = struct.pack(
            "<8sIIQQII216x",
            MAGIC,
            FORMAT_VERSION,
            ALIGNMENT,
            len(self.tensors),
            total_bytes,
            self.flags,
            self.rotation_dim,
        )
        assert len(header) == ALIGNMENT
        self._f.seek(0)
        self._f.write(header)
        if self.flags & WEIGHTS_FLAG_INLINE_SPANS:
            assert len(self.tensors) == self.inline_span_count, (
                f"Inline span count mismatch: {len(self.tensors)} != {self.inline_span_count}"
            )
            self._f.seek(ALIGNMENT)
            for t in self.tensors:
                self._f.write(struct.pack("<QQI4x", int(t["offset"]), int(t["n_bytes"]), int(t["type_id"])))
        self._f.close()
        return total_bytes
