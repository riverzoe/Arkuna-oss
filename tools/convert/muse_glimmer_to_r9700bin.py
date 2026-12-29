#!/usr/bin/env python3
"""
muse_glimmer_to_r9700bin.py

Converts Hugging Face meta-models/Muse-Glimmer-1.5-30B safetensors (BF16) into:
  1. muse_glimmer_15_30b_rocmfp4.r9700bin (~17.5 GiB, 256-byte aligned) for R9700 VRAM
  2. include/arkuna/models/muse_glimmer/offsets.hpp (compile-time TensorSpan layout)

Default mixed-precision recipe (aligned with Meta NVFP4 design + Arkuna R9700 best practices):
  - All 1D RMSNorms (input/post_attn/pre_ffn/post_ffn/final): F32 (or --norm-policy bf16)
  - embed_tokens & lm_head: BF16 (configurable: bf16 / q8_0 / rocmfp4)
  - All 52 decoder linear layers (q/k/v/o/attn_gate, mlp gate/up/down): Q4_0_ROCMFP4_FAST
  - Optional: --global-attn-policy q8_0 (protect 13 full_attention layers),
              --protect-edge-layers N (protect first/last N layers in Q8_0),
              --vision-policy {skip,bf16,q8_0} (default: skip for text-only engine)

Pure NumPy + mmap + ROCmFPX libggml-base.so (no PyTorch dependency).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Reuse ROCmFP4 ctypes wrapper, ArkunaBinWriter, and ShardedSafetensorsReader
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safetensors_to_r9700bin import (
    ArkunaBinWriter,
    DEFAULT_ROCMFPX_LIB,
    RoCmFP4Backend,
    ShardedSafetensorsReader,
    TENSOR_TYPE_ARKUNA_3B_WPERM_G128,
    TENSOR_TYPE_ARKUNA_3B_WPERM_G32,
    TENSOR_TYPE_BF16,
    TENSOR_TYPE_F32,
    TENSOR_TYPE_Q4_0_ROCMFP4_FAST,
    TENSOR_TYPE_Q8_0,
    WEIGHTS_FLAG_INLINE_SPANS,
    bf16_u16_to_f32,
    quantize_q8_0,
    quantize_q8_0_fast_chunked,
)


def _fmt_span(tensors: Dict[str, Tuple[int, int, int]], key: str) -> str:
    if key not in tensors:
        return "{0ULL, 0ULL, 0U}"
    off, nb, tid = tensors[key]
    return f"{{{off}ULL, {nb}ULL, {tid}U}}"


def build_muse_glimmer_offsets_header(
    tensors_in,
    total_bytes: int,
    num_layers: int,
    out_header: Path,
    source_name: str,
) -> None:
    if isinstance(tensors_in, list):
        tensors = {t["name"]: (t["offset"], t["n_bytes"], t["type_id"]) for t in tensors_in}
    else:
        tensors = tensors_in

    lines: List[str] = [
        "#pragma once",
        "",
        "#include <array>",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        '#include "arkuna/core/weights_format.hpp"',
        "",
        "namespace arkuna {",
        "namespace models {",
        "namespace muse_glimmer {",
        "namespace weights {",
        "",
        "using ::arkuna::weights::TensorSpan;",
        "using ::arkuna::weights::TensorType;",
        "using ::arkuna::weights::WeightLayoutSpec;",
        "",
        f"// Auto-generated from {source_name} by tools/convert/muse_glimmer_to_r9700bin.py",
        "// Note: RMSNorm weights are stored raw (unmodified from safetensors; apply (1 + w) in kernel if required).",
        f"inline constexpr uint64_t TOTAL_BYTES = {total_bytes}ULL;",
        f"inline constexpr uint64_t TENSOR_COUNT = {len(tensors)}ULL;",
        f"inline constexpr size_t NUM_LAYERS = {num_layers};",
        "inline constexpr WeightLayoutSpec LAYOUT_SPEC = {TENSOR_COUNT, TOTAL_BYTES};",
        "",
        f"inline constexpr TensorSpan TOKEN_EMBD = {_fmt_span(tensors, 'token_embd')};",
        f"inline constexpr TensorSpan OUTPUT_NORM = {_fmt_span(tensors, 'output_norm')};",
        f"inline constexpr TensorSpan LM_HEAD = {_fmt_span(tensors, 'lm_head')};",
        "",
        "struct LayerSpans {",
        "    TensorSpan input_layernorm;",
        "    TensorSpan post_attention_layernorm;",
        "    TensorSpan pre_feedforward_layernorm;",
        "    TensorSpan post_feedforward_layernorm;",
        "    TensorSpan q_proj;",
        "    TensorSpan k_proj;",
        "    TensorSpan v_proj;",
        "    TensorSpan o_proj;",
        "    TensorSpan attn_gate_proj;",
        "    TensorSpan mlp_gate_proj;",
        "    TensorSpan mlp_up_proj;",
        "    TensorSpan mlp_down_proj;",
        "};",
        "",
        "inline constexpr std::array<LayerSpans, NUM_LAYERS> LAYERS = {{",
    ]

    for i in range(num_layers):
        p = f"blk.{i}."
        lines.append("    {")
        lines.append(f"        {_fmt_span(tensors, p + 'input_layernorm')},")
        lines.append(f"        {_fmt_span(tensors, p + 'post_attention_layernorm')},")
        lines.append(f"        {_fmt_span(tensors, p + 'pre_feedforward_layernorm')},")
        lines.append(f"        {_fmt_span(tensors, p + 'post_feedforward_layernorm')},")
        lines.append(f"        {_fmt_span(tensors, p + 'q_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'k_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'v_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'o_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'attn_gate_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'mlp_gate_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'mlp_up_proj')},")
        lines.append(f"        {_fmt_span(tensors, p + 'mlp_down_proj')},")
        lines.append("    },")

    lines.extend([
        "}};",
        "",
        "} // namespace weights",
        "} // namespace muse_glimmer",
        "} // namespace models",
        "} // namespace arkuna",
        "",
    ])

    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(lines), encoding="utf-8")


_CB3_VALS = np.array([-13.0, -8.0, -4.0, -1.0, 1.0, 4.0, 8.0, 13.0], dtype=np.float32)
_UE4M3_GRID_U8 = np.arange(0, 0x7F, dtype=np.uint8)
_UE4M3_GRID_F32 = np.array(
    [
        (float(u & 7) / 1024.0)
        if ((u >> 3) & 0xF) == 0
        else np.uint32((((int((u >> 3) & 0xF) + 119) << 23) | (int(u & 7) << 20))).view(np.float32).item()
        for u in range(0x7F)
    ],
    dtype=np.float32,
)


def fwht128_along_k(x_f32: np.ndarray) -> np.ndarray:
    """Orthonormal 128-point Fast Walsh-Hadamard Transform along last dimension K (K % 128 == 0)."""
    assert x_f32.ndim == 2 and (x_f32.shape[1] % 128 == 0)
    y = x_f32.astype(np.float32, copy=True).reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h <<= 1
    y = y.reshape(x_f32.shape) * np.float32(1.0 / np.sqrt(128.0))
    return np.ascontiguousarray(y, dtype=np.float32)


def _quant_lloyd13_codes(scaled: np.ndarray) -> np.ndarray:
    """Map x / d -> 3-bit code in {0..7} for {-13, -8, -4, -1, +1, +4, +8, +13}."""
    ax = np.abs(scaled)
    pos_idx = (ax >= 2.5).astype(np.uint8) + (ax >= 6.0).astype(np.uint8) + (ax >= 10.5).astype(np.uint8)
    return np.where(scaled < 0.0, 3 - pos_idx, 4 + pos_idx).astype(np.uint8)


def quantize_arkuna_3bit_wperm(
    w_f32: np.ndarray,
    *,
    is_g32: bool,
    apply_fwht128: bool = True,
    measure_sqnr: bool = False,
) -> Tuple[bytes, int, Optional[float]]:
    """Encode [M, K] float32 matrix into single-stream Arkuna3BitPlane (G128=800B or G32=832B per 16x128 tile)."""
    assert w_f32.ndim == 2 and (w_f32.shape[0] % 16 == 0) and (w_f32.shape[1] % 128 == 0)
    M, K = w_f32.shape
    x = fwht128_along_k(w_f32) if apply_fwht128 else np.ascontiguousarray(w_f32, dtype=np.float32)
    n_tm, n_tk = M // 16, K // 128

    if not is_g32:
        xg = x.reshape(M, n_tk, 128)
        amax = np.max(np.abs(xg), axis=2)
        best_err = np.full((M, n_tk), np.inf, dtype=np.float32)
        best_h = np.zeros((M, n_tk), dtype=np.float16)
        for step in range(17):
            alpha = np.float32(0.68 + 0.025 * step)
            dh = (amax * (alpha / np.float32(13.0))).astype(np.float16)
            d = dh.astype(np.float32)
            inv_d = np.where(d > 0.0, 1.0 / np.maximum(d, 1e-30), 0.0).astype(np.float32)
            codes = _quant_lloyd13_codes(xg * inv_d[:, :, None])
            qv = _CB3_VALS[codes] * d[:, :, None]
            err = np.sum((xg - qv) ** 2, axis=2)
            mask = (d > 0.0) & (err < best_err)
            best_err = np.where(mask, err, best_err)
            best_h = np.where(mask, dh, best_h)
        d = best_h.astype(np.float32)
        inv_d = np.where(d > 0.0, 1.0 / np.maximum(d, 1e-30), 0.0).astype(np.float32)
        codes_all = np.where(d[:, :, None] > 0.0, _quant_lloyd13_codes(xg * inv_d[:, :, None]), np.uint8(4))
        if measure_sqnr:
            deq = (_CB3_VALS[codes_all] * d[:, :, None]).reshape(M, K)
        scales_tiles = best_h.reshape(n_tm, 16, n_tk).transpose(0, 2, 1).reshape(n_tm * n_tk, 16).view(np.uint8)
        tile_bytes = 800
        type_id = TENSOR_TYPE_ARKUNA_3B_WPERM_G128
    else:
        nb32 = K // 32
        xg = x.reshape(M, nb32, 32)
        amax = np.max(np.abs(xg), axis=2)
        ctr = np.searchsorted(_UE4M3_GRID_F32, amax / np.float32(13.0)).clip(0, 0x7E)
        best_err = np.full((M, nb32), np.inf, dtype=np.float32)
        best_e = np.zeros((M, nb32), dtype=np.uint8)
        for delta in range(-8, 5):
            ec = np.clip(ctr + delta, 1, 0x7E).astype(np.uint8)
            d = _UE4M3_GRID_F32[ec]
            codes = _quant_lloyd13_codes(xg / d[:, :, None])
            qv = _CB3_VALS[codes] * d[:, :, None]
            err = np.sum((xg - qv) ** 2, axis=2)
            mask = (amax > 0.0) & (err < best_err)
            best_err = np.where(mask, err, best_err)
            best_e = np.where(mask, ec, best_e)
        d = _UE4M3_GRID_F32[best_e]
        inv_d = np.where(d > 0.0, 1.0 / np.maximum(d, 1e-30), 0.0).astype(np.float32)
        codes_all = np.where(d[:, :, None] > 0.0, _quant_lloyd13_codes(xg * inv_d[:, :, None]), np.uint8(4))
        if measure_sqnr:
            deq = (_CB3_VALS[codes_all] * d[:, :, None]).reshape(M, K)
        # [n_tm, 16, n_tk, 4] -> [n_tm, n_tk, 4, 16] -> [n_tiles, 64]
        scales_tiles = best_e.reshape(n_tm, 16, n_tk, 4).transpose(0, 2, 3, 1).reshape(n_tm * n_tk, 64)
        tile_bytes = 832
        type_id = TENSOR_TYPE_ARKUNA_3B_WPERM_G32

    sqnr_db: Optional[float] = None
    if measure_sqnr:
        sp = float(np.sum(x.astype(np.float64) ** 2))
        ep = float(np.sum((x.astype(np.float64) - deq.astype(np.float64)) ** 2))
        sqnr_db = 10.0 * float(np.log10(sp / max(ep, 1e-30)))

    # Pack [n_tm, 16(sub), n_tk, 4(bi), 32(col)] -> [n_tiles, 2(half), 16(sub), 4(bi), 4(t)]
    c_tiles = codes_all.reshape(n_tm, 16, n_tk, 4, 32).transpose(0, 2, 1, 3, 4).reshape(n_tm * n_tk, 16, 4, 32)
    out = np.empty((n_tm * n_tk, tile_bytes), dtype=np.uint8)
    q2_dst = out[:, :512].reshape(n_tm * n_tk, 2, 16, 4, 4)
    q1_nib = np.empty((n_tm * n_tk, 2, 16, 4, 4), dtype=np.uint8)
    for half in range(2):
        c0 = c_tiles[:, :, :, half * 8 : half * 8 + 4]
        c1 = c_tiles[:, :, :, half * 8 + 4 : half * 8 + 8]
        c2 = c_tiles[:, :, :, 16 + half * 8 : 16 + half * 8 + 4]
        c3 = c_tiles[:, :, :, 16 + half * 8 + 4 : 16 + half * 8 + 8]
        q2_dst[:, half] = (c0 & 3) | ((c1 & 3) << 2) | ((c2 & 3) << 4) | ((c3 & 3) << 6)
        q1_nib[:, half] = ((c0 >> 2) & 1) | (((c1 >> 2) & 1) << 1) | (((c2 >> 2) & 1) << 2) | (((c3 >> 2) & 1) << 3)
    q1_dst = out[:, 512:768].reshape(n_tm * n_tk, 2, 16, 2, 4)
    q1_dst[:, :, :, 0, :] = q1_nib[:, :, :, 0, :] | (q1_nib[:, :, :, 1, :] << 4)
    q1_dst[:, :, :, 1, :] = q1_nib[:, :, :, 2, :] | (q1_nib[:, :, :, 3, :] << 4)
    out[:, 768:] = scales_tiles
    return out.tobytes(), type_id, sqnr_db


def _encode_tensor(
    backend: RoCmFP4Backend,
    raw_arr: np.ndarray,
    src_dtype: str,
    policy: str,
    measure_sqnr: bool,
) -> Tuple[bytes, int, Optional[float]]:
    """Encode a tensor from safetensors into (raw_bytes, type_id, sqnr_db)."""
    if policy == "bf16":
        if src_dtype == "BF16":
            return np.ascontiguousarray(raw_arr).tobytes(), TENSOR_TYPE_BF16, None
        f32 = raw_arr.astype(np.float32)
        bf16_u16 = ((f32.view(np.uint32) + 0x7FFF + ((f32.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
        return bf16_u16.tobytes(), TENSOR_TYPE_BF16, None

    if policy == "f32":
        f32 = bf16_u16_to_f32(raw_arr) if src_dtype == "BF16" else np.ascontiguousarray(raw_arr, dtype=np.float32)
        return np.ascontiguousarray(f32, dtype=np.float32).tobytes(), TENSOR_TYPE_F32, None

    if policy == "q8_0":
        if src_dtype == "BF16" and raw_arr.ndim == 2 and not measure_sqnr:
            return quantize_q8_0_fast_chunked(raw_arr), TENSOR_TYPE_Q8_0, None
        f32 = bf16_u16_to_f32(raw_arr) if src_dtype == "BF16" else np.ascontiguousarray(raw_arr, dtype=np.float32)
        raw_bytes, sqnr = quantize_q8_0(f32, measure_sqnr=measure_sqnr)
        return raw_bytes, TENSOR_TYPE_Q8_0, sqnr

    if policy == "rocmfp4":
        f32 = bf16_u16_to_f32(raw_arr) if src_dtype == "BF16" else np.ascontiguousarray(raw_arr, dtype=np.float32)
        raw_bytes, sqnr = backend.quantize_rocmfp4_fast(f32, measure_sqnr=measure_sqnr)
        return raw_bytes, TENSOR_TYPE_Q4_0_ROCMFP4_FAST, sqnr

    if policy in ("3bit_g128_fwht128", "3bit_g32_fwht128"):
        f32 = bf16_u16_to_f32(raw_arr) if src_dtype == "BF16" else np.ascontiguousarray(raw_arr, dtype=np.float32)
        return quantize_arkuna_3bit_wperm(
            f32,
            is_g32=(policy == "3bit_g32_fwht128"),
            apply_fwht128=True,
            measure_sqnr=measure_sqnr,
        )

    raise ValueError(f"Unknown policy: {policy}")


def convert_muse_glimmer(
    model_dir: Path,
    out_bin: Path,
    out_header: Path,
    backend: RoCmFP4Backend,
    *,
    embed_policy: str = "bf16",
    lm_head_policy: str = "bf16",
    norm_policy: str = "f32",
    attn_policy: str = "rocmfp4",
    global_attn_policy: str = "rocmfp4",
    mlp_policy: str = "rocmfp4",
    protect_edge_layers: int = 0,
    vision_policy: str = "skip",
    threads: int = 8,
) -> None:
    t0 = time.time()
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg["text_config"]
    num_layers = int(text_cfg["num_hidden_layers"])
    layer_types: List[str] = list(text_cfg["layer_types"])
    assert len(layer_types) == num_layers

    reader = ShardedSafetensorsReader(model_dir)
    use_3bit_q2 = (mlp_policy == "3bit_q2")
    total_expected_tensors = 3 + num_layers * 12
    writer = ArkunaBinWriter(
        out_bin,
        flags=(WEIGHTS_FLAG_INLINE_SPANS if use_3bit_q2 else 0),
        rotation_dim=(128 if use_3bit_q2 else 0),
        inline_span_count=(total_expected_tensors if use_3bit_q2 else 0),
    )
    sqnr_log: Dict[str, List[float]] = {"rocmfp4": [], "q8_0": [], "3bit_g128_fwht128": [], "3bit_g32_fwht128": []}
    bytes_by_group: Dict[str, int] = {}

    def record_tensor(ark_name: str, group: str, raw_bytes: bytes, type_id: int, pol: str, sqnr: Optional[float]) -> None:
        writer.write_tensor(ark_name, raw_bytes, type_id)
        bytes_by_group[group] = bytes_by_group.get(group, 0) + len(raw_bytes)
        if sqnr is not None and pol in sqnr_log:
            sqnr_log[pol].append(sqnr)

    # 1. Global tensors (embed_tokens, final norm, lm_head)
    print(
        f"[1/3] Converting global tensors (embed={embed_policy}, lm_head={lm_head_policy}, norm={norm_policy})...",
        flush=True,
    )
    t_g = time.time()
    for ark_name, hf_name, pol, grp in [
        ("token_embd", "model.language_model.embed_tokens.weight", embed_policy, "embed_tokens"),
        ("output_norm", "model.language_model.norm.weight", norm_policy, "norms"),
        ("lm_head", "lm_head.weight", lm_head_policy, "lm_head"),
    ]:
        arr, dt = reader.get_raw_u16_or_f32(hf_name)
        raw_bytes, tid, sqnr = _encode_tensor(backend, arr, dt, pol, measure_sqnr=(pol == "rocmfp4"))
        record_tensor(ark_name, grp, raw_bytes, tid, pol, sqnr)
    print(f"  Global tensors done in {time.time() - t_g:.1f}s", flush=True)

    # 2. 52 Decoder Layers
    print(
        f"[2/3] Converting {num_layers} Muse-Glimmer decoder layers "
        f"(attn={attn_policy}, global_attn={global_attn_policy}, mlp={mlp_policy}, "
        f"edge_protect={protect_edge_layers}, threads={threads})...",
        flush=True,
    )

    pool = ThreadPoolExecutor(max_workers=max(1, threads))
    try:
        for i in range(num_layers):
            t_l = time.time()
            is_full = layer_types[i] == "full_attention"
            is_edge = protect_edge_layers > 0 and (i < protect_edge_layers or i >= num_layers - protect_edge_layers)

            cur_attn_pol = "q8_0" if is_edge else (global_attn_policy if is_full else attn_policy)
            is_3bit_mid = (mlp_policy == "3bit_q2") and (4 <= i < num_layers - 8) and (not is_edge)
            cur_mlp_gate_pol = "3bit_g128_fwht128" if is_3bit_mid else ("q8_0" if is_edge else ("rocmfp4" if mlp_policy == "3bit_q2" else mlp_policy))
            cur_mlp_down_pol = "3bit_g32_fwht128" if is_3bit_mid else cur_mlp_gate_pol

            hf_p = f"model.language_model.layers.{i}."
            ark_p = f"blk.{i}."

            # Sample SQNR on layers 0, 3 (first full), 25 (mid), 51 (last) to keep conversion fast
            sample_sqnr = i in (0, 3, num_layers // 2, num_layers - 1)

            # Norms (serial, tiny)
            for norm_name in (
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ):
                arr, dt = reader.get_raw_u16_or_f32(hf_p + norm_name + ".weight")
                raw_bytes, tid, sqnr = _encode_tensor(backend, arr, dt, norm_policy, measure_sqnr=False)
                record_tensor(ark_p + norm_name, "norms", raw_bytes, tid, norm_policy, sqnr)

            # Linear projections (parallelized across threads; libggml-base.so releases GIL)
            proj_specs = [
                ("q_proj", "self_attn.q_proj.weight", cur_attn_pol, "attn_global" if is_full else "attn_swa"),
                ("k_proj", "self_attn.k_proj.weight", cur_attn_pol, "attn_global" if is_full else "attn_swa"),
                ("v_proj", "self_attn.v_proj.weight", cur_attn_pol, "attn_global" if is_full else "attn_swa"),
                ("o_proj", "self_attn.o_proj.weight", cur_attn_pol, "attn_global" if is_full else "attn_swa"),
                ("attn_gate_proj", "self_attn.gate_proj.weight", cur_attn_pol, "attn_global" if is_full else "attn_swa"),
                ("mlp_gate_proj", "mlp.gate_proj.weight", cur_mlp_gate_pol, "mlp"),
                ("mlp_up_proj", "mlp.up_proj.weight", cur_mlp_gate_pol, "mlp"),
                ("mlp_down_proj", "mlp.down_proj.weight", cur_mlp_down_pol, "mlp"),
            ]

            def _job(spec):
                ark_s, hf_s, pol_s, grp_s = spec
                arr_s, dt_s = reader.get_raw_u16_or_f32(hf_p + hf_s)
                rb, tid_s, sqnr_s = _encode_tensor(
                    backend,
                    arr_s,
                    dt_s,
                    pol_s,
                    measure_sqnr=(sample_sqnr and pol_s in ("rocmfp4", "q8_0", "3bit_g128_fwht128", "3bit_g32_fwht128")),
                )
                return ark_s, grp_s, rb, tid_s, pol_s, sqnr_s

            results = list(pool.map(_job, proj_specs))
            for ark_s, grp_s, rb, tid_s, pol_s, sqnr_s in results:
                record_tensor(ark_p + ark_s, grp_s, rb, tid_s, pol_s, sqnr_s)

            kind = "Full" if is_full else "SWA "
            edge_tag = " [EDGE Q8_0]" if is_edge else ""
            print(
                f"  Layer {i:2d}/{num_layers - 1} ({kind}{edge_tag}) done in {time.time() - t_l:.1f}s",
                flush=True,
            )

        # 3. Optional Vision Tower + Adapter + Projection
        if vision_policy != "skip":
            print(f"[3/3] Converting Vision tower + adapter + projection (policy={vision_policy})...", flush=True)
            t_v = time.time()
            vision_keys = sorted(
                k for k in reader.weight_map.keys()
                if k.startswith("model.vision_tower.")
                or k.startswith("model.vision_adapter.")
                or k.startswith("model.vision_projection.")
            )
            for k in vision_keys:
                arr, dt = reader.get_raw_u16_or_f32(k)
                is_2d_weight = arr.ndim == 2 and k.endswith(".weight") and (arr.shape[1] % 32 == 0)
                pol = vision_policy if is_2d_weight else ("f32" if norm_policy == "f32" else "bf16")
                raw_bytes, tid, sqnr = _encode_tensor(backend, arr, dt, pol, measure_sqnr=False)
                ark_name = k.replace("model.", "")
                record_tensor(ark_name, "vision", raw_bytes, tid, pol, sqnr)
            print(f"  Vision done ({len(vision_keys)} tensors) in {time.time() - t_v:.1f}s", flush=True)
        else:
            print("[3/3] Skipping Vision tower (--vision-policy=skip, text-only .r9700bin).", flush=True)
    finally:
        pool.shutdown(wait=True)

    total_bytes = writer.close()
    if out_header is not None and not use_3bit_q2:
        build_muse_glimmer_offsets_header(writer.tensors, total_bytes, num_layers, out_header, str(model_dir.name))
    reader.close()

    actual_size = out_bin.stat().st_size
    assert actual_size == total_bytes, f"File size mismatch: {actual_size} != {total_bytes}"

    elapsed = time.time() - t0
    print("==========================================================")
    print(f" Conversion Complete in {elapsed:.1f}s")
    print(f" Output Binary : {out_bin} ({total_bytes / (1024**3):.2f} GiB, {len(writer.tensors)} tensors)")
    print(f" Output Header : {out_header}")
    for grp, nb in sorted(bytes_by_group.items()):
        print(f"   Group [{grp:12s}] : {nb / (1024**3):.3f} GiB")
    for pol, vals in sqnr_log.items():
        if vals:
            print(f" SQNR  [{pol:12s}] : mean={np.mean(vals):.2f} dB, min={np.min(vals):.2f} dB ({len(vals)} sampled)")
    print("==========================================================")


def run_self_test(backend: RoCmFP4Backend) -> None:
    rng = np.random.default_rng(42)
    print("Running Muse-Glimmer-1.5-30B Converter Self-Test...")
    # Test representative Muse-Glimmer-1.5-30B shapes:
    # q_proj/gate_proj [*, 6656], o_proj [*, 4096], mlp.down_proj [*, 19968]
    for shape in [(64, 6656), (64, 4096), (32, 19968)]:
        w = rng.normal(0.0, 0.03, size=shape).astype(np.float32)
        raw, sqnr = backend.quantize_rocmfp4_fast(w, measure_sqnr=True)
        expected_bytes = shape[0] * (shape[1] // 32) * 17
        assert len(raw) == expected_bytes, f"Unexpected byte length {len(raw)} != {expected_bytes}"
        assert sqnr is not None and sqnr > 20.0, f"Low SQNR: {sqnr}"
        print(f"  [PASS] ROCmFP4 {shape}: {len(raw)} B, SQNR={sqnr:.2f} dB")

    # Test BF16 passthrough + Q8_0
    w_f32 = rng.normal(0.0, 0.04, size=(64, 6656)).astype(np.float32)
    w_bf16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
    rb_bf16, tid_bf16, _ = _encode_tensor(backend, w_bf16, "BF16", "bf16", False)
    assert tid_bf16 == TENSOR_TYPE_BF16 and len(rb_bf16) == 64 * 6656 * 2
    rb_q8, tid_q8, sqnr_q8 = _encode_tensor(backend, w_bf16, "BF16", "q8_0", True)
    assert tid_q8 == TENSOR_TYPE_Q8_0 and sqnr_q8 is not None and sqnr_q8 > 35.0
    print(f"  [PASS] BF16 ({len(rb_bf16)} B) & Q8_0 ({len(rb_q8)} B, SQNR={sqnr_q8:.2f} dB)")

    rb_3g128, tid_3g128, sqnr_3g128 = _encode_tensor(backend, w_bf16, "BF16", "3bit_g128_fwht128", True)
    assert tid_3g128 == TENSOR_TYPE_ARKUNA_3B_WPERM_G128 and len(rb_3g128) == (64 // 16) * (6656 // 128) * 800
    assert sqnr_3g128 is not None and sqnr_3g128 > 14.0
    w_down_bf16 = (rng.normal(0.0, 0.04, size=(32, 19968)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    rb_3g32, tid_3g32, sqnr_3g32 = _encode_tensor(backend, w_down_bf16, "BF16", "3bit_g32_fwht128", True)
    assert tid_3g32 == TENSOR_TYPE_ARKUNA_3B_WPERM_G32 and len(rb_3g32) == (32 // 16) * (19968 // 128) * 832
    assert sqnr_3g32 is not None and sqnr_3g32 > 14.0
    print(
        f"  [PASS] 3Bit-G128+FWHT128 ({len(rb_3g128)} B, SQNR={sqnr_3g128:.2f} dB) & "
        f"3Bit-G32+FWHT128 ({len(rb_3g32)} B, SQNR={sqnr_3g32:.2f} dB)"
    )
    print("All Muse-Glimmer converter self-tests PASSED!")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert meta-models/Muse-Glimmer-1.5-30B safetensors to Arkuna .r9700bin (ROCmFP4 mixed precision)"
    )
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--header", type=Path, default=Path("include/arkuna/models/muse_glimmer/offsets.hpp"))
    p.add_argument("--rocmfpx-lib", type=Path, default=DEFAULT_ROCMFPX_LIB)
    p.add_argument("--embed-policy", choices=["bf16", "q8_0", "rocmfp4"], default="bf16")
    p.add_argument("--lm-head-policy", choices=["bf16", "q8_0", "rocmfp4"], default="bf16")
    p.add_argument("--norm-policy", choices=["f32", "bf16"], default="f32")
    p.add_argument("--attn-policy", choices=["rocmfp4", "q8_0"], default="rocmfp4")
    p.add_argument("--global-attn-policy", choices=["rocmfp4", "q8_0"], default="rocmfp4")
    p.add_argument("--mlp-policy", choices=["rocmfp4", "q8_0", "3bit_q2"], default="rocmfp4")
    p.add_argument("--protect-edge-layers", type=int, default=0, help="Keep first/last N layers in Q8_0")
    p.add_argument("--vision-policy", choices=["skip", "bf16", "q8_0"], default="skip")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    backend = RoCmFP4Backend(args.rocmfpx_lib)
    if args.self_test:
        run_self_test(backend)
        return

    if not args.model_dir or not args.output:
        p.error("--model-dir and --output are required")

    convert_muse_glimmer(
        model_dir=args.model_dir,
        out_bin=args.output,
        out_header=args.header,
        backend=backend,
        embed_policy=args.embed_policy,
        lm_head_policy=args.lm_head_policy,
        norm_policy=args.norm_policy,
        attn_policy=args.attn_policy,
        global_attn_policy=args.global_attn_policy,
        mlp_policy=args.mlp_policy,
        protect_edge_layers=args.protect_edge_layers,
        vision_policy=args.vision_policy,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
