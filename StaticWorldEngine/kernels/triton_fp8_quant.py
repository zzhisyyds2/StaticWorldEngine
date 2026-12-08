import torch
import triton
import triton.language as tl

FP8_E4M3_MAX = 448.0


@triton.jit
def _rowwise_fp8_quant_single_pass_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    stride_xm,
    stride_qm,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """
    2D vectorized single-pass SRAM dynamic row-wise FP8 (float8_e4m3fn) quantization.
    Packs BLOCK_M rows per CTA for coalesced 128-bit vector loads, coalesced FP8/scale stores,
    and high SM warp occupancy. 100% CUDA-Graph safe.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m64 = offs_m.to(tl.int64)
    ptrs_x = X_ptr + offs_m64[:, None] * stride_xm + offs_k[None, :]
    ptrs_q = Q_ptr + offs_m64[:, None] * stride_qm + offs_k[None, :]

    if EVEN_M:
        if EVEN_K:
            x = tl.load(ptrs_x).to(tl.float32)
        else:
            x = tl.load(ptrs_x, mask=(offs_k < K)[None, :], other=0.0).to(tl.float32)
    else:
        mask_m = (offs_m < M)[:, None]
        if EVEN_K:
            x = tl.load(ptrs_x, mask=mask_m, other=0.0).to(tl.float32)
        else:
            x = tl.load(ptrs_x, mask=mask_m & (offs_k < K)[None, :], other=0.0).to(tl.float32)

    row_max = tl.max(tl.abs(x), axis=1)
    scale = tl.maximum(row_max, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    q = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    if EVEN_M:
        tl.store(S_ptr + offs_m, scale)
        if EVEN_K:
            tl.store(ptrs_q, q)
        else:
            tl.store(ptrs_q, q, mask=(offs_k < K)[None, :])
    else:
        mask_m1 = offs_m < M
        mask_m = mask_m1[:, None]
        tl.store(S_ptr + offs_m, scale, mask=mask_m1)
        if EVEN_K:
            tl.store(ptrs_q, q, mask=mask_m)
        else:
            tl.store(ptrs_q, q, mask=mask_m & (offs_k < K)[None, :])


@triton.jit
def _rowwise_fp8_quant_split3_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    stride_xm,
    stride_qm,
    K: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """
    Single-pass 3-tile split kernel for K in (2*TILE_K, 3*TILE_K] (e.g. K=1536 with TILE_K=512).
    Eliminates the 25% masked-lane waste of next_power_of_2(K)=2048, issues all 3 128-bit loads
    back-to-back for high memory-level parallelism, and performs a single cross-warp reduction
    with zero second memory pass. 100% CUDA-Graph safe.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    rk = tl.arange(0, TILE_K)

    offs_k0 = rk
    offs_k1 = TILE_K + rk
    offs_k2 = 2 * TILE_K + rk

    row_x = X_ptr + offs_m64[:, None] * stride_xm
    row_q = Q_ptr + offs_m64[:, None] * stride_qm

    # Issue all 3 tile loads back-to-back to maximize in-flight HBM requests per warp
    if EVEN_M:
        r0 = tl.load(row_x + offs_k0[None, :])
        r1 = tl.load(row_x + offs_k1[None, :])
        if EVEN_K:
            r2 = tl.load(row_x + offs_k2[None, :])
        else:
            r2 = tl.load(row_x + offs_k2[None, :], mask=(offs_k2 < K)[None, :], other=0.0)
    else:
        mask_m = (offs_m < M)[:, None]
        r0 = tl.load(row_x + offs_k0[None, :], mask=mask_m, other=0.0)
        r1 = tl.load(row_x + offs_k1[None, :], mask=mask_m, other=0.0)
        if EVEN_K:
            r2 = tl.load(row_x + offs_k2[None, :], mask=mask_m, other=0.0)
        else:
            r2 = tl.load(row_x + offs_k2[None, :], mask=mask_m & (offs_k2 < K)[None, :], other=0.0)

    x0 = r0.to(tl.float32)
    x1 = r1.to(tl.float32)
    x2 = r2.to(tl.float32)

    abs_max = tl.maximum(tl.abs(x0), tl.maximum(tl.abs(x1), tl.abs(x2)))
    row_max = tl.max(abs_max, axis=1)
    scale = tl.maximum(row_max, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    inv_s = inv_scale[:, None]

    if EVEN_M:
        tl.store(S_ptr + offs_m, scale)
        q0 = tl.clamp(x0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs_k0[None, :], q0)
        q1 = tl.clamp(x1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs_k1[None, :], q1)
        q2 = tl.clamp(x2 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        if EVEN_K:
            tl.store(row_q + offs_k2[None, :], q2)
        else:
            tl.store(row_q + offs_k2[None, :], q2, mask=(offs_k2 < K)[None, :])
    else:
        mask_m1 = offs_m < M
        mask_m = mask_m1[:, None]
        tl.store(S_ptr + offs_m, scale, mask=mask_m1)
        q0 = tl.clamp(x0 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs_k0[None, :], q0, mask=mask_m)
        q1 = tl.clamp(x1 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(row_q + offs_k1[None, :], q1, mask=mask_m)
        q2 = tl.clamp(x2 * inv_s, -448.0, 448.0).to(tl.float8e4nv)
        if EVEN_K:
            tl.store(row_q + offs_k2[None, :], q2, mask=mask_m)
        else:
            tl.store(row_q + offs_k2[None, :], q2, mask=mask_m & (offs_k2 < K)[None, :])


@triton.jit
def _rowwise_fp8_quant_tiled_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    M,
    stride_xm,
    stride_qm,
    K: tl.constexpr,
    K_FULL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    HAS_TAIL: tl.constexpr,
):
    """
    Tiled 2-pass L1/L2-cached row-wise FP8 quantization for wide K > 2048 (e.g. FFN K=8960).
    Accumulates per-element absmax in registers across all tiles so only ONE cross-warp
    reduction barrier is executed per CTA, separates unmasked full tiles from the single
    tail tile for unpredicated 128-bit vector loads/stores, and packs BLOCK_M rows per CTA.
    """
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    rk = tl.arange(0, BLOCK_K)
    base_x = X_ptr + offs_m64[:, None] * stride_xm + rk[None, :]
    base_q = Q_ptr + offs_m64[:, None] * stride_qm + rk[None, :]

    if not EVEN_M:
        mask_m1 = offs_m < M
        mask_m = mask_m1[:, None]

    # Pass 1: register-accumulated absmax across K tiles (retain X in L1/L2 for Pass 2)
    abs_max = tl.zeros([BLOCK_M, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K_FULL, BLOCK_K):
        if EVEN_M:
            x = tl.load(base_x + k0, eviction_policy="evict_last").to(tl.float32)
        else:
            x = tl.load(base_x + k0, mask=mask_m, other=0.0, eviction_policy="evict_last").to(tl.float32)
        abs_max = tl.maximum(abs_max, tl.abs(x))

    if HAS_TAIL:
        mask_k = (K_FULL + rk) < K
        if EVEN_M:
            x = tl.load(base_x + K_FULL, mask=mask_k[None, :], other=0.0, eviction_policy="evict_last").to(tl.float32)
        else:
            x = tl.load(base_x + K_FULL, mask=mask_m & mask_k[None, :], other=0.0, eviction_policy="evict_last").to(tl.float32)
        abs_max = tl.maximum(abs_max, tl.abs(x))

    # Single cross-warp reduction across the entire row
    row_max = tl.max(abs_max, axis=1)
    scale = tl.maximum(row_max, 1e-12) / 448.0
    inv_scale = 1.0 / scale
    inv_s = inv_scale[:, None]

    if EVEN_M:
        tl.store(S_ptr + offs_m, scale)
    else:
        tl.store(S_ptr + offs_m, scale, mask=mask_m1)

    # Pass 2: quantize from L1/L2 cache & write coalesced FP8 outputs
    for k0 in range(0, K_FULL, BLOCK_K):
        if EVEN_M:
            x = tl.load(base_x + k0).to(tl.float32)
            q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(base_q + k0, q)
        else:
            x = tl.load(base_x + k0, mask=mask_m, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(base_q + k0, q, mask=mask_m)

    if HAS_TAIL:
        mask_k = (K_FULL + rk) < K
        if EVEN_M:
            x = tl.load(base_x + K_FULL, mask=mask_k[None, :], other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(base_q + K_FULL, q, mask=mask_k[None, :])
        else:
            mask_tail = mask_m & mask_k[None, :]
            x = tl.load(base_x + K_FULL, mask=mask_tail, other=0.0).to(tl.float32)
            q = tl.clamp(x * inv_s, -448.0, 448.0).to(tl.float8e4nv)
            tl.store(base_q + K_FULL, q, mask=mask_tail)


def triton_rowwise_fp8_quant(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize 2D tensor `x2d` [M, K] (BF16/FP16/FP32) into:
      - `q_fp8`:  [M, K] torch.float8_e4m3fn (row-major contiguous)
      - `scales`: [M, 1] torch.float32 (per-row dequant scale)
    Handles non-contiguous row strides seamlessly via stride_xm (zero extra .contiguous() copy).
    100% CUDA-Graph safe (static shapes, deterministic dispatch, zero CPU syncs).
    """
    assert x2d.ndim == 2, f"Expected 2D tensor, got {x2d.shape}"
    M, K = x2d.shape
    if x2d.stride(1) != 1:
        x2d = x2d.contiguous()

    q_fp8 = torch.empty((M, K), device=x2d.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((M, 1), device=x2d.device, dtype=torch.float32)
    if M == 0:
        return q_fp8, scales
    if K == 0:
        scales.fill_(1e-12 / FP8_E4M3_MAX)
        return q_fp8, scales

    sx = x2d.stride(0)
    sq = q_fp8.stride(0)

    if K <= 512:
        block_k = 16 if K <= 16 else triton.next_power_of_2(K)
        block_m = 8 if K <= 128 else 4
        _rowwise_fp8_quant_single_pass_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, BLOCK_M=block_m, BLOCK_K=block_k,
            EVEN_M=(M % block_m == 0), EVEN_K=(K == block_k),
            num_warps=4, num_stages=2,
        )
    elif K <= 768:
        block_m = 4
        _rowwise_fp8_quant_split3_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, TILE_K=256, BLOCK_M=block_m,
            EVEN_M=(M % block_m == 0), EVEN_K=(K == 768),
            num_warps=4, num_stages=2,
        )
    elif K <= 1024:
        block_m = 2
        _rowwise_fp8_quant_single_pass_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, BLOCK_M=block_m, BLOCK_K=1024,
            EVEN_M=(M % block_m == 0), EVEN_K=(K == 1024),
            num_warps=4, num_stages=2,
        )
    elif K <= 1536:
        block_m = 2
        _rowwise_fp8_quant_split3_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, TILE_K=512, BLOCK_M=block_m,
            EVEN_M=(M % block_m == 0), EVEN_K=(K == 1536),
            num_warps=4, num_stages=2,
        )
    elif K <= 2048:
        block_m = 2
        _rowwise_fp8_quant_single_pass_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, BLOCK_M=block_m, BLOCK_K=2048,
            EVEN_M=(M % block_m == 0), EVEN_K=(K == 2048),
            num_warps=8, num_stages=2,
        )
    else:
        if K % 2048 == 0:
            block_m, block_k, num_warps = 2, 2048, 8
        else:
            block_m, block_k, num_warps = 2, 1024, 4
        k_full = (K // block_k) * block_k
        _rowwise_fp8_quant_tiled_kernel[((M + block_m - 1) // block_m,)](
            x2d, q_fp8, scales, M, sx, sq,
            K=K, K_FULL=k_full, BLOCK_M=block_m, BLOCK_K=block_k,
            EVEN_M=(M % block_m == 0), HAS_TAIL=(k_full < K),
            num_warps=num_warps, num_stages=2,
        )

    return q_fp8, scales
