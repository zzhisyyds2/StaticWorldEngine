import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rmsnorm_3d_rope_kernel(
    X_ptr, W_ptr,
    COS_T_ptr, SIN_T_ptr,
    COS_HW_ptr, SIN_HW_ptr,
    START_FRAME_ptr,
    OUT_ptr,
    stride_xb, stride_xl,
    stride_ob, stride_ol,
    eps,
    N_TOKENS: tl.constexpr,
    FRAME_SEQLEN: tl.constexpr,
    DIM: tl.constexpr,         # 1536
    NUM_HEADS: tl.constexpr,   # 12
    HEAD_DIM: tl.constexpr,    # 128
    T_PAIRS: tl.constexpr,     # 22
    HW_PAIRS: tl.constexpr,    # 42
    BLOCK_DIM: tl.constexpr,   # 2048 (next power of 2 >= 1536)
):
    """
    Fused WanRMSNorm (over full DIM=1536) + Causal 3D RoPE (per head D=128) in a single SRAM pass.
    Eliminates:
      - Intermediate global memory write/read between WanRMSNorm and causal_rope_apply
      - FP64 complex128 arithmetic on consumer/inference GPUs
      - CPU .tolist() / .item() syncs (reads start_frame directly from GPU pointer!)
    Grid: (B * N_TOKENS,) -> 1 program per token across all 12 heads.
    """
    pid = tl.program_id(0)
    b = pid // N_TOKENS
    tok = pid % N_TOKENS
    f_local = tok // FRAME_SEQLEN
    hw = tok % FRAME_SEQLEN

    # 1. Load full token [1536] & compute RMSNorm over DIM=1536 in FP32
    offs = tl.arange(0, BLOCK_DIM)
    mask = offs < DIM
    x_row = X_ptr + b * stride_xb + tok * stride_xl
    x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / DIM
    inv_rms = tl.rsqrt(mean_sq + eps)
    x_norm = x * inv_rms * w  # [BLOCK_DIM], valid for < DIM

    # 2. Apply 3D Causal RoPE to adjacent (even, odd) pairs in each head (64 pairs/head)
    # Pair index within head: pair_idx = (offs % HEAD_DIM) // 2 in [0..63]
    in_head = offs % HEAD_DIM
    pair_idx = in_head // 2
    is_odd = (in_head % 2) == 1

    # Load start_frame directly from GPU scalar tensor (zero CPU sync!)
    start_f = tl.load(START_FRAME_ptr)
    t_abs = start_f + f_local

    # Select temporal cos/sin for pair_idx < T_PAIRS (22), spatial cos/sin for pair_idx >= T_PAIRS (22..63)
    is_t = pair_idx < T_PAIRS
    c_t = tl.load(COS_T_ptr + t_abs * T_PAIRS + pair_idx, mask=mask & is_t, other=1.0)
    s_t = tl.load(SIN_T_ptr + t_abs * T_PAIRS + pair_idx, mask=mask & is_t, other=0.0)
    hw_p = tl.where(is_t, 0, pair_idx - T_PAIRS)
    c_hw = tl.load(COS_HW_ptr + hw * HW_PAIRS + hw_p, mask=mask & (~is_t), other=1.0)
    s_hw = tl.load(SIN_HW_ptr + hw * HW_PAIRS + hw_p, mask=mask & (~is_t), other=0.0)

    c = tl.where(is_t, c_t, c_hw)
    s = tl.where(is_t, s_t, s_hw)

    # Partner element index: even <-> odd (xor 1)
    partner_offs = offs ^ 1
    x_partner = tl.load(x_row + partner_offs, mask=mask, other=0.0).to(tl.float32)
    w_partner = tl.load(W_ptr + partner_offs, mask=mask, other=0.0).to(tl.float32)
    x_norm_partner = x_partner * inv_rms * w_partner

    # Complex rotation:
    # even (real): xr * c - xi * s
    # odd  (imag): xi * c + xr * s = x_norm * c + x_norm_partner * s
    out = tl.where(is_odd, x_norm * c + x_norm_partner * s, x_norm * c - x_norm_partner * s)

    out_row = OUT_ptr + b * stride_ob + tok * stride_ol
    tl.store(out_row + offs, out.to(OUT_ptr.dtype.element_ty), mask=mask)


def fused_qknorm_3d_rope(
    q_lin: torch.Tensor,
    k_lin: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    eps: float,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_hw: torch.Tensor,
    sin_hw: torch.Tensor,
    start_frame_gpu: torch.Tensor,
    num_frames: int = 3,
    frame_seqlen: int = 880,
    num_heads: int = 12,
    head_dim: int = 128,
):
    """Launch fused Triton RMSNorm + 3D Causal RoPE for Q and K."""
    B, L, D = q_lin.shape
    q_c = q_lin if q_lin.stride(-1) == 1 else q_lin.contiguous()
    k_c = k_lin if k_lin.stride(-1) == 1 else k_lin.contiguous()
    q_out = torch.empty((B, L, D), device=q_c.device, dtype=q_c.dtype)
    k_out = torch.empty((B, L, D), device=k_c.device, dtype=k_c.dtype)

    t_pairs = cos_t.shape[1]
    hw_pairs = cos_hw.shape[1]
    block_dim = triton.next_power_of_2(D)
    grid = (B * L,)

    _fused_rmsnorm_3d_rope_kernel[grid](
        q_c, w_q, cos_t, sin_t, cos_hw, sin_hw, start_frame_gpu, q_out,
        q_c.stride(0), q_c.stride(1), q_out.stride(0), q_out.stride(1),
        eps,
        N_TOKENS=L, FRAME_SEQLEN=frame_seqlen, DIM=D,
        NUM_HEADS=num_heads, HEAD_DIM=head_dim,
        T_PAIRS=t_pairs, HW_PAIRS=hw_pairs, BLOCK_DIM=block_dim,
        num_warps=8,
    )
    _fused_rmsnorm_3d_rope_kernel[grid](
        k_c, w_k, cos_t, sin_t, cos_hw, sin_hw, start_frame_gpu, k_out,
        k_c.stride(0), k_c.stride(1), k_out.stride(0), k_out.stride(1),
        eps,
        N_TOKENS=L, FRAME_SEQLEN=frame_seqlen, DIM=D,
        NUM_HEADS=num_heads, HEAD_DIM=head_dim,
        T_PAIRS=t_pairs, HW_PAIRS=hw_pairs, BLOCK_DIM=block_dim,
        num_warps=8,
    )
    return q_out.view(B, L, num_heads, head_dim), k_out.view(B, L, num_heads, head_dim)
