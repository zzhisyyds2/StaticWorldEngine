"""
Standalone CUDA unit tests and microbenchmarks for StaticWorldEngine Phase 2/3 operators:
  (a) Triton fused_qknorm_3d_rope vs PyTorch Reference (WanRMSNorm + FP64 causal_rope_apply)
  (b) StaticRingKVState 2-slot circular write equivalence vs reference shifting KV cache (6 chunks)
  (c) FP8DynamicLinear (sm_89+) / INT8WeightOnlyLinear (sm_80) vs nn.Linear(1536, 8960)

Usage:
    python -m StaticWorldEngine.kernels.test_triton_ops
"""

import argparse
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

from StaticWorldEngine.core.ring_kv_state import StaticRingKVState
from StaticWorldEngine.core.static_wan_model import _apply_3d_rope_fp32, _apply_action_rope_fp32
from StaticWorldEngine.kernels.triton_qknorm_rope import fused_qknorm_3d_rope
from StaticWorldEngine.quant.quantizer import FP8DynamicLinear, INT8WeightOnlyLinear


# ---------------------------------------------------------------------------
# Helpers: Reference implementations & CUDA event benchmarking
# ---------------------------------------------------------------------------

def _cuda_benchmark(fn, warmup: int = 30, iters: int = 200) -> float:
    """Measure average CUDA kernel latency in milliseconds using CUDA Events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        fn()
    end_ev.record()
    torch.cuda.synchronize()
    return start_ev.elapsed_time(end_ev) / iters


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(
        a.detach().float().reshape(1, -1),
        b.detach().float().reshape(1, -1),
    ).item()


def _module_bytes(mod: nn.Module) -> int:
    total = 0
    for p in mod.parameters():
        total += p.numel() * p.element_size()
    for b in mod.buffers():
        total += b.numel() * b.element_size()
    return total


class ReferenceWanRMSNorm(nn.Module):
    """Exact reference WanRMSNorm from Matrix-Game 2.0 / Wan2.1."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


def _build_wan_freqs(max_seq_len: int = 1024, head_dim: int = 128, theta: float = 10000.0) -> torch.Tensor:
    """
    Build Wan2.1 / Matrix-Game 2.0 complex128 3D RoPE frequency table [1024, 64]
    split across (t=44, h=42, w=42) -> (22, 21, 21) complex pairs.
    """
    def _rope_params(max_pos: int, dim: int) -> torch.Tensor:
        assert dim % 2 == 0
        freqs = torch.outer(
            torch.arange(max_pos, dtype=torch.float64),
            1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float64) / dim),
        )
        return torch.polar(torch.ones_like(freqs), freqs)

    d = head_dim
    freqs = torch.cat(
        [
            _rope_params(max_seq_len, d - 4 * (d // 6)),  # 44 -> 22 pairs (t)
            _rope_params(max_seq_len, 2 * (d // 6)),      # 42 -> 21 pairs (h)
            _rope_params(max_seq_len, 2 * (d // 6)),      # 42 -> 21 pairs (w)
        ],
        dim=1,
    )
    return freqs  # [1024, 64] complex128


def _reference_causal_rope_apply(
    x: torch.Tensor,
    grid_sizes: torch.Tensor,
    freqs: torch.Tensor,
    start_frame: int = 0,
) -> torch.Tensor:
    """
    Reference Matrix-Game 2.0 FP64 complex128 causal_rope_apply.
    x: [B, L, N, D]
    grid_sizes: [B, 3] containing (F, H, W)
    freqs: [1024, D//2] complex128
    """
    n, c = x.size(2), x.size(3) // 2
    freqs_t, freqs_h, freqs_w = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    outputs = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )
        freqs_i = torch.cat(
            [
                freqs_t[start_frame : start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
                freqs_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
                freqs_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(seq_len, 1, -1)

        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        outputs.append(x_i.to(x.dtype))
    return torch.stack(outputs, dim=0)


def _split_freqs_to_fp32_tables(freqs: torch.Tensor, grid_h: int, grid_w: int, device: torch.device):
    """Extract GPU FP32 cos/sin tables matching StaticCausalWanEngine.__init__."""
    c = freqs.shape[1]
    ft, fh, fw = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    cos_t = ft.real.float().contiguous().to(device)
    sin_t = ft.imag.float().contiguous().to(device)
    f_hw = torch.cat(
        [
            fh[:grid_h].view(grid_h, 1, -1).expand(grid_h, grid_w, -1),
            fw[:grid_w].view(1, grid_w, -1).expand(grid_h, grid_w, -1),
        ],
        dim=-1,
    ).reshape(grid_h * grid_w, -1)
    cos_hw = f_hw.real.float().contiguous().to(device)
    sin_hw = f_hw.imag.float().contiguous().to(device)
    return cos_t, sin_t, cos_hw, sin_hw


# ---------------------------------------------------------------------------
# Test (a): Fused Triton QKNorm + 3D Causal RoPE
# ---------------------------------------------------------------------------

def test_fused_qknorm_3d_rope(warmup: int = 30, iters: int = 200) -> dict:
    print("=" * 78)
    print("[Test A] Triton fused_qknorm_3d_rope vs PyTorch (WanRMSNorm + causal_rope_apply)")
    print("=" * 78)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, F_blk, H_grid, W_grid = 1, 3, 22, 40
    S = H_grid * W_grid          # 880
    L = F_blk * S                # 2640
    num_heads, head_dim = 12, 128
    dim = num_heads * head_dim   # 1536
    eps = 1e-6

    q_lin = torch.randn(B, L, dim, device=device, dtype=dtype)
    k_lin = torch.randn(B, L, dim, device=device, dtype=dtype)

    norm_q = ReferenceWanRMSNorm(dim, eps=eps).to(device=device, dtype=dtype)
    norm_k = ReferenceWanRMSNorm(dim, eps=eps).to(device=device, dtype=dtype)
    with torch.no_grad():
        norm_q.weight.copy_(torch.randn(dim, device=device, dtype=dtype) * 0.25 + 1.0)
        norm_k.weight.copy_(torch.randn(dim, device=device, dtype=dtype) * 0.25 + 1.0)

    freqs = _build_wan_freqs(1024, head_dim).to(device)
    cos_t, sin_t, cos_hw, sin_hw = _split_freqs_to_fp32_tables(freqs, H_grid, W_grid, device)
    grid_sizes = torch.tensor([[F_blk, H_grid, W_grid]], device=device, dtype=torch.long)
    start_frame_gpu = torch.zeros((1,), device=device, dtype=torch.long)

    worst_max_diff = 0.0
    worst_cos = 1.0

    with torch.no_grad():
        for start_f in (0, 3, 15, 42):
            start_frame_gpu.fill_(start_f)

            # Reference PyTorch: WanRMSNorm + FP64 complex128 causal_rope_apply
            q_ref = _reference_causal_rope_apply(
                norm_q(q_lin).view(B, L, num_heads, head_dim), grid_sizes, freqs, start_frame=start_f
            )
            k_ref = _reference_causal_rope_apply(
                norm_k(k_lin).view(B, L, num_heads, head_dim), grid_sizes, freqs, start_frame=start_f
            )

            # Triton fused kernel
            q_tri, k_tri = fused_qknorm_3d_rope(
                q_lin, k_lin, norm_q.weight, norm_k.weight, eps,
                cos_t, sin_t, cos_hw, sin_hw, start_frame_gpu,
                num_frames=F_blk, frame_seqlen=S, num_heads=num_heads, head_dim=head_dim,
            )

            q_diff = (q_tri.float() - q_ref.float()).abs().max().item()
            k_diff = (k_tri.float() - k_ref.float()).abs().max().item()
            q_cos = _cosine_sim(q_tri, q_ref)
            k_cos = _cosine_sim(k_tri, k_ref)

            worst_max_diff = max(worst_max_diff, q_diff, k_diff)
            worst_cos = min(worst_cos, q_cos, k_cos)
            print(
                f"  start_frame={start_f:2d} | "
                f"Q max_diff={q_diff:.5f}, cos={q_cos:.6f} | "
                f"K max_diff={k_diff:.5f}, cos={k_cos:.6f}"
            )

    assert worst_cos > 0.999, f"fused_qknorm_3d_rope cosine similarity {worst_cos:.6f} <= 0.999"

    # Microbenchmark (steady-state start_frame=15)
    start_frame_gpu.fill_(15)

    def _run_ref():
        q_n = norm_q(q_lin).view(B, L, num_heads, head_dim)
        k_n = norm_k(k_lin).view(B, L, num_heads, head_dim)
        _ = _reference_causal_rope_apply(q_n, grid_sizes, freqs, start_frame=15)
        _ = _reference_causal_rope_apply(k_n, grid_sizes, freqs, start_frame=15)

    def _run_triton():
        _ = fused_qknorm_3d_rope(
            q_lin, k_lin, norm_q.weight, norm_k.weight, eps,
            cos_t, sin_t, cos_hw, sin_hw, start_frame_gpu,
            num_frames=F_blk, frame_seqlen=S, num_heads=num_heads, head_dim=head_dim,
        )

    with torch.no_grad():
        ref_ms = _cuda_benchmark(_run_ref, warmup=warmup, iters=iters)
        tri_ms = _cuda_benchmark(_run_triton, warmup=warmup, iters=iters)
    speedup = ref_ms / max(tri_ms, 1e-6)

    print(
        f"  --> PASS | worst_max_diff={worst_max_diff:.5f} | worst_cos={worst_cos:.6f} | "
        f"PyTorch={ref_ms:.3f} ms vs Triton={tri_ms:.3f} ms | Speedup={speedup:.2f}x\n"
    )
    return {
        "name": "Triton Fused QKNorm+3DRoPE",
        "pass": True,
        "max_diff": worst_max_diff,
        "cos_sim": worst_cos,
        "ref_ms": ref_ms,
        "opt_ms": tri_ms,
        "speedup": speedup,
    }


# ---------------------------------------------------------------------------
# Test (b): StaticRingKVState 2-Slot Circular Write Equivalence (6 Chunks)
# ---------------------------------------------------------------------------

def test_static_ring_kv_state(warmup: int = 10, iters: int = 50) -> dict:
    print("=" * 78)
    print("[Test B] StaticRingKVState 2-Slot Ring vs Reference Shifting KV Cache (6 Chunks)")
    print("=" * 78)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, F_blk, H_grid, W_grid = 1, 3, 22, 40
    S = H_grid * W_grid         # 880
    L = F_blk * S               # 2640
    num_chunks = 6
    num_heads, head_dim = 12, 128
    act_heads, act_dim = 16, 64

    freqs = _build_wan_freqs(1024, head_dim).to(device)
    cos_t, sin_t, cos_hw, sin_hw = _split_freqs_to_fp32_tables(freqs, H_grid, W_grid, device)

    # 1D temporal RoPE tables for ActionModule
    pos = torch.arange(1024, device=device, dtype=torch.float32)
    inv_f = 1.0 / (256.0 ** (torch.arange(0, act_dim, 2, device=device, dtype=torch.float32) / act_dim))
    ang = torch.outer(pos, inv_f).repeat_interleave(2, dim=-1)  # [1024, 64]
    act_cos = torch.cos(ang).contiguous()
    act_sin = torch.sin(ang).contiguous()

    # Pre-generate 6 chunks of deterministic synthetic Q/K/V inputs
    chunks = []
    for _ in range(num_chunks):
        chunks.append(
            {
                "vq": torch.randn(B, L, num_heads, head_dim, device=device, dtype=dtype),
                "vk": torch.randn(B, L, num_heads, head_dim, device=device, dtype=dtype),
                "vv": torch.randn(B, L, num_heads, head_dim, device=device, dtype=dtype),
                "mq": torch.randn(B * S, F_blk, act_heads, act_dim, device=device, dtype=dtype),
                "mk": torch.randn(B * S, F_blk, act_heads, act_dim, device=device, dtype=dtype),
                "mv": torch.randn(B * S, F_blk, act_heads, act_dim, device=device, dtype=dtype),
                "kq": torch.randn(B * S, F_blk, act_heads, act_dim, device=device, dtype=dtype),
                "kk": torch.randn(B, F_blk, act_heads, act_dim, device=device, dtype=dtype),
                "kv": torch.randn(B, F_blk, act_heads, act_dim, device=device, dtype=dtype),
            }
        )

    state = StaticRingKVState(
        num_layers=1,
        action_layers={0},
        batch_size=B,
        frame_seqlen=S,
        num_frame_per_block=F_blk,
        local_attn_size=2 * F_blk,
        num_heads=num_heads,
        head_dim=head_dim,
        action_heads=act_heads,
        action_head_dim=act_dim,
        dtype=dtype,
        device=device,
    )

    # Reference shifting KV buffers (chronological sliding window via .clone())
    ref_vis_k = torch.zeros(B, 2 * L, num_heads, head_dim, device=device, dtype=dtype)
    ref_vis_v = torch.zeros(B, 2 * L, num_heads, head_dim, device=device, dtype=dtype)
    ref_mouse_k = torch.zeros(B * S, 2 * F_blk, act_heads, act_dim, device=device, dtype=dtype)
    ref_mouse_v = torch.zeros(B * S, 2 * F_blk, act_heads, act_dim, device=device, dtype=dtype)
    ref_key_k = torch.zeros(B, 2 * F_blk, act_heads, act_dim, device=device, dtype=dtype)
    ref_key_v = torch.zeros(B, 2 * F_blk, act_heads, act_dim, device=device, dtype=dtype)

    worst_max_diff = 0.0
    worst_cos = 1.0

    with torch.no_grad():
        state.reset()
        for ci, c in enumerate(chunks):
            state.set_chunk(ci)
            use_mask = (ci == 0)

            frame_offsets = torch.arange(F_blk, device=device, dtype=torch.long)
            # Apply 3D RoPE to visual Q/K and 1D RoPE to action Q/K BEFORE cache write
            rq = _apply_3d_rope_fp32(c["vq"], cos_t, sin_t, cos_hw, sin_hw, state.start_frame_gpu, frame_offsets, F_blk, S)
            rk = _apply_3d_rope_fp32(c["vk"], cos_t, sin_t, cos_hw, sin_hw, state.start_frame_gpu, frame_offsets, F_blk, S)
            rmq, rmk = _apply_action_rope_fp32(c["mq"], c["mk"], act_cos, act_sin, state.start_frame_gpu, frame_offsets, F_blk)
            rkq, rkk = _apply_action_rope_fp32(c["kq"], c["kk"], act_cos, act_sin, state.start_frame_gpu, frame_offsets, F_blk)

            # --- 1) StaticRingKVState path (in-place index_copy_, zero .clone(), zero 880x repeat) ---
            state.vis_k[0].index_copy_(1, state.vis_write_idx, rk)
            state.vis_v[0].index_copy_(1, state.vis_write_idx, c["vv"])
            ring_vis_out = F.scaled_dot_product_attention(
                rq.transpose(1, 2),
                state.vis_k[0].transpose(1, 2),
                state.vis_v[0].transpose(1, 2),
                attn_mask=state.vis_attn_mask if use_mask else None,
            ).transpose(1, 2)

            state.mouse_k[0].index_copy_(1, state.act_write_idx, rmk)
            state.mouse_v[0].index_copy_(1, state.act_write_idx, c["mv"])
            ring_mouse_out = F.scaled_dot_product_attention(
                rmq.transpose(1, 2),
                state.mouse_k[0].transpose(1, 2),
                state.mouse_v[0].transpose(1, 2),
                attn_mask=state.act_attn_mask if use_mask else None,
            ).transpose(1, 2)

            state.key_k[0].index_copy_(1, state.act_write_idx, rkk)
            state.key_v[0].index_copy_(1, state.act_write_idx, c["kv"])
            q_flat = rkq.reshape(B, S * F_blk, act_heads, act_dim).transpose(1, 2)
            ring_key_out = F.scaled_dot_product_attention(
                q_flat,
                state.key_k[0].transpose(1, 2),
                state.key_v[0].transpose(1, 2),
                attn_mask=state.act_attn_mask if use_mask else None,
            ).transpose(1, 2).reshape(B * S, F_blk, act_heads, act_dim)

            # --- 2) Reference shifting KV cache path ---
            if ci == 0:
                ref_vis_k[:, :L] = rk
                ref_vis_v[:, :L] = c["vv"]
                ref_mouse_k[:, :F_blk] = rmk
                ref_mouse_v[:, :F_blk] = c["mv"]
                ref_key_k[:, :F_blk] = rkk
                ref_key_v[:, :F_blk] = c["kv"]
                valid_v, valid_a = L, F_blk
            elif ci == 1:
                ref_vis_k[:, L:] = rk
                ref_vis_v[:, L:] = c["vv"]
                ref_mouse_k[:, F_blk:] = rmk
                ref_mouse_v[:, F_blk:] = c["mv"]
                ref_key_k[:, F_blk:] = rkk
                ref_key_v[:, F_blk:] = c["kv"]
                valid_v, valid_a = 2 * L, 2 * F_blk
            else:
                # Shift left via .clone() (original causal_model.py eviction)
                ref_vis_k[:, :L] = ref_vis_k[:, L:].clone()
                ref_vis_v[:, :L] = ref_vis_v[:, L:].clone()
                ref_vis_k[:, L:] = rk
                ref_vis_v[:, L:] = c["vv"]

                ref_mouse_k[:, :F_blk] = ref_mouse_k[:, F_blk:].clone()
                ref_mouse_v[:, :F_blk] = ref_mouse_v[:, F_blk:].clone()
                ref_mouse_k[:, F_blk:] = rmk
                ref_mouse_v[:, F_blk:] = c["mv"]

                ref_key_k[:, :F_blk] = ref_key_k[:, F_blk:].clone()
                ref_key_v[:, :F_blk] = ref_key_v[:, F_blk:].clone()
                ref_key_k[:, F_blk:] = rkk
                ref_key_v[:, F_blk:] = c["kv"]
                valid_v, valid_a = 2 * L, 2 * F_blk

            ref_vis_out = F.scaled_dot_product_attention(
                rq.transpose(1, 2),
                ref_vis_k[:, :valid_v].transpose(1, 2),
                ref_vis_v[:, :valid_v].transpose(1, 2),
            ).transpose(1, 2)

            ref_mouse_out = F.scaled_dot_product_attention(
                rmq.transpose(1, 2),
                ref_mouse_k[:, :valid_a].transpose(1, 2),
                ref_mouse_v[:, :valid_a].transpose(1, 2),
            ).transpose(1, 2)

            # Original keyboard attention repeats K/V 880x along batch dim
            ref_key_out = F.scaled_dot_product_attention(
                rkq.transpose(1, 2),
                ref_key_k[:, :valid_a].repeat(S, 1, 1, 1).transpose(1, 2),
                ref_key_v[:, :valid_a].repeat(S, 1, 1, 1).transpose(1, 2),
            ).transpose(1, 2)

            v_diff = (ring_vis_out.float() - ref_vis_out.float()).abs().max().item()
            m_diff = (ring_mouse_out.float() - ref_mouse_out.float()).abs().max().item()
            k_diff = (ring_key_out.float() - ref_key_out.float()).abs().max().item()
            v_cos = _cosine_sim(ring_vis_out, ref_vis_out)
            m_cos = _cosine_sim(ring_mouse_out, ref_mouse_out)
            k_cos = _cosine_sim(ring_key_out, ref_key_out)

            worst_max_diff = max(worst_max_diff, v_diff, m_diff, k_diff)
            worst_cos = min(worst_cos, v_cos, m_cos, k_cos)
            slot = ci & 1
            print(
                f"  chunk={ci} (slot={slot}) | "
                f"Vis diff={v_diff:.5f} cos={v_cos:.6f} | "
                f"Mouse diff={m_diff:.5f} cos={m_cos:.6f} | "
                f"Key diff={k_diff:.5f} cos={k_cos:.6f}"
            )

    assert worst_cos > 0.9999, f"StaticRingKVState equivalence cosine similarity {worst_cos:.6f} <= 0.9999"

    # Benchmark steady-state 6-chunk KV update + attention (Ring vs Shifting+.clone()+880x repeat)
    def _bench_ref_6chunks():
        for ci, c in enumerate(chunks):
            if ci >= 2:
                ref_vis_k[:, :L] = ref_vis_k[:, L:].clone()
                ref_vis_v[:, :L] = ref_vis_v[:, L:].clone()
                ref_mouse_k[:, :F_blk] = ref_mouse_k[:, F_blk:].clone()
                ref_mouse_v[:, :F_blk] = ref_mouse_v[:, F_blk:].clone()
                ref_key_k[:, :F_blk] = ref_key_k[:, F_blk:].clone()
                ref_key_v[:, :F_blk] = ref_key_v[:, F_blk:].clone()
            ref_vis_k[:, L:] = c["vk"]
            ref_vis_v[:, L:] = c["vv"]
            ref_mouse_k[:, F_blk:] = c["mk"]
            ref_mouse_v[:, F_blk:] = c["mv"]
            ref_key_k[:, F_blk:] = c["kk"]
            ref_key_v[:, F_blk:] = c["kv"]
            _ = F.scaled_dot_product_attention(c["vq"].transpose(1, 2), ref_vis_k.transpose(1, 2), ref_vis_v.transpose(1, 2))
            _ = F.scaled_dot_product_attention(c["mq"].transpose(1, 2), ref_mouse_k.transpose(1, 2), ref_mouse_v.transpose(1, 2))
            _ = F.scaled_dot_product_attention(
                c["kq"].transpose(1, 2),
                ref_key_k.repeat(S, 1, 1, 1).transpose(1, 2),
                ref_key_v.repeat(S, 1, 1, 1).transpose(1, 2),
            )

    def _bench_ring_6chunks():
        for ci, c in enumerate(chunks):
            state.set_chunk(ci)
            use_mask = (ci == 0)
            state.vis_k[0].index_copy_(1, state.vis_write_idx, c["vk"])
            state.vis_v[0].index_copy_(1, state.vis_write_idx, c["vv"])
            state.mouse_k[0].index_copy_(1, state.act_write_idx, c["mk"])
            state.mouse_v[0].index_copy_(1, state.act_write_idx, c["mv"])
            state.key_k[0].index_copy_(1, state.act_write_idx, c["kk"])
            state.key_v[0].index_copy_(1, state.act_write_idx, c["kv"])
            _ = F.scaled_dot_product_attention(
                c["vq"].transpose(1, 2),
                state.vis_k[0].transpose(1, 2),
                state.vis_v[0].transpose(1, 2),
                attn_mask=state.vis_attn_mask if use_mask else None,
            )
            _ = F.scaled_dot_product_attention(
                c["mq"].transpose(1, 2),
                state.mouse_k[0].transpose(1, 2),
                state.mouse_v[0].transpose(1, 2),
                attn_mask=state.act_attn_mask if use_mask else None,
            )
            _ = F.scaled_dot_product_attention(
                c["kq"].reshape(B, S * F_blk, act_heads, act_dim).transpose(1, 2),
                state.key_k[0].transpose(1, 2),
                state.key_v[0].transpose(1, 2),
                attn_mask=state.act_attn_mask if use_mask else None,
            )

    with torch.no_grad():
        ref_ms = _cuda_benchmark(_bench_ref_6chunks, warmup=warmup, iters=iters)
        ring_ms = _cuda_benchmark(_bench_ring_6chunks, warmup=warmup, iters=iters)
    speedup = ref_ms / max(ring_ms, 1e-6)

    print(
        f"  --> PASS | worst_max_diff={worst_max_diff:.5f} | worst_cos={worst_cos:.6f} | "
        f"ShiftRef(6 chunks)={ref_ms:.3f} ms vs RingKV={ring_ms:.3f} ms | Speedup={speedup:.2f}x\n"
    )
    return {
        "name": "StaticRingKVState (6 chunks)",
        "pass": True,
        "max_diff": worst_max_diff,
        "cos_sim": worst_cos,
        "ref_ms": ref_ms,
        "opt_ms": ring_ms,
        "speedup": speedup,
    }


# ---------------------------------------------------------------------------
# Test (c): FP8DynamicLinear (sm_89+) / INT8WeightOnlyLinear (sm_80)
# ---------------------------------------------------------------------------

def test_quantized_linear(warmup: int = 30, iters: int = 200) -> dict:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    major, minor = torch.cuda.get_device_capability(0)
    sm = major * 10 + minor
    use_fp8 = sm >= 89
    q_cls = FP8DynamicLinear if use_fp8 else INT8WeightOnlyLinear
    q_label = f"{q_cls.__name__} (sm_{sm})"

    print("=" * 78)
    print(f"[Test C] {q_label} vs nn.Linear(1536, 8960)")
    print("=" * 78)

    in_features, out_features = 1536, 8960
    B, L = 1, 2640

    ref_linear = nn.Linear(in_features, out_features, bias=True, device=device, dtype=dtype)
    q_linear = q_cls(ref_linear).to(device)
    x = torch.randn(B, L, in_features, device=device, dtype=dtype)

    with torch.no_grad():
        y_ref = ref_linear(x)
        y_q = q_linear(x)

    max_diff = (y_q.float() - y_ref.float()).abs().max().item()
    mean_diff = (y_q.float() - y_ref.float()).abs().mean().item()
    cos_sim = _cosine_sim(y_q, y_ref)

    ref_mb = _module_bytes(ref_linear) / (1024.0 ** 2)
    q_mb = _module_bytes(q_linear) / (1024.0 ** 2)
    vram_ratio = ref_mb / max(q_mb, 1e-6)

    with torch.no_grad():
        ref_ms = _cuda_benchmark(lambda: ref_linear(x), warmup=warmup, iters=iters)
        q_ms = _cuda_benchmark(lambda: q_linear(x), warmup=warmup, iters=iters)
    speedup = ref_ms / max(q_ms, 1e-6)

    print(f"  Accuracy  | max_abs_diff={max_diff:.5f} | mean_abs_diff={mean_diff:.5f} | cos_sim={cos_sim:.6f}")
    print(f"  VRAM      | nn.Linear={ref_mb:.2f} MB vs {q_cls.__name__}={q_mb:.2f} MB ({vram_ratio:.2f}x smaller)")
    print(f"  Latency   | nn.Linear={ref_ms:.3f} ms vs {q_cls.__name__}={q_ms:.3f} ms (Speedup={speedup:.2f}x)")

    assert cos_sim > 0.995, f"{q_label} cosine similarity {cos_sim:.6f} <= 0.995"
    print(f"  --> PASS\n")

    return {
        "name": q_label,
        "pass": True,
        "max_diff": max_diff,
        "cos_sim": cos_sim,
        "ref_ms": ref_ms,
        "opt_ms": q_ms,
        "speedup": speedup,
        "ref_mb": ref_mb,
        "opt_mb": q_mb,
    }


def main():
    parser = argparse.ArgumentParser(description="StaticWorldEngine Triton/RingKV/Quant unit tests & benchmarks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA GPU is required to run test_triton_ops.py.", file=sys.stderr)
        sys.exit(1)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"\n>>> StaticWorldEngine Operator Verification Suite | GPU: {gpu_name} (sm_{major}{minor})\n")

    results = [
        test_fused_qknorm_3d_rope(warmup=args.warmup, iters=args.iters),
        test_static_ring_kv_state(warmup=max(5, args.warmup // 3), iters=max(20, args.iters // 4)),
        test_quantized_linear(warmup=args.warmup, iters=args.iters),
    ]

    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"{'Operator Test':<34} {'Status':<7} {'CosSim':<10} {'Ref(ms)':<9} {'Opt(ms)':<9} {'Speedup':<8}")
    print("-" * 78)
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(
            f"{r['name']:<34} {status:<7} {r['cos_sim']:<10.6f} "
            f"{r['ref_ms']:<9.3f} {r['opt_ms']:<9.3f} {r['speedup']:<7.2f}x"
        )
    print("=" * 78)


if __name__ == "__main__":
    main()
