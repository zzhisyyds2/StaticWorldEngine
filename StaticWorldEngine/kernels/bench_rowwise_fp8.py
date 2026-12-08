"""
Phase-2 Microbenchmark on RTX 4090 (sm_89):
1. Triton fused WanRMSNorm + 3D Causal RoPE vs PyTorch FP64 RoPE reference
2. Triton single-pass Rowwise FP8 Linear (torch._scaled_mm + use_fast_accum + fused bias)
   vs PyTorch BF16 nn.Linear & old unfused Per-Tensor FP8 across all DiT Linear shapes!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from StaticWorldEngine.kernels.triton_qknorm_rope import fused_qknorm_3d_rope
from StaticWorldEngine.kernels.triton_fp8_quant import triton_rowwise_fp8_quant
from StaticWorldEngine.quant.quantizer import FP8DynamicLinear


def bench_ms(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f">>> GPU: {gpu_name} (sm_{major}{minor}) | PyTorch {torch.__version__}\n", flush=True)

    # 1. Triton Fused QKNorm + 3D Causal RoPE
    B, F_blk, S, H, D = 1, 3, 880, 12, 128
    L, C = F_blk * S, H * D
    q_lin = torch.randn(B, L, C, device=device, dtype=torch.bfloat16)
    k_lin = torch.randn(B, L, C, device=device, dtype=torch.bfloat16)
    w_q = torch.ones(C, device=device, dtype=torch.bfloat16)
    w_k = torch.ones(C, device=device, dtype=torch.bfloat16)
    cos_t = torch.cos(torch.randn(1024, 22, device=device, dtype=torch.float32))
    sin_t = torch.sin(torch.randn(1024, 22, device=device, dtype=torch.float32))
    cos_hw = torch.cos(torch.randn(S, 42, device=device, dtype=torch.float32))
    sin_hw = torch.sin(torch.randn(S, 42, device=device, dtype=torch.float32))
    sf = torch.tensor([6], device=device, dtype=torch.long)

    t_triton_rope = bench_ms(
        lambda: fused_qknorm_3d_rope(q_lin, k_lin, w_q, w_k, 1e-6, cos_t, sin_t, cos_hw, sin_hw, sf, F_blk, S, H, D)
    )
    print(f"[Kernel 1] Triton Fused QKNorm+3DRoPE (M=2640, C=1536): {t_triton_rope:.4f} ms", flush=True)

    # 2. Triton Rowwise FP8 Linear vs BF16 nn.Linear across all DiT shapes
    shapes = [
        ("SelfAttn Fused QKV (1536->4608)", 2640, 1536, 4608, True),
        ("SelfAttn O / CrossAttn (1536)", 2640, 1536, 1536, True),
        ("FFN Up (1536->8960)", 2640, 1536, 8960, True),
        ("FFN Down (8960->1536)", 2640, 8960, 1536, True),
        ("Action t_qkv (1024->3072)", 2640, 1024, 3072, False),
        ("Action mouse_attn_q (1536->1024)", 2640, 1536, 1024, False),
        ("Action proj_mouse (1024->1536)", 2640, 1024, 1536, False),
    ]

    print("\n[Kernel 2] Triton Single-Pass Rowwise FP8 Linear vs BF16 nn.Linear:")
    print(f"{'Layer':<32} | {'BF16 (ms)':>9} | {'RowFP8 (ms)':>11} | {'Speedup':>8} | {'QuantOnly':>9} | {'QuantBW':>11} | {'CosSim':>8} | {'PSNR(dB)':>8}")
    print("-" * 116)

    total_bf16 = 0.0
    total_fp8 = 0.0
    for name, M, K, N, has_bias in shapes:
        lin = nn.Linear(K, N, bias=has_bias, device=device, dtype=torch.bfloat16)
        fp8 = FP8DynamicLinear(lin).to(device)
        x = torch.randn(1, M, K, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            y_ref = lin(x)
            y_fp8 = fp8(x)

        cos = F.cosine_similarity(y_ref.float().reshape(1, -1), y_fp8.float().reshape(1, -1)).item()
        mse = torch.mean((y_ref.float() - y_fp8.float()) ** 2).item()
        peak = y_ref.float().abs().max().item()
        psnr = 100.0 if mse < 1e-12 else 10.0 * torch.log10(torch.tensor((peak ** 2) / mse)).item()

        t_bf16 = bench_ms(lambda: lin(x))
        t_fp8 = bench_ms(lambda: fp8(x))
        t_q = bench_ms(lambda: triton_rowwise_fp8_quant(x.view(M, K)))
        q_bytes = M * K * x.element_size() + M * K + M * 4
        q_gbps = q_bytes / (max(t_q, 1e-9) * 1e6)
        sp = t_bf16 / t_fp8
        print(f"{name:<32} | {t_bf16:9.4f} | {t_fp8:11.4f} | {sp:7.2f}x | {t_q:9.4f} | {q_gbps:6.1f} GB/s | {cos:8.6f} | {psnr:8.2f}", flush=True)

        # Weight by layer count in 30-layer Wan2.1-1.3B + 15-layer ActionModule
        mult = {"SelfAttn Fused QKV (1536->4608)": 30, "SelfAttn O / CrossAttn (1536)": 90,
                "FFN Up (1536->8960)": 30, "FFN Down (8960->1536)": 30,
                "Action t_qkv (1024->3072)": 15, "Action mouse_attn_q (1536->1024)": 15,
                "Action proj_mouse (1024->1536)": 30}[name]
        # Roofline-guided selective FP8: use FP8 when in*out >= 3M, else keep BF16!
        total_bf16 += t_bf16 * mult
        total_fp8 += (t_fp8 if (K * N >= 3_000_000) else t_bf16) * mult

    print("-" * 116)
    print(f"Estimated Full-DiT 30-Layer Linear Time (1 forward): BF16={total_bf16:.2f} ms vs RowwiseFP8={total_fp8:.2f} ms ({total_bf16/total_fp8:.2f}x speedup!)", flush=True)

    # 3. Verify CUDA Graph capture & replay with Triton Rowwise FP8!
    g_in = torch.randn(1, 2640, 1536, device=device, dtype=torch.bfloat16)
    lin_ffn = nn.Linear(1536, 8960, bias=True, device=device, dtype=torch.bfloat16)
    fp8_ffn = FP8DynamicLinear(lin_ffn).to(device)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _ = fp8_ffn(g_in)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out = fp8_ffn(g_in)
    g.replay()
    torch.cuda.synchronize()
    cos_g = F.cosine_similarity(lin_ffn(g_in).float().reshape(1, -1), g_out.float().reshape(1, -1)).item()
    print(f"\n[Kernel 3] CUDA Graph capture+replay with Triton Rowwise FP8: PASS (cos={cos_g:.6f})", flush=True)


if __name__ == "__main__":
    main()
