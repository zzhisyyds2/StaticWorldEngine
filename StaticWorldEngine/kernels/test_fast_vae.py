"""
Standalone GPU parity test and benchmark for `FastStaticVAEDecoder` vs
unmodified Matrix-Game 2.0 `VAEDecoderWrapper`.

Checks:
  1. 6-chunk streaming parity (`use_cuda_graph=True`) against unmodified
     `VAEDecoderWrapper`: verifies per-chunk & full-video `cos > 0.9995` and
     `max_diff < 1e-2`, confirms chunks 0..1 warm up eagerly and chunks 2..5
     capture & replay a CUDA Graph, checks in-place `vae_cache` raw pointer
     invariance across replays, and verifies no output tensor aliasing.
  2. Toggleable `use_cuda_graph=False` 6-chunk parity (`cos > 0.9995`, `max_diff < 1e-2`).
  3. Second-session reset parity (`vae_cache = [None] * 32`) reusing the
     already-captured CUDA Graph on `blk_i >= 2`.
  4. Steady-state ms/chunk & 6-chunk rollout ms/chunk CUDA Event benchmarks.

Usage (synthetic weights, standalone):
    python -m StaticWorldEngine.kernels.test_fast_vae

Usage (real Matrix-Game 2.0 weights):
    python -m StaticWorldEngine.kernels.test_fast_vae \
        --mg2-dir /path/to/Matrix-Game-2 \
        --weights /path/to/Wan2.1_VAE.pth
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from StaticWorldEngine.kernels.fast_vae_decoder import FastStaticVAEDecoder


# ---------------------------------------------------------------------------
# Reference VAEDecoderWrapper loader (real Matrix-Game-2 or standalone fallback)
# ---------------------------------------------------------------------------

def _build_standalone_reference_classes():
    """
    Exact standalone replica of `demo_utils/vae_block3.py` + `wan/modules/vae.py`
    so parity & benchmarks run without requiring Matrix-Game-2 on PYTHONPATH.
    """
    CACHE_T = 2

    class CausalConv3d(nn.Conv3d):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._padding = (
                self.padding[2], self.padding[2],
                self.padding[1], self.padding[1],
                2 * self.padding[0], 0,
            )
            self.padding = (0, 0, 0)

        def forward(self, x, cache_x=None):
            padding = list(self._padding)
            if cache_x is not None and self._padding[4] > 0:
                cache_x = cache_x.to(x.device)
                x = torch.cat([cache_x, x], dim=2)
                padding[4] -= cache_x.shape[2]
            x = F.pad(x, padding)
            return super().forward(x)

    class RMS_norm(nn.Module):
        def __init__(self, dim, channel_first=True, images=True, bias=False):
            super().__init__()
            broadcastable_dims = (1, 1, 1) if not images else (1, 1)
            shape = (dim, *broadcastable_dims) if channel_first else (dim,)
            self.channel_first = channel_first
            self.scale = dim ** 0.5
            self.gamma = nn.Parameter(torch.ones(shape))
            self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

        def forward(self, x):
            return (
                F.normalize(x, dim=(1 if self.channel_first else -1))
                * self.scale
                * self.gamma
                + self.bias
            )

    class Upsample(nn.Upsample):
        def forward(self, x):
            return super().forward(x.float()).type_as(x)

    class Resample(nn.Module):
        def __init__(self, dim, mode):
            assert mode in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d")
            super().__init__()
            self.dim = dim
            self.mode = mode
            self.cache_t = 2
            if mode == "upsample2d":
                self.resample = nn.Sequential(
                    Upsample(scale_factor=(2.0, 2.0), mode="nearest"),
                    nn.Conv2d(dim, dim // 2, 3, padding=1),
                )
            elif mode == "upsample3d":
                self.resample = nn.Sequential(
                    Upsample(scale_factor=(2.0, 2.0), mode="nearest"),
                    nn.Conv2d(dim, dim // 2, 3, padding=1),
                )
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
            elif mode == "downsample2d":
                self.resample = nn.Sequential(
                    nn.ZeroPad2d((0, 1, 0, 1)),
                    nn.Conv2d(dim, dim, 3, stride=(2, 2)),
                )
            elif mode == "downsample3d":
                self.resample = nn.Sequential(
                    nn.ZeroPad2d((0, 1, 0, 1)),
                    nn.Conv2d(dim, dim, 3, stride=(2, 2)),
                )
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
            else:
                self.resample = nn.Identity()

        def forward(self, x, feat_cache=None, feat_idx=[0]):
            b, c, t, h, w = x.size()
            if self.mode == "upsample3d" and feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = "Rep"
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -self.cache_t :, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and feat_cache[idx] == "Rep":
                        cache_x = torch.cat([torch.zeros_like(cache_x).to(cache_x.device), cache_x], dim=2)
                    if feat_cache[idx] == "Rep":
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack((x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), 3)
                    x = x.reshape(b, c, t * 2, h, w)
            t = x.shape[2]
            x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            x = self.resample(x)
            x = x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 1, 3, 4)
            if self.mode == "downsample3d" and feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
            return x

    class ResidualBlock(nn.Module):
        def __init__(self, in_dim, out_dim, dropout=0.0):
            super().__init__()
            self.in_dim = in_dim
            self.out_dim = out_dim
            self.residual = nn.Sequential(
                RMS_norm(in_dim, images=False),
                nn.SiLU(),
                CausalConv3d(in_dim, out_dim, 3, padding=1),
                RMS_norm(out_dim, images=False),
                nn.SiLU(),
                nn.Dropout(dropout),
                CausalConv3d(out_dim, out_dim, 3, padding=1),
            )
            self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

        def forward(self, x, feat_cache=None, feat_idx=[0]):
            h = self.shortcut(x)
            for layer in self.residual:
                if isinstance(layer, CausalConv3d) and feat_cache is not None:
                    idx = feat_idx[0]
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    x = layer(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    x = layer(x)
            return x + h

    class AttentionBlock(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dim = dim
            self.norm = RMS_norm(dim)
            self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
            self.proj = nn.Conv2d(dim, dim, 1)
            nn.init.zeros_(self.proj.weight)

        def forward(self, x):
            identity = x
            b, c, t, h, w = x.size()
            x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
            x = self.norm(x)
            q, k, v = (
                self.to_qkv(x)
                .reshape(b * t, 1, c * 3, -1)
                .permute(0, 1, 3, 2)
                .contiguous()
                .chunk(3, dim=-1)
            )
            x = F.scaled_dot_product_attention(q, k, v)
            x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
            x = self.proj(x)
            x = x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
            return x + identity

    class VAEDecoder3d(nn.Module):
        def __init__(
            self,
            dim=96,
            z_dim=16,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            attn_scales=[],
            temperal_upsample=[True, True, False],
            dropout=0.0,
        ):
            super().__init__()
            self.dim = dim
            self.z_dim = z_dim
            self.dim_mult = dim_mult
            self.num_res_blocks = num_res_blocks
            self.attn_scales = attn_scales
            self.temperal_upsample = temperal_upsample
            self.cache_t = 2
            self.decoder_conv_num = 32

            dims = [dim * u for u in [dim_mult[-1]] + dim_mult[::-1]]
            scale = 1.0 / 2 ** (len(dim_mult) - 2)
            self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
            self.middle = nn.Sequential(
                ResidualBlock(dims[0], dims[0], dropout),
                AttentionBlock(dims[0]),
                ResidualBlock(dims[0], dims[0], dropout),
            )
            upsamples = []
            for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
                if i in (1, 2, 3):
                    in_dim = in_dim // 2
                for _ in range(num_res_blocks + 1):
                    upsamples.append(ResidualBlock(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        upsamples.append(AttentionBlock(out_dim))
                    in_dim = out_dim
                if i != len(dim_mult) - 1:
                    mode = "upsample3d" if temperal_upsample[i] else "upsample2d"
                    upsamples.append(Resample(out_dim, mode=mode))
                    scale *= 2.0
            self.upsamples = nn.Sequential(*upsamples)
            self.head = nn.Sequential(
                RMS_norm(out_dim, images=False),
                nn.SiLU(),
                CausalConv3d(out_dim, 3, 3, padding=1),
            )

        def forward(self, x, feat_cache):
            feat_idx = [0]
            idx = feat_idx[0]
            cache_x = x[:, :, -self.cache_t :, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                    dim=2,
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1

            for layer in self.middle:
                if isinstance(layer, ResidualBlock) and feat_cache is not None:
                    x = layer(x, feat_cache, feat_idx)
                else:
                    x = layer(x)

            for layer in self.upsamples:
                x = layer(x, feat_cache, feat_idx)

            for layer in self.head:
                if isinstance(layer, CausalConv3d) and feat_cache is not None:
                    idx = feat_idx[0]
                    cache_x = x[:, :, -self.cache_t :, :, :].clone()
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x],
                            dim=2,
                        )
                    x = layer(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    x = layer(x)
            return x, feat_cache

    class VAEDecoderWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = VAEDecoder3d()
            mean = [
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
                0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ]
            std = [
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
                3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ]
            self.mean = torch.tensor(mean, dtype=torch.float32)
            self.std = torch.tensor(std, dtype=torch.float32)
            self.z_dim = 16
            self.conv2 = CausalConv3d(self.z_dim, self.z_dim, 1)

        def forward(self, z: torch.Tensor, *feat_cache):
            z = z.permute(0, 2, 1, 3, 4)
            feat_cache = list(feat_cache)
            device, dtype = z.device, z.dtype
            scale = [
                self.mean.to(device=device, dtype=dtype),
                1.0 / self.std.to(device=device, dtype=dtype),
            ]
            z = z / scale[1].view(1, self.z_dim, 1, 1, 1) + scale[0].view(1, self.z_dim, 1, 1, 1)
            iter_ = z.shape[2]
            x = self.conv2(z)
            for i in range(iter_):
                if i == 0:
                    out, feat_cache = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=feat_cache)
                else:
                    out_, feat_cache = self.decoder(x[:, :, i : i + 1, :, :], feat_cache=feat_cache)
                    out = torch.cat([out, out_], 2)
            out = out.float().clamp_(-1, 1)
            out = out.permute(0, 2, 1, 3, 4)
            return out, feat_cache

    return VAEDecoderWrapper


def load_reference_vae_decoder(
    mg2_dir: Optional[str],
    weights_path: Optional[str],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[nn.Module, str]:
    if mg2_dir:
        mg2_abs = os.path.abspath(mg2_dir)
        if mg2_abs not in sys.path:
            sys.path.insert(0, mg2_abs)

    try:
        from demo_utils.vae_block3 import VAEDecoderWrapper
        impl_source = "Matrix-Game-2 demo_utils.vae_block3.VAEDecoderWrapper"
    except ImportError:
        VAEDecoderWrapper = _build_standalone_reference_classes()
        impl_source = "Standalone reference VAEDecoderWrapper"

    vae_decoder = VAEDecoderWrapper()
    if weights_path:
        ckpt_file = (
            os.path.join(weights_path, "Wan2.1_VAE.pth")
            if os.path.isdir(weights_path)
            else weights_path
        )
        vae_state_dict = torch.load(ckpt_file, map_location="cpu")
        decoder_state_dict = {
            k: v for k, v in vae_state_dict.items() if ("decoder." in k or "conv2" in k)
        }
        vae_decoder.load_state_dict(decoder_state_dict)
        weight_source = f"checkpoint ({ckpt_file})"
    else:
        weight_source = "synthetic (random init)"

    vae_decoder = vae_decoder.to(device=device, dtype=dtype).eval()
    vae_decoder.requires_grad_(False)
    return vae_decoder, f"{impl_source} [{weight_source}]"


# ---------------------------------------------------------------------------
# Helpers: Input generation, metrics, and CUDA timing
# ---------------------------------------------------------------------------

def make_latent_chunks(
    num_chunks: int,
    chunk_frames: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    non_contiguous: bool = True,
) -> List[torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for _ in range(num_chunks):
        if non_contiguous:
            # Match StaticStreamRunner: denoised_pred.transpose(1, 2).half()
            raw = torch.randn(
                (1, 16, chunk_frames, height, width),
                generator=gen,
                device=device,
                dtype=dtype,
            ) * 0.5
            z = raw.transpose(1, 2)
        else:
            z = torch.randn(
                (1, chunk_frames, 16, height, width),
                generator=gen,
                device=device,
                dtype=dtype,
            ) * 0.5
        chunks.append(z)
    return chunks


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(
        a.detach().float().reshape(1, -1),
        b.detach().float().reshape(1, -1),
    ).item()


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.detach().float() - b.detach().float()).abs().max().item()


def _run_rollout(
    vae_mod: nn.Module,
    z_chunks: List[torch.Tensor],
    cache_len: int = 32,
) -> Tuple[List[torch.Tensor], List[object]]:
    cache: List[Optional[object]] = [None] * cache_len
    outs: List[torch.Tensor] = []
    with torch.no_grad():
        for z in z_chunks:
            out, cache = vae_mod(z, *cache)
            outs.append(out)
    return outs, cache


def _bench_steady_chunk(
    vae_mod: nn.Module,
    z_steady: torch.Tensor,
    init_cache: List[torch.Tensor],
    warmup: int,
    iters: int,
) -> Tuple[float, float]:
    cache = [c.clone() for c in init_cache]
    with torch.no_grad():
        for _ in range(warmup):
            _, cache = vae_mod(z_steady, *cache)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(iters):
            _, cache = vae_mod(z_steady, *cache)
        ev_e.record()
        torch.cuda.synchronize()

    ms_per_chunk = ev_s.elapsed_time(ev_e) / max(1, iters)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return ms_per_chunk, peak_mb


def _bench_6chunk_rollout(
    vae_mod: nn.Module,
    z_chunks: List[torch.Tensor],
    warmup_rollouts: int,
    bench_rollouts: int,
    cache_len: int = 32,
) -> float:
    with torch.no_grad():
        for _ in range(warmup_rollouts):
            _run_rollout(vae_mod, z_chunks, cache_len=cache_len)
        torch.cuda.synchronize()

        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        for _ in range(bench_rollouts):
            _run_rollout(vae_mod, z_chunks, cache_len=cache_len)
        ev_e.record()
        torch.cuda.synchronize()
    return ev_s.elapsed_time(ev_e) / (max(1, bench_rollouts) * len(z_chunks))


# ---------------------------------------------------------------------------
# Parity Verification
# ---------------------------------------------------------------------------

def verify_parity(
    ref_vae: nn.Module,
    z_chunks: List[torch.Tensor],
    z_chunks_s2: List[torch.Tensor],
    cos_thresh: float = 0.9995,
    max_diff_thresh: float = 1e-2,
) -> Tuple[FastStaticVAEDecoder, FastStaticVAEDecoder, dict, dict]:
    print("=" * 84)
    print("[Parity 1] FastStaticVAEDecoder(use_cuda_graph=True) vs Unmodified VAEDecoderWrapper")
    print("=" * 84)

    ref_outs, _ = _run_rollout(ref_vae, z_chunks)
    ref_cat = torch.cat(ref_outs, dim=1)

    fast_graph = FastStaticVAEDecoder(ref_vae, use_cuda_graph=True, warmup_chunks=2)
    fast_cache: List[Optional[object]] = [None] * fast_graph.cache_len
    fast_outs: List[torch.Tensor] = []
    steady_ptrs: Optional[List[int]] = None

    with torch.no_grad():
        for blk_i, z in enumerate(z_chunks):
            out, fast_cache = fast_graph(z, *fast_cache)
            fast_outs.append(out)

            if blk_i < 2:
                assert not fast_graph.has_captured_graph, (
                    f"Expected eager/compiled warmup for blk_i={blk_i}, but graph was captured early."
                )
            else:
                assert fast_graph.has_captured_graph, (
                    f"Expected CUDA Graph capture by blk_i={blk_i}."
                )
                ptrs = [c.data_ptr() for c in fast_cache]
                if steady_ptrs is None:
                    steady_ptrs = ptrs
                else:
                    assert ptrs == steady_ptrs, (
                        f"Cache raw pointers changed at blk_i={blk_i}!"
                    )

            c_cos = _cosine_sim(out, ref_outs[blk_i])
            c_diff = _max_abs_diff(out, ref_outs[blk_i])
            mode_tag = "CUDA-Graph" if blk_i >= 2 else "Warmup"
            print(
                f"  chunk {blk_i} [{mode_tag:<10}] | shape={tuple(out.shape)} | "
                f"cos={c_cos:.6f} | max_diff={c_diff:.6f}"
            )
            assert torch.isfinite(out).all(), f"Non-finite values at chunk {blk_i}"
            assert c_cos > cos_thresh, f"Chunk {blk_i} cos={c_cos:.6f} <= {cos_thresh}"
            assert c_diff < max_diff_thresh, f"Chunk {blk_i} max_diff={c_diff:.6f} >= {max_diff_thresh}"

    # Verify non-aliasing across all collected chunk outputs after multiple replays.
    out_ptrs = [o.data_ptr() for o in fast_outs]
    assert len(set(out_ptrs)) == len(out_ptrs), "Output chunk pointers aliased across replays!"
    for blk_i in range(len(z_chunks)):
        post_diff = _max_abs_diff(fast_outs[blk_i], ref_outs[blk_i])
        assert post_diff < max_diff_thresh, (
            f"Chunk {blk_i} output corrupted by subsequent replay (diff={post_diff:.6f})!"
        )

    fast_cat = torch.cat(fast_outs, dim=1)
    full_cos_graph = _cosine_sim(fast_cat, ref_cat)
    full_diff_graph = _max_abs_diff(fast_cat, ref_cat)
    print(f"  --> PASS (6-chunk total) | cos={full_cos_graph:.6f} | max_diff={full_diff_graph:.6f}\n")
    assert full_cos_graph > cos_thresh and full_diff_graph < max_diff_thresh

    # Session 2 reset test (reuses already-captured graph on blk_i >= 2)
    print("=" * 84)
    print("[Parity 2] Session Reset Rollout (Reusing Captured CUDA Graph on blk_i >= 2)")
    print("=" * 84)
    ref_outs_s2, _ = _run_rollout(ref_vae, z_chunks_s2)
    fast_outs_s2, _ = _run_rollout(fast_graph, z_chunks_s2)
    assert fast_graph.has_captured_graph
    s2_cos = _cosine_sim(torch.cat(fast_outs_s2, dim=1), torch.cat(ref_outs_s2, dim=1))
    s2_diff = _max_abs_diff(torch.cat(fast_outs_s2, dim=1), torch.cat(ref_outs_s2, dim=1))
    print(f"  --> PASS (Session 2) | cos={s2_cos:.6f} | max_diff={s2_diff:.6f}\n")
    assert s2_cos > cos_thresh and s2_diff < max_diff_thresh

    # Toggleable use_cuda_graph=False test
    print("=" * 84)
    print("[Parity 3] FastStaticVAEDecoder(use_cuda_graph=False) vs Unmodified VAEDecoderWrapper")
    print("=" * 84)
    fast_nograph = FastStaticVAEDecoder(ref_vae, use_cuda_graph=False, warmup_chunks=2)
    ng_outs, _ = _run_rollout(fast_nograph, z_chunks)
    assert not fast_nograph.has_captured_graph, "Graph must remain disabled when use_cuda_graph=False!"
    ng_cos = _cosine_sim(torch.cat(ng_outs, dim=1), ref_cat)
    ng_diff = _max_abs_diff(torch.cat(ng_outs, dim=1), ref_cat)
    print(f"  --> PASS (No-Graph) | cos={ng_cos:.6f} | max_diff={ng_diff:.6f}\n")
    assert ng_cos > cos_thresh and ng_diff < max_diff_thresh

    return (
        fast_graph,
        fast_nograph,
        {"cos": full_cos_graph, "max_diff": full_diff_graph},
        {"cos": ng_cos, "max_diff": ng_diff},
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FastStaticVAEDecoder parity & benchmark suite")
    parser.add_argument("--mg2-dir", type=str, default=None, help="Path to Matrix-Game-2 repo root")
    parser.add_argument("--weights", type=str, default=None, help="Path to Wan2.1_VAE.pth or directory")
    parser.add_argument("--num-chunks", type=int, default=6)
    parser.add_argument("--chunk-frames", type=int, default=3)
    parser.add_argument("--height", type=int, default=44)
    parser.add_argument("--width", type=int, default=80)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--bench-iters", type=int, default=20)
    parser.add_argument("--contiguous", action="store_true", help="Use contiguous z instead of transposed view")
    parser.add_argument("--compile-ref", action="store_true", help="Also benchmark torch.compile reference")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA GPU is required to run test_fast_vae.py.", file=sys.stderr)
        sys.exit(1)

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[args.dtype]
    device = torch.device("cuda")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    gpu_name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)

    ref_vae, source_desc = load_reference_vae_decoder(
        args.mg2_dir, args.weights, device=device, dtype=dtype
    )
    print(f"\n>>> FastStaticVAEDecoder Test & Benchmark | GPU: {gpu_name} (sm_{major}{minor}) | {args.dtype}")
    print(f">>> Reference: {source_desc}")
    print(
        f">>> Shape: [1, {args.chunk_frames}, 16, {args.height}, {args.width}] x {args.num_chunks} chunks "
        f"(non_contiguous={not args.contiguous})\n"
    )

    z_chunks = make_latent_chunks(
        args.num_chunks, args.chunk_frames, args.height, args.width,
        device=device, dtype=dtype, seed=args.seed, non_contiguous=not args.contiguous,
    )
    z_chunks_s2 = make_latent_chunks(
        args.num_chunks, args.chunk_frames, args.height, args.width,
        device=device, dtype=dtype, seed=args.seed + 1000, non_contiguous=not args.contiguous,
    )

    fast_graph, fast_nograph, graph_metrics, ng_metrics = verify_parity(
        ref_vae, z_chunks, z_chunks_s2
    )

    # Steady-state cache produced after chunk 1 for isolated per-chunk microbenchmark
    _, steady_cache = _run_rollout(ref_vae, z_chunks[:2])
    steady_cache = [c.detach().clone() for c in steady_cache]
    z_steady = z_chunks[2]

    print("=" * 84)
    print("[Benchmark] Steady-State Chunk (blk_i >= 2) & Full 6-Chunk Rollout Latency")
    print("=" * 84)

    ref_steady_ms, ref_vram_mb = _bench_steady_chunk(
        ref_vae, z_steady, steady_cache, warmup=args.warmup_iters, iters=args.bench_iters
    )
    ref_rollout_ms = _bench_6chunk_rollout(
        ref_vae, z_chunks, warmup_rollouts=1, bench_rollouts=max(2, args.bench_iters // 5)
    )

    ng_steady_ms, ng_vram_mb = _bench_steady_chunk(
        fast_nograph, z_steady, steady_cache, warmup=args.warmup_iters, iters=args.bench_iters
    )
    ng_rollout_ms = _bench_6chunk_rollout(
        fast_nograph, z_chunks, warmup_rollouts=1, bench_rollouts=max(2, args.bench_iters // 5)
    )

    graph_steady_ms, graph_vram_mb = _bench_steady_chunk(
        fast_graph, z_steady, steady_cache, warmup=args.warmup_iters, iters=args.bench_iters
    )
    graph_rollout_ms = _bench_6chunk_rollout(
        fast_graph, z_chunks, warmup_rollouts=1, bench_rollouts=max(2, args.bench_iters // 5)
    )

    rows = [
        ("VAEDecoderWrapper (Eager)", ref_steady_ms, ref_rollout_ms, 1.0, 1.0, 0.0, ref_vram_mb),
        (
            "FastStaticVAEDecoder (No Graph)",
            ng_steady_ms,
            ng_rollout_ms,
            ref_steady_ms / max(ng_steady_ms, 1e-6),
            ng_metrics["cos"],
            ng_metrics["max_diff"],
            ng_vram_mb,
        ),
        (
            "FastStaticVAEDecoder (CUDA Graph)",
            graph_steady_ms,
            graph_rollout_ms,
            ref_steady_ms / max(graph_steady_ms, 1e-6),
            graph_metrics["cos"],
            graph_metrics["max_diff"],
            graph_vram_mb,
        ),
    ]

    if args.compile_ref:
        print("  Compiling reference VAEDecoderWrapper(mode='max-autotune-no-cudagraphs')...")
        t0 = time.perf_counter()
        comp_vae, _ = load_reference_vae_decoder(args.mg2_dir, args.weights, device=device, dtype=dtype)
        comp_vae.compile(mode="max-autotune-no-cudagraphs")
        comp_steady_ms, comp_vram_mb = _bench_steady_chunk(
            comp_vae, z_steady, steady_cache, warmup=2, iters=args.bench_iters
        )
        comp_rollout_ms = _bench_6chunk_rollout(
            comp_vae, z_chunks, warmup_rollouts=1, bench_rollouts=max(2, args.bench_iters // 5)
        )
        compile_sec = time.perf_counter() - t0
        print(f"  (Compiled ref cold-start + bench took {compile_sec:.1f}s)")
        rows.append((
            "VAEDecoderWrapper (Compiled)",
            comp_steady_ms,
            comp_rollout_ms,
            ref_steady_ms / max(comp_steady_ms, 1e-6),
            1.0,
            0.0,
            comp_vram_mb,
        ))

    print(
        f"\n{'Variant':<34} | {'Steady(ms)':>10} | {'6ChAvg(ms)':>10} | {'Speedup':>8} | "
        f"{'CosSim':>8} | {'MaxDiff':>8} | {'VRAM(MB)':>9}"
    )
    print("-" * 102)
    for name, s_ms, r_ms, sp, cos_v, diff_v, vram in rows:
        print(
            f"{name:<34} | {s_ms:10.3f} | {r_ms:10.3f} | {sp:7.2f}x | "
            f"{cos_v:8.5f} | {diff_v:8.5f} | {vram:9.1f}"
        )
    print("=" * 102)


if __name__ == "__main__":
    main()
