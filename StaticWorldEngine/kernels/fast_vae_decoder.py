"""
Fast, zero-retraining static-buffer wrapper around Matrix-Game 2.0's 3D causal
`VAEDecoderWrapper`.

Eliminates per-chunk overheads identified in `demo_utils/vae_block3.py` and
`wan/modules/vae.py`:
  1. Per-chunk pageable CPU->GPU `mean`/`std` HtoD transfers and `1/std`
     recomputation -> pre-registered GPU buffers (`mean_gpu`, `inv_std_gpu`).
  2. 96 per-chunk `F.pad(..., (1, 1, 1, 1, 0, 0))` full-tensor DRAM copies ->
     fused native `F.conv3d(..., padding=(0, pad_h, pad_w))`.
  3. 18 per-chunk `einops.rearrange` Python parsing calls & `torch.stack`
     interleave allocations -> direct `.permute`/`.reshape`.
  4. 9 per-chunk `Upsample` FP32 up/downcast passes on FP16 activations ->
     native `F.interpolate(..., mode='nearest')`.
  5. 93 per-chunk `RMS_norm` redundant `* scale` and `+ 0.0` DRAM passes ->
     pre-scaled `(gamma * scale)` and zero-bias skip.
  6. ~500-800 per-chunk Python/CUDA kernel launches, 96 dynamic `feat_cache`
     heap allocations, and `torch.compile(mode="max-autotune-no-cudagraphs")`
     cold start / guard breaks -> static-buffer CUDA Graph capture & replay
     for steady-state chunks (`blk_i >= 2`), copying `vae_cache` tensors
     in-place so raw GPU pointers remain constant across replays.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Structural module helpers (zero dependency on Matrix-Game-2 import paths)
# ---------------------------------------------------------------------------

def _unwrap_vae_decoder(vae_decoder: nn.Module) -> Tuple[nn.Module, bool]:
    """Return `(raw_module, is_compiled)` for eager or torch.compile'd wrappers."""
    if hasattr(vae_decoder, "_orig_mod"):
        return vae_decoder._orig_mod, True
    is_compiled = getattr(vae_decoder, "_compiled_call_impl", None) is not None
    return vae_decoder, is_compiled


def _is_causal_conv3d(mod: nn.Module) -> bool:
    return isinstance(mod, nn.Conv3d) and hasattr(mod, "_padding")


def _is_rms_norm(mod: nn.Module) -> bool:
    return hasattr(mod, "gamma") and hasattr(mod, "scale") and hasattr(mod, "channel_first")


def _is_residual_block(mod: nn.Module) -> bool:
    return hasattr(mod, "residual") and hasattr(mod, "shortcut")


def _is_attention_block(mod: nn.Module) -> bool:
    return hasattr(mod, "norm") and hasattr(mod, "to_qkv") and hasattr(mod, "proj")


def _is_resample_block(mod: nn.Module) -> bool:
    return hasattr(mod, "mode") and hasattr(mod, "resample")


# ---------------------------------------------------------------------------
# Zero-overhead PyTorch/cuDNN operator equivalents (100% weight compatible)
# ---------------------------------------------------------------------------

def _fast_causal_conv3d(
    conv: nn.Module,
    x: torch.Tensor,
    cache_x: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact CausalConv3d forward avoiding spatial F.pad DRAM copies in steady state.
    Steady-state calls (temporal padding depleted by 2-frame cache) pass spatial
    padding directly into cuDNN `F.conv3d(..., padding=(0, pad_h, pad_w))`.
    """
    pw_l, pw_r, ph_t, ph_b, pt_f, pt_b = conv._padding
    if cache_x is not None and pt_f > 0:
        if cache_x.device != x.device:
            cache_x = cache_x.to(x.device)
        x = torch.cat([cache_x, x], dim=2)
        pt_f -= cache_x.shape[2]

    sym_spatial = (pw_l == pw_r) and (ph_t == ph_b) and (conv.padding_mode == "zeros")
    if sym_spatial:
        if pt_f != 0 or pt_b != 0:
            x = F.pad(x, (0, 0, 0, 0, pt_f, pt_b))
        return F.conv3d(
            x,
            conv.weight,
            conv.bias,
            stride=conv.stride,
            padding=(0, ph_t, pw_l),
            dilation=conv.dilation,
            groups=conv.groups,
        )

    if pw_l or pw_r or ph_t or ph_b or pt_f or pt_b:
        x = F.pad(x, (pw_l, pw_r, ph_t, ph_b, pt_f, pt_b))
    return F.conv3d(
        x,
        conv.weight,
        conv.bias,
        stride=conv.stride,
        padding=(0, 0, 0),
        dilation=conv.dilation,
        groups=conv.groups,
    )


def _apply_cached_causal_conv3d(
    conv: nn.Module,
    x: torch.Tensor,
    prev_cache: Optional[torch.Tensor],
    cache_t: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cache_x = x[:, :, -cache_t:, :, :].clone()
    if cache_x.shape[2] < 2 and prev_cache is not None:
        if prev_cache.device != cache_x.device:
            prev_cache = prev_cache.to(cache_x.device)
        cache_x = torch.cat([prev_cache[:, :, -1:, :, :], cache_x], dim=2)
    out = _fast_causal_conv3d(conv, x, prev_cache)
    return out, cache_x


def _fast_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    dim = 1 if norm.channel_first else -1
    y = F.normalize(x, dim=dim) * (norm.gamma * norm.scale)
    if isinstance(norm.bias, torch.Tensor) or norm.bias != 0.0:
        y = y + norm.bias
    return y


def _fast_attention_block(attn: nn.Module, x: torch.Tensor) -> torch.Tensor:
    identity = x
    b, c, t, h, w = x.shape
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    x = _fast_rms_norm(attn.norm, x)
    q, k, v = (
        attn.to_qkv(x)
        .reshape(b * t, 1, c * 3, -1)
        .permute(0, 1, 3, 2)
        .contiguous()
        .chunk(3, dim=-1)
    )
    x = F.scaled_dot_product_attention(q, k, v)
    x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)
    x = attn.proj(x)
    x = x.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
    return x + identity


def _fast_spatial_resample(resample_mod: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if not isinstance(resample_mod, nn.Sequential):
        return resample_mod(x)
    for sub in resample_mod:
        if isinstance(sub, nn.Upsample):
            # Nearest interpolation in FP16 copies exact values without FP32 up/downcast;
            # keep fallback for bfloat16 on older PyTorch builds.
            if x.dtype == torch.bfloat16:
                x = sub(x)
            else:
                x = F.interpolate(
                    x,
                    size=sub.size,
                    scale_factor=sub.scale_factor,
                    mode=sub.mode,
                    align_corners=sub.align_corners,
                    recompute_scale_factor=sub.recompute_scale_factor,
                )
        else:
            x = sub(x)
    return x


def _fast_residual_block(
    block: nn.Module,
    x: torch.Tensor,
    feat_cache: List[Optional[torch.Tensor]],
    feat_idx: int,
    cache_t: int,
) -> Tuple[torch.Tensor, int]:
    h = (
        _fast_causal_conv3d(block.shortcut, x, None)
        if _is_causal_conv3d(block.shortcut)
        else block.shortcut(x)
    )
    for layer in block.residual:
        if _is_causal_conv3d(layer):
            x, feat_cache[feat_idx] = _apply_cached_causal_conv3d(
                layer, x, feat_cache[feat_idx], cache_t
            )
            feat_idx += 1
        elif _is_rms_norm(layer):
            x = _fast_rms_norm(layer, x)
        elif isinstance(layer, nn.SiLU):
            x = F.silu(x)
        elif isinstance(layer, nn.Dropout):
            if layer.training and layer.p > 0.0:
                x = layer(x)
        else:
            x = layer(x)
    return x + h, feat_idx


def _fast_resample(
    resample: nn.Module,
    x: torch.Tensor,
    feat_cache: List[Optional[torch.Tensor]],
    feat_idx: int,
) -> Tuple[torch.Tensor, int]:
    b, c, t, h, w = x.shape
    mode = resample.mode
    cache_t = getattr(resample, "cache_t", 2)

    if mode == "upsample3d":
        prev = feat_cache[feat_idx]
        if prev is None:
            feat_cache[feat_idx] = "Rep"
            feat_idx += 1
        else:
            cache_x = x[:, :, -cache_t:, :, :].clone()
            is_rep = isinstance(prev, str) and prev == "Rep"
            if cache_x.shape[2] < 2:
                if is_rep:
                    cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                else:
                    if prev.device != cache_x.device:
                        prev = prev.to(cache_x.device)
                    cache_x = torch.cat([prev[:, :, -1:, :, :], cache_x], dim=2)
            if is_rep:
                x = _fast_causal_conv3d(resample.time_conv, x, None)
            else:
                x = _fast_causal_conv3d(resample.time_conv, x, prev)
            feat_cache[feat_idx] = cache_x
            feat_idx += 1
            x = (
                x.reshape(b, 2, c, t, h, w)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(b, c, t * 2, h, w)
            )

    t = x.shape[2]
    x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    x = _fast_spatial_resample(resample.resample, x)
    x = x.reshape(b, t, x.shape[1], x.shape[2], x.shape[3]).permute(0, 2, 1, 3, 4)

    if mode == "downsample3d":
        prev = feat_cache[feat_idx]
        if prev is None:
            feat_cache[feat_idx] = x.clone()
            feat_idx += 1
        else:
            cache_x = x[:, :, -1:, :, :].clone()
            x = _fast_causal_conv3d(
                resample.time_conv,
                torch.cat([prev[:, :, -1:, :, :], x], dim=2),
                None,
            )
            feat_cache[feat_idx] = cache_x
            feat_idx += 1

    return x, feat_idx


# ---------------------------------------------------------------------------
# FastStaticVAEDecoder
# ---------------------------------------------------------------------------

class FastStaticVAEDecoder(nn.Module):
    """
    Drop-in wrapper around a loaded `VAEDecoderWrapper` (100% weight reuse, zero
    retraining) with:
      - Pre-registered GPU `mean_gpu` / `inv_std_gpu` buffers (zero HtoD copies).
      - Static-buffer CUDA Graph capture & replay for steady-state chunks
        (`blk_i >= 2`) where all 32 `vae_cache` entries have fixed shapes.
      - Clean fallback to eager/compiled execution for warmup chunks (0 and 1)
        or when `use_cuda_graph=False`.
      - In-place static cache buffer updates so raw GPU pointers never change
        across CUDA Graph replays.
    """

    def __init__(
        self,
        vae_decoder: nn.Module,
        use_cuda_graph: bool = True,
        warmup_chunks: int = 2,
    ):
        super().__init__()
        raw, is_compiled = _unwrap_vae_decoder(vae_decoder)
        if not hasattr(raw, "decoder") or not hasattr(raw, "conv2"):
            raise TypeError(
                "FastStaticVAEDecoder expects a VAEDecoderWrapper-compatible module "
                "with `.decoder` and `.conv2` attributes."
            )

        self.vae_decoder = vae_decoder
        # Store unwrapped reference outside nn.Module child tracking to avoid duplicate registration.
        object.__setattr__(self, "_raw", raw)
        self._is_compiled = is_compiled
        self.use_cuda_graph = bool(use_cuda_graph)
        self.warmup_chunks = max(0, int(warmup_chunks))
        # Chunk 0 initializes caches (`None` -> tensors); remaining warmup runs on steady-shape chunk 1.
        self._steady_warmup_target = max(0, self.warmup_chunks - 1)

        self._z_dim = int(getattr(raw, "z_dim", 16))
        self.cache_len = int(getattr(raw.decoder, "decoder_conv_num", 32))

        first_param = next(raw.parameters(), None)
        init_device = first_param.device if first_param is not None else torch.device("cpu")
        init_dtype = first_param.dtype if first_param is not None else torch.float16

        mean_cpu = getattr(raw, "mean", torch.zeros(self._z_dim, dtype=torch.float32))
        std_cpu = getattr(raw, "std", torch.ones(self._z_dim, dtype=torch.float32))
        mean_gpu = (
            mean_cpu.detach()
            .to(device=init_device, dtype=init_dtype)
            .view(1, self._z_dim, 1, 1, 1)
            .contiguous()
        )
        inv_std_gpu = (
            (1.0 / std_cpu.detach().to(device=init_device, dtype=init_dtype))
            .view(1, self._z_dim, 1, 1, 1)
            .contiguous()
        )
        self.register_buffer("mean_gpu", mean_gpu)
        self.register_buffer("inv_std_gpu", inv_std_gpu)

        self._steady_seen = 0
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_key = None
        self._g_z: Optional[torch.Tensor] = None
        self._g_in_cache: Optional[List[torch.Tensor]] = None
        self._g_out: Optional[torch.Tensor] = None
        self._g_out_cache: Optional[List[torch.Tensor]] = None

    @property
    def z_dim(self) -> int:
        return self._z_dim

    @property
    def decoder(self) -> nn.Module:
        return self._raw.decoder

    @property
    def conv2(self) -> nn.Module:
        return self._raw.conv2

    @property
    def mean(self) -> torch.Tensor:
        return self.mean_gpu.view(-1)

    @property
    def std(self) -> torch.Tensor:
        return self._raw.std

    @property
    def has_captured_graph(self) -> bool:
        return self._graph is not None

    def reset_session(self) -> None:
        """Reset per-session warmup tracking while retaining any captured CUDA Graph."""
        self._steady_seen = 0

    def invalidate_graph(self) -> None:
        """Release captured CUDA Graph and static buffers."""
        self._graph = None
        self._graph_key = None
        self._g_z = None
        self._g_in_cache = None
        self._g_out = None
        self._g_out_cache = None
        self._steady_seen = 0

    def _sync_scale_buffers(self, device: torch.device, dtype: torch.dtype) -> None:
        if self.mean_gpu.device == device and self.mean_gpu.dtype == dtype:
            return
        raw_mean = getattr(self._raw, "mean", self.mean_gpu)
        raw_std = getattr(self._raw, "std", None)
        self.mean_gpu = (
            raw_mean.detach()
            .to(device=device, dtype=dtype)
            .view(1, self._z_dim, 1, 1, 1)
            .contiguous()
        )
        if raw_std is not None:
            self.inv_std_gpu = (
                (1.0 / raw_std.detach().to(device=device, dtype=dtype))
                .view(1, self._z_dim, 1, 1, 1)
                .contiguous()
            )
        else:
            self.inv_std_gpu = self.inv_std_gpu.to(device=device, dtype=dtype).contiguous()

    def _is_steady_cache(
        self,
        feat_cache: Sequence[Optional[object]],
        device: torch.device,
        dtype: torch.dtype,
    ) -> bool:
        if len(feat_cache) != self.cache_len:
            return False
        for entry in feat_cache:
            if not isinstance(entry, torch.Tensor):
                return False
            if (
                entry.device != device
                or entry.dtype != dtype
                or entry.ndim != 5
                or entry.shape[2] < 2
            ):
                return False
        return True

    def _decode_one_frame(
        self,
        x: torch.Tensor,
        feat_cache: List[Optional[object]],
    ) -> torch.Tensor:
        decoder = self._raw.decoder
        cache_t = getattr(decoder, "cache_t", 2)
        feat_idx = 0

        # conv1
        x, feat_cache[feat_idx] = _apply_cached_causal_conv3d(
            decoder.conv1, x, feat_cache[feat_idx], cache_t
        )
        feat_idx += 1

        # middle
        for layer in decoder.middle:
            if _is_residual_block(layer):
                x, feat_idx = _fast_residual_block(layer, x, feat_cache, feat_idx, cache_t)
            elif _is_attention_block(layer):
                x = _fast_attention_block(layer, x)
            else:
                x = layer(x)

        # upsamples
        for layer in decoder.upsamples:
            if _is_resample_block(layer):
                x, feat_idx = _fast_resample(layer, x, feat_cache, feat_idx)
            elif _is_residual_block(layer):
                x, feat_idx = _fast_residual_block(layer, x, feat_cache, feat_idx, cache_t)
            elif _is_attention_block(layer):
                x = _fast_attention_block(layer, x)
            else:
                x = layer(x)

        # head
        for layer in decoder.head:
            if _is_causal_conv3d(layer):
                x, feat_cache[feat_idx] = _apply_cached_causal_conv3d(
                    layer, x, feat_cache[feat_idx], cache_t
                )
                feat_idx += 1
            elif _is_rms_norm(layer):
                x = _fast_rms_norm(layer, x)
            elif isinstance(layer, nn.SiLU):
                x = F.silu(x)
            else:
                x = layer(x)

        return x

    def _forward_core(
        self,
        z: torch.Tensor,
        feat_cache: List[Optional[object]],
    ) -> Tuple[torch.Tensor, List[Optional[object]]]:
        """Core decoder forward returning clamped `[B, T, C, H, W]` in `z.dtype`."""
        self._sync_scale_buffers(z.device, z.dtype)
        z = z.permute(0, 2, 1, 3, 4)
        z = z / self.inv_std_gpu + self.mean_gpu
        x = _fast_causal_conv3d(self._raw.conv2, z, None)

        iter_ = z.shape[2]
        outs = [
            self._decode_one_frame(x[:, :, i : i + 1, :, :], feat_cache)
            for i in range(iter_)
        ]
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        out = out.clamp_(-1.0, 1.0).permute(0, 2, 1, 3, 4).contiguous()
        return out, feat_cache

    def _forward_eager_fp32(
        self,
        z: torch.Tensor,
        feat_cache: List[Optional[object]],
    ) -> Tuple[torch.Tensor, List[Optional[object]]]:
        out, updated_cache = self._forward_core(z, feat_cache)
        return out.float(), updated_cache

    def _capture_graph(self, z: torch.Tensor, feat_cache: List[torch.Tensor]) -> None:
        device = z.device
        self._sync_scale_buffers(device, z.dtype)

        saved_seen = self._steady_seen
        self.invalidate_graph()
        self._steady_seen = saved_seen

        self._g_z = torch.empty(z.shape, dtype=z.dtype, device=device)
        self._g_z.copy_(z)
        self._g_in_cache = [c.detach().clone().contiguous() for c in feat_cache]

        cur_stream = torch.cuda.current_stream(device)
        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(cur_stream)
        with torch.cuda.stream(warmup_stream):
            for _ in range(2):
                # Warm up allocations/cuDNN/SDPA without mutating `self._g_in_cache`.
                _ = self._forward_core(self._g_z, list(self._g_in_cache))
        cur_stream.wait_stream(warmup_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            work_cache = list(self._g_in_cache)
            g_out, out_cache = self._forward_core(self._g_z, work_cache)
            for dst, src in zip(self._g_in_cache, out_cache):
                dst.copy_(src)

        self._graph = graph
        self._g_out = g_out
        self._g_out_cache = out_cache
        self._graph_key = (
            tuple(z.shape),
            z.dtype,
            device,
            tuple(tuple(c.shape) for c in feat_cache),
        )

    def _normalize_cache_args(self, feat_cache: tuple) -> List[Optional[object]]:
        if len(feat_cache) == 0:
            return [None] * self.cache_len
        if len(feat_cache) == 1 and isinstance(feat_cache[0], (list, tuple)):
            return list(feat_cache[0])
        return list(feat_cache)

    def _run_warmup_fallback(
        self,
        z: torch.Tensor,
        feat_cache_list: List[Optional[object]],
    ) -> Tuple[torch.Tensor, List[Optional[object]]]:
        if self._is_compiled:
            return self.vae_decoder(z, *feat_cache_list)
        return self._forward_eager_fp32(z, feat_cache_list)

    def forward(
        self,
        z: torch.Tensor,
        *feat_cache,
    ) -> Tuple[torch.Tensor, List[Optional[object]]]:
        feat_cache_list = self._normalize_cache_args(feat_cache)
        is_steady = self._is_steady_cache(feat_cache_list, z.device, z.dtype)

        if not is_steady:
            self._steady_seen = 0
            return self._run_warmup_fallback(z, feat_cache_list)

        if (not self.use_cuda_graph) or (not z.is_cuda):
            self._steady_seen += 1
            return self._run_warmup_fallback(z, feat_cache_list)

        if self._steady_seen < self._steady_warmup_target:
            self._steady_seen += 1
            return self._run_warmup_fallback(z, feat_cache_list)

        key = (
            tuple(z.shape),
            z.dtype,
            z.device,
            tuple(tuple(c.shape) for c in feat_cache_list),
        )
        just_captured = False
        if self._graph is None or self._graph_key != key:
            self._capture_graph(z, feat_cache_list)
            just_captured = True

        if not just_captured:
            self._g_z.copy_(z)
            for dst, src in zip(self._g_in_cache, feat_cache_list):
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)

        self._graph.replay()
        # Allocate caller-owned float32 output so subsequent replays never alias `videos`.
        out = (
            self._g_out.float()
            if self._g_out.dtype != torch.float32
            else self._g_out.clone()
        )
        return out, list(self._g_in_cache)
