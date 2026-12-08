"""
Lightweight streaming VAE decoder wrappers matching Matrix-Game 2.0's
`VAEDecoderWrapper.forward(z, *feat_cache)` contract:

  - Input `z`: `[B, T, 16, H, W]` (`NTCHW`, raw DiT output before mean/std
    unnormalization; steady-state `T=3, H=44, W=80`).
  - `*feat_cache`: unpacked list of cache items (`len == 0` or `feat_cache[0] is None`
    triggers stream reset / Chunk 0 initialization).
  - Output: `(out, new_cache)` where `out` is `[B, T_rgb, 3, H*8, W*8]`
    `torch.float32` clamped to `[-1.0, 1.0]` (`T_rgb=9` on Chunk 0, `T_rgb=12` on Chunks 1+).
  - Attribute `cache_len: int` for `vae_cache = [None] * decoder.cache_len`.

Backends provided:
  1. `StreamingLightTAEDecoder` — wraps `madebyollin/taehv` (`TAEHV` + `StreamingTAEHV`)
     for `lighttaew2_1.safetensors` (`need_scaled=True`) and `taew2_1.safetensors`
     (`need_scaled=False`).
  2. `resolve_lightweight_vae_paths` — auto-discovers weights and cloned repo
     directories from explicit arguments, environment variables, or standard
     `models/lightweight_vae` paths.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


# Exact Wan2.1 / Matrix-Game 2.0 16-channel latent unnormalization constants.
WAN21_MEAN: Tuple[float, ...] = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
WAN21_STD: Tuple[float, ...] = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)

_BACKEND_CKPT_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "lighttae": ("lighttaew2_1.safetensors",),
    "taew2_1": ("taew2_1.safetensors",),
}


# ---------------------------------------------------------------------------
# Path discovery & dynamic import helpers
# ---------------------------------------------------------------------------

def _candidate_base_dirs() -> List[Path]:
    candidates: List[Path] = []
    for env_key in ("SWE_LIGHTWEIGHT_VAE_DIR", "LIGHTWEIGHT_VAE_DIR"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))

    for rel in (
        Path("models") / "lightweight_vae",
        Path("..") / "models" / "lightweight_vae",
        Path("..") / ".." / "models" / "lightweight_vae",
    ):
        candidates.append(rel)

    here = Path(__file__).resolve()
    for parent_idx in (1, 2, 3):
        if parent_idx < len(here.parents):
            candidates.append(here.parents[parent_idx] / "models" / "lightweight_vae")

    seen = set()
    unique: List[Path] = []
    for cand in candidates:
        resolved = str(cand.resolve()) if cand.exists() else str(cand)
        if resolved not in seen:
            seen.add(resolved)
            unique.append(cand)
    return unique


def _first_existing_file(
    explicit: Optional[str],
    env_keys: Sequence[str],
    base_dirs: Sequence[Path],
    filenames: Sequence[str],
) -> Optional[str]:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        if p.is_dir():
            for fn in filenames:
                sub = p / fn
                if sub.is_file():
                    return str(sub)
        return str(p)

    for key in env_keys:
        val = os.environ.get(key)
        if val:
            p = Path(val)
            if p.is_file():
                return str(p)
            if p.is_dir():
                for fn in filenames:
                    sub = p / fn
                    if sub.is_file():
                        return str(sub)

    for base in base_dirs:
        for fn in filenames:
            cand = base / fn
            if cand.is_file():
                return str(cand)
    return None


def _first_existing_repo(
    explicit: Optional[str],
    env_keys: Sequence[str],
    base_dirs: Sequence[Path],
    repo_name: str,
    marker_rel: str,
) -> Optional[str]:
    if explicit:
        return str(Path(explicit))

    for key in env_keys:
        val = os.environ.get(key)
        if val and (Path(val) / marker_rel).exists():
            return str(Path(val))

    for base in base_dirs:
        for cand in (base / "repos" / repo_name, base / repo_name, base.parent / repo_name):
            if (cand / marker_rel).exists():
                return str(cand)
    return None


def resolve_lightweight_vae_paths(
    vae_backend: str,
    vae_ckpt_path: Optional[str] = None,
    taehv_repo_dir: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Resolve the external TAEHV repository and checkpoint, without downloading."""
    backend = (vae_backend or "wan21").lower().strip()
    if backend in ("wan21", "fast_wan21"):
        return {"vae_backend": backend, "vae_ckpt_path": vae_ckpt_path,
                "taehv_repo_dir": taehv_repo_dir}
    if backend not in _BACKEND_CKPT_CANDIDATES:
        raise ValueError(f"Unsupported tiny decoder backend: {backend!r}")
    base_dirs = _candidate_base_dirs()
    return {
        "vae_backend": backend,
        "vae_ckpt_path": _first_existing_file(
            vae_ckpt_path, ("SWE_VAE_CKPT_PATH",), base_dirs,
            _BACKEND_CKPT_CANDIDATES[backend]),
        "taehv_repo_dir": _first_existing_repo(
            taehv_repo_dir, ("SWE_TAEHV_REPO_DIR", "TAEHV_REPO_DIR"),
            base_dirs, repo_name="taehv", marker_rel="taehv.py"),
    }


def _prepend_sys_path(path: Optional[str]) -> None:
    if not path:
        return
    import sys

    abs_p = os.path.abspath(path)
    if abs_p not in sys.path:
        sys.path.insert(0, abs_p)


def _import_taehv_module(taehv_repo_dir: Optional[str]):
    _prepend_sys_path(taehv_repo_dir)
    try:
        mod = importlib.import_module("taehv")
        if hasattr(mod, "StreamingTAEHV"):
            return mod
    except ImportError:
        mod = None

    if taehv_repo_dir:
        taehv_py = os.path.join(os.path.abspath(taehv_repo_dir), "taehv.py")
        if os.path.isfile(taehv_py):
            spec = importlib.util.spec_from_file_location("taehv_upstream", taehv_py)
            if spec is not None and spec.loader is not None:
                loaded = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loaded)
                if hasattr(loaded, "StreamingTAEHV"):
                    return loaded

    raise ImportError(
        "Could not import `taehv` with `StreamingTAEHV`. "
        "Pass `taehv_repo_dir` pointing to the `madebyollin/taehv` clone "
        "(e.g. `models/lightweight_vae/repos/taehv`)."
    )


def _normalize_cache_args(feat_cache: tuple) -> List[Optional[Any]]:
    if len(feat_cache) == 0:
        return []
    if len(feat_cache) == 1 and isinstance(feat_cache[0], (list, tuple)):
        return list(feat_cache[0])
    return list(feat_cache)


# ---------------------------------------------------------------------------
# Class 1: StreamingLightTAEDecoder (madebyollin/taehv)
# ---------------------------------------------------------------------------

class StreamingLightTAEDecoder(nn.Module):
    """
    Drop-in Matrix-Game 2.0 streaming decoder wrapping `madebyollin/taehv`
    (`TAEHV` + `StreamingTAEHV`).

    Matches `VAEDecoderWrapper.forward(z, *feat_cache)` contract:
      - `z`: `[B, T, 16, H, W]` (`NTCHW`, raw DiT latent before mean/std scaling)
      - Resets streaming state when `len(feat_cache) == 0` or `feat_cache[0] is None`
      - Returns `(out, ["active"])` where `out` is `[B, T_rgb, 3, H*8, W*8]`
        `torch.float32` clamped to `[-1.0, 1.0]`.
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        taehv_repo_dir: Optional[str] = None,
        need_scaled: bool = True,
        mean: Optional[Sequence[float] | torch.Tensor] = None,
        std: Optional[Sequence[float] | torch.Tensor] = None,
        dtype: torch.dtype = torch.bfloat16,
        arch_name: str = "taew2_1",
        device: Optional[Union[str, torch.device]] = None,
    ):
        super().__init__()
        backend_name = "lighttae" if need_scaled else "taew2_1"
        resolved = resolve_lightweight_vae_paths(
            backend_name,
            vae_ckpt_path=ckpt_path,
            taehv_repo_dir=taehv_repo_dir,
        )
        resolved_ckpt = resolved["vae_ckpt_path"]
        resolved_repo = resolved["taehv_repo_dir"]
        if not resolved_ckpt or not os.path.isfile(resolved_ckpt):
            raise FileNotFoundError(
                f"TAEHV checkpoint not found for backend={backend_name!r}: {resolved_ckpt!r}"
            )

        taehv_mod = _import_taehv_module(resolved_repo)
        self.taehv = taehv_mod.TAEHV(checkpoint_path=resolved_ckpt, arch_name=arch_name)
        if device is not None:
            self.taehv.to(device=device, dtype=dtype).eval()
        else:
            self.taehv.to(dtype=dtype).eval()
        self.taehv.requires_grad_(False)

        streaming = taehv_mod.StreamingTAEHV(self.taehv)
        # Avoid registering `self.taehv` twice if upstream StreamingTAEHV inherits nn.Module.
        if isinstance(streaming, nn.Module):
            object.__setattr__(self, "streaming", streaming)
        else:
            self.streaming = streaming
        object.__setattr__(self, "_taehv_mod", taehv_mod)

        self.need_scaled = bool(need_scaled)
        self.arch_name = arch_name
        self.cache_len = 1

        mean_src = WAN21_MEAN if mean is None else mean
        std_src = WAN21_STD if std is None else std
        buf_device = device if device is not None else torch.device("cpu")
        mean_buf = torch.as_tensor(mean_src, dtype=dtype).detach().clone().to(buf_device).reshape(16).contiguous()
        std_buf = torch.as_tensor(std_src, dtype=dtype).detach().clone().to(buf_device).reshape(16).contiguous()
        self.register_buffer("mean", mean_buf)
        self.register_buffer("std", std_buf)

    def _reset_streaming(self) -> None:
        if hasattr(self.streaming, "reset"):
            self.streaming.reset()
        else:
            streaming = self._taehv_mod.StreamingTAEHV(self.taehv)
            if isinstance(streaming, nn.Module):
                object.__setattr__(self, "streaming", streaming)
            else:
                self.streaming = streaming

    @torch.no_grad()
    def forward(
        self,
        z: torch.Tensor,
        *feat_cache,
    ) -> Tuple[torch.Tensor, List[str]]:
        cache_items = _normalize_cache_args(feat_cache)
        if len(cache_items) == 0 or cache_items[0] is None:
            self._reset_streaming()

        dec_param = next(self.taehv.decoder.parameters(), None)
        target_device = dec_param.device if dec_param is not None else z.device
        target_dtype = dec_param.dtype if dec_param is not None else z.dtype

        z_in = z.to(device=target_device, dtype=target_dtype).contiguous()
        if self.need_scaled:
            if self.mean.device != target_device or self.mean.dtype != target_dtype:
                self.mean = self.mean.to(device=target_device, dtype=target_dtype)
                self.std = self.std.to(device=target_device, dtype=target_dtype)
            z_in = z_in * self.std.view(1, 1, 16, 1, 1) + self.mean.view(1, 1, 16, 1, 1)

        outs: List[torch.Tensor] = []
        first = self.streaming.decode(z_in)
        if first is not None:
            outs.append(first)
        while (frame := self.streaming.decode()) is not None:
            outs.append(frame)

        if not outs:
            raise RuntimeError(
                f"StreamingTAEHV yielded 0 frames for latent chunk of shape {tuple(z_in.shape)}."
            )

        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        out = out.float().mul(2.0).sub_(1.0).clamp_(-1.0, 1.0)
        return out, ["active"]


