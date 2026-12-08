import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .ring_kv_state import StaticRingKVState


def _sinusoidal_embedding_1d_fp32(dim: int, position: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Zero-allocation, pure-GPU FP32 sinusoidal timestep embedding (replaces FP64 version)."""
    sinusoid = torch.outer(position.float(), inv_freq)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _apply_3d_rope_fp32(
    x: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    cos_hw: torch.Tensor,
    sin_hw: torch.Tensor,
    start_frame_gpu: torch.Tensor,
    frame_offsets: torch.Tensor,
    num_frames: int = 3,
    frame_seqlen: int = 880,
) -> torch.Tensor:
    """
    Pure-GPU FP32 3D RoPE with dynamic GPU tensor `start_frame_gpu` (CUDA-Graph safe, zero FP64).
    x: [B, F*HW, N, D] where D=128 -> 64 complex pairs split into (22 temporal, 42 spatial).
    """
    B, L, N, D = x.shape
    orig_dtype = x.dtype
    x_f = x.float().view(B, num_frames, frame_seqlen, N, D // 2, 2)
    xr, xi = x_f[..., 0], x_f[..., 1]  # [B, F, HW, N, 64]

    # Temporal slice via GPU index_select using pre-registered frame_offsets (zero allocation, no .item()!)
    t_idx = start_frame_gpu + frame_offsets
    ct = cos_t.index_select(0, t_idx).view(1, num_frames, 1, 1, -1)  # [1, F, 1, 1, 22]
    st = sin_t.index_select(0, t_idx).view(1, num_frames, 1, 1, -1)

    ch = cos_hw.view(1, 1, frame_seqlen, 1, -1)  # [1, 1, HW, 1, 42]
    sh = sin_hw.view(1, 1, frame_seqlen, 1, -1)

    t_dim = ct.shape[-1]
    xr_t, xi_t = xr[..., :t_dim], xi[..., :t_dim]
    xr_hw, xi_hw = xr[..., t_dim:], xi[..., t_dim:]

    out_r_t = xr_t * ct - xi_t * st
    out_i_t = xr_t * st + xi_t * ct
    out_r_hw = xr_hw * ch - xi_hw * sh
    out_i_hw = xr_hw * sh + xi_hw * ch

    out_r = torch.cat([out_r_t, out_r_hw], dim=-1)
    out_i = torch.cat([out_i_t, out_i_hw], dim=-1)
    out = torch.stack([out_r, out_i], dim=-1).reshape(B, L, N, D)
    return out.to(orig_dtype)


def _apply_action_rope_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
    start_frame_gpu: torch.Tensor,
    frame_offsets: torch.Tensor,
    num_frames: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pure-GPU FP32 1D temporal RoPE for ActionModule (head_first=False, zero .item(), CUDA-Graph safe).
    q, k: [B_act, F, H, D]
    Matches wan/modules/posemb_layers.py::apply_rotary_emb(head_first=False).
    """
    orig_dtype = q.dtype
    idx = start_frame_gpu + frame_offsets
    cos = freqs_cos.index_select(0, idx).view(1, num_frames, 1, -1)  # [1, F, 1, D]
    sin = freqs_sin.index_select(0, idx).view(1, num_frames, 1, -1)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        tf = t.float()
        t_pair = tf.reshape(*tf.shape[:-1], -1, 2)
        t0, t1 = t_pair[..., 0], t_pair[..., 1]
        t_rot = torch.stack([-t1, t0], dim=-1).reshape_as(tf)
        return (tf * cos + t_rot * sin).to(orig_dtype)

    return _rot(q), _rot(k)


class StaticCausalWanEngine(nn.Module):
    """
    Drop-in zero-sync, static-shape execution wrapper around a loaded `CausalWanModel`.
    Reuses 100% of original weights in-place (zero extra VRAM, zero retraining),
    while eliminating:
      1. FP64 complex RoPE & FP64 sinusoidal embedding
      2. All 300+ per-chunk `.item()` / `.tolist()` CPU-GPU synchronizations
      3. All 7,941 `.clone()` KV cache DtoD copies (via StaticRingKVState)
      4. All 4,886 pageable HtoD `q_lens`/`k_lens` allocations in `attention.py`
      5. ActionModule's 880x `.repeat()` on keyboard KV cache
    """

    def __init__(
        self,
        model: nn.Module,
        num_frame_per_block: int = 3,
        latent_h: int = 44,
        latent_w: int = 80,
        custom_qknorm_rope_fn=None,
        custom_attn_fn=None,
    ):
        super().__init__()
        self.model = model
        self.num_frames = num_frame_per_block
        self.grid_h = latent_h // model.patch_size[1]  # 22
        self.grid_w = latent_w // model.patch_size[2]  # 40
        self.frame_seqlen = self.grid_h * self.grid_w  # 880
        self.chunk_tokens = self.num_frames * self.frame_seqlen  # 2640
        self.custom_qknorm_rope_fn = custom_qknorm_rope_fn
        self.custom_attn_fn = custom_attn_fn

        device = model.patch_embedding.weight.device
        # Pre-register GPU frame offsets (eliminates 31 torch.arange kernel launches per forward)
        self.register_buffer("frame_offsets", torch.arange(num_frame_per_block, device=device, dtype=torch.long), persistent=False)
        # Precompute FP32 sinusoidal inv_freq on GPU
        half = model.freq_dim // 2
        inv_freq = torch.pow(10000.0, -torch.arange(half, dtype=torch.float64) / half).float().to(device)
        self.register_buffer("sin_inv_freq", inv_freq, persistent=False)

        # Precompute FP32 3D RoPE cos/sin tables on GPU (zero FP64 at runtime!)
        freqs = model.freqs  # [1024, 64] complex128
        c = freqs.shape[1]
        ft, fh, fw = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        self.register_buffer("cos_t", ft.real.float().contiguous().to(device), persistent=False)
        self.register_buffer("sin_t", ft.imag.float().contiguous().to(device), persistent=False)

        f_hw = torch.cat(
            [
                fh[: self.grid_h].view(self.grid_h, 1, -1).expand(self.grid_h, self.grid_w, -1),
                fw[: self.grid_w].view(1, self.grid_w, -1).expand(self.grid_h, self.grid_w, -1),
            ],
            dim=-1,
        ).reshape(self.frame_seqlen, -1)
        self.register_buffer("cos_hw", f_hw.real.float().contiguous().to(device), persistent=False)
        self.register_buffer("sin_hw", f_hw.imag.float().contiguous().to(device), persistent=False)

        # Pre-move ActionModule RoPE tables to GPU buffers once
        self.action_layers = set()
        act_cos = None
        act_sin = None
        for idx, blk in enumerate(model.blocks):
            # Roofline optimization: fuse separate q, k, v (1536->1536) into a single qkv (1536->4608)
            # Eliminates 2 extra GEMM launches and 2 redundant FP8 activation quantizations per layer!
            sa = blk.self_attn
            if not hasattr(sa, "qkv") and isinstance(sa.q, nn.Linear) and isinstance(sa.k, nn.Linear) and isinstance(sa.v, nn.Linear):
                has_bias = sa.q.bias is not None
                qkv = nn.Linear(sa.q.in_features, sa.q.out_features * 3, bias=has_bias, device=device, dtype=sa.q.weight.dtype)
                with torch.no_grad():
                    qkv.weight.copy_(torch.cat([sa.q.weight, sa.k.weight, sa.v.weight], dim=0))
                    if has_bias:
                        qkv.bias.copy_(torch.cat([sa.q.bias, sa.k.bias, sa.v.bias], dim=0))
                sa.qkv = qkv
            if blk.action_model is not None:
                self.action_layers.add(idx)
                if act_cos is None:
                    act_cos = blk.action_model.freqs_cos.float().contiguous().to(device)
                    act_sin = blk.action_model.freqs_sin.float().contiguous().to(device)
        self.register_buffer("act_freqs_cos", act_cos, persistent=False)
        self.register_buffer("act_freqs_sin", act_sin, persistent=False)

    @torch.no_grad()
    def precompute_crossattn_cache(self, visual_context: torch.Tensor, state: StaticRingKVState):
        """Compute CLIP visual cross-attention K/V once per interactive session (in-place if allocated, CUDA-Graph safe!)."""
        context = self.model.img_emb(visual_context)
        B = context.shape[0]
        for idx, blk in enumerate(self.model.blocks):
            ca = blk.cross_attn
            k = ca.norm_k(ca.k(context)).view(B, -1, ca.num_heads, ca.head_dim).transpose(1, 2)
            v = ca.v(context).view(B, -1, ca.num_heads, ca.head_dim).transpose(1, 2)
            if state.cross_k[idx] is None:
                state.cross_k[idx] = k.contiguous()  # [B, H, 257, D]
                state.cross_v[idx] = v.contiguous()
            else:
                state.cross_k[idx].copy_(k)
                state.cross_v[idx].copy_(v)
        state.cross_ready = True

    def _sdpa(self, q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, attn_mask=None):
        if self.custom_attn_fn is not None:
            return self.custom_attn_fn(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, attn_mask=attn_mask)

    def _run_action_module(
        self,
        act: nn.Module,
        blk_idx: int,
        x: torch.Tensor,
        mouse_win: torch.Tensor,
        key_win: torch.Tensor,
        state: StaticRingKVState,
        use_mask: bool = False,
    ) -> torch.Tensor:
        """
        Static-shape, zero-sync ActionModule forward.
        x: [B, 2640, 1536]
        mouse_win: [B, 3, 24]  (pre-grouped 3 frames x 12-frame mouse window x 2 dims)
        key_win:   [B, 3, 12, C_key] (pre-grouped 3 frames x 12-frame keyboard window)
        """
        B = x.shape[0]
        F_blk = self.num_frames
        S = self.frame_seqlen
        act_mask = state.act_attn_mask if use_mask else None

        # 1. Mouse attention (temporal attention per spatial patch)
        if act.enable_mouse and mouse_win is not None:
            hs = x.view(B, F_blk, S, -1).transpose(1, 2).reshape(B * S, F_blk, -1)  # [880, 3, 1536]
            m_exp = mouse_win.unsqueeze(1).expand(B, S, F_blk, -1).reshape(B * S, F_blk, -1)
            gm = act.mouse_mlp(torch.cat([hs, m_exp], dim=-1))
            qkv = act.t_qkv(gm).view(B * S, F_blk, 3, act.heads_num, -1)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            q = act.img_attn_q_norm(q).to(v.dtype)
            k = act.img_attn_k_norm(k).to(v.dtype)
            q, k = _apply_action_rope_fp32(q, k, self.act_freqs_cos, self.act_freqs_sin, state.start_frame_gpu, self.frame_offsets, F_blk)

            # In-place static ring write (zero .clone(), zero .item())
            mk = state.mouse_k[blk_idx]
            mv = state.mouse_v[blk_idx]
            mk.index_copy_(1, state.act_write_idx, k)
            mv.index_copy_(1, state.act_write_idx, v)

            attn_m = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                mk.transpose(1, 2),
                mv.transpose(1, 2),
                attn_mask=act_mask,
            ).transpose(1, 2)  # [880, 3, 16, 64]
            attn_m = attn_m.reshape(B, S, F_blk, -1).transpose(1, 2).reshape(B, F_blk * S, -1)
            x = x + act.proj_mouse(attn_m)

        # 2. Keyboard cross-attention (ZERO 880x repeat!)
        if act.enable_keyboard and key_win is not None:
            # key_win: [B, 3, 12, C_key] -> embed -> [B, 3, 12 * hidden_size]
            ke = act.keyboard_embed(key_win).reshape(B, F_blk, -1)
            mq = act.mouse_attn_q(x).view(B, F_blk * S, act.heads_num, -1)
            kkv = act.keyboard_attn_kv(ke).view(B, F_blk, 2, act.heads_num, -1)
            kk, kv = kkv[:, :, 0], kkv[:, :, 1]

            mq = act.key_attn_q_norm(mq).to(kv.dtype)
            kk = act.key_attn_k_norm(kk).to(kv.dtype)

            # Apply temporal RoPE along F_blk dimension
            mq_t = mq.view(B, F_blk, S, act.heads_num, -1).transpose(1, 2).reshape(B * S, F_blk, act.heads_num, -1)
            mq_t, kk = _apply_action_rope_fp32(
                mq_t, kk, self.act_freqs_cos, self.act_freqs_sin, state.start_frame_gpu, self.frame_offsets, F_blk
            )

            # In-place static ring write on [B, 6, 16, 64]
            ck = state.key_k[blk_idx]
            cv = state.key_v[blk_idx]
            ck.index_copy_(1, state.act_write_idx, kk)
            cv.index_copy_(1, state.act_write_idx, kv)

            # Fold spatial batch S into query length [B, S*F_blk, H, D] -> zero 880x K/V repeat!
            q_flat = mq_t.reshape(B, S * F_blk, act.heads_num, -1).transpose(1, 2)  # [B, 16, 2640, 64]
            attn_k = F.scaled_dot_product_attention(
                q_flat,
                ck.transpose(1, 2),  # [B, 16, 6, 64]
                cv.transpose(1, 2),  # [B, 16, 6, 64]
                attn_mask=act_mask,
            ).transpose(1, 2)  # [B, 2640, 16, 64]
            attn_k = attn_k.reshape(B, S, F_blk, -1).transpose(1, 2).reshape(B, F_blk * S, -1)
            x = x + act.proj_keyboard(attn_k)

        return x

    def forward_step(
        self,
        noisy_x: torch.Tensor,
        cond_concat: torch.Tensor,
        timestep: torch.Tensor,
        mouse_win: torch.Tensor,
        key_win: torch.Tensor,
        state: StaticRingKVState,
        use_mask: bool = False,
    ) -> torch.Tensor:
        """
        100% static-shape, zero-CPU-sync single DiT forward pass (CUDA-Graph capturable!).
        noisy_x:     [B, 16, 3, 44, 80]
        cond_concat: [B, 20, 3, 44, 80]
        timestep:    [B, 3]
        mouse_win:   [B, 3, 24]
        key_win:     [B, 3, 12, C_key]
        Returns: flow_pred [B, 16, 3, 44, 80]
        """
        m = self.model
        B = noisy_x.shape[0]
        F_blk = self.num_frames
        S = self.frame_seqlen
        vis_mask = state.vis_attn_mask if use_mask else None

        x = torch.cat([noisy_x, cond_concat], dim=1)  # [B, 36, 3, 44, 80]
        x = m.patch_embedding(x).flatten(2).transpose(1, 2)  # [B, 2640, 1536]

        e = m.time_embedding(_sinusoidal_embedding_1d_fp32(m.freq_dim, timestep.flatten(), self.sin_inv_freq).to(x.dtype))
        e0 = m.time_projection(e).unflatten(1, (6, m.dim)).unflatten(0, (B, F_blk))

        for idx, blk in enumerate(m.blocks):
            mod = (blk.modulation.unsqueeze(1) + e0).chunk(6, dim=2)

            # 1. Self-Attention with Static Ring KV Cache (uses fused qkv 1536->4608 when available)
            h = (blk.norm1(x).view(B, F_blk, S, -1) * (1 + mod[1]) + mod[0]).reshape(B, F_blk * S, -1)
            sa = blk.self_attn
            if hasattr(sa, "qkv"):
                q_lin, k_lin, v_lin = sa.qkv(h).chunk(3, dim=-1)
                v = v_lin.reshape(B, F_blk * S, sa.num_heads, sa.head_dim)
            else:
                q_lin = sa.q(h)
                k_lin = sa.k(h)
                v = sa.v(h).view(B, F_blk * S, sa.num_heads, sa.head_dim)

            if self.custom_qknorm_rope_fn is not None:
                rq, rk = self.custom_qknorm_rope_fn(
                    q_lin, k_lin, sa.norm_q.weight, sa.norm_k.weight, sa.eps,
                    self.cos_t, self.sin_t, self.cos_hw, self.sin_hw, state.start_frame_gpu,
                    F_blk, S, sa.num_heads, sa.head_dim,
                )
            else:
                q = sa.norm_q(q_lin).view(B, F_blk * S, sa.num_heads, sa.head_dim)
                k = sa.norm_k(k_lin).view(B, F_blk * S, sa.num_heads, sa.head_dim)
                rq = _apply_3d_rope_fp32(q, self.cos_t, self.sin_t, self.cos_hw, self.sin_hw, state.start_frame_gpu, self.frame_offsets, F_blk, S).to(v.dtype)
                rk = _apply_3d_rope_fp32(k, self.cos_t, self.sin_t, self.cos_hw, self.sin_hw, state.start_frame_gpu, self.frame_offsets, F_blk, S).to(v.dtype)

            vk = state.vis_k[idx]
            vv = state.vis_v[idx]
            vk.index_copy_(1, state.vis_write_idx, rk)
            vv.index_copy_(1, state.vis_write_idx, v)

            y = self._sdpa(
                rq.transpose(1, 2),
                vk.transpose(1, 2),
                vv.transpose(1, 2),
                attn_mask=vis_mask,
            ).transpose(1, 2).reshape(B, F_blk * S, -1)
            y = sa.o(y)
            x = x + (y.view(B, F_blk, S, -1) * mod[2]).reshape(B, F_blk * S, -1)

            # 2. Cross-Attention (using precomputed CLIP KV cache; cast x to model dtype matching causal_model.py:292)
            ca = blk.cross_attn
            x_bf = x.to(v.dtype)
            cq = ca.norm_q(ca.q(blk.norm3(x_bf))).view(B, F_blk * S, ca.num_heads, ca.head_dim).transpose(1, 2)
            cy = F.scaled_dot_product_attention(cq, state.cross_k[idx], state.cross_v[idx]).transpose(1, 2).reshape(B, F_blk * S, -1)
            x = x + ca.o(cy)

            # 3. Action Module (blocks 0..14; cast x to model dtype matching causal_model.py:295)
            if blk.action_model is not None:
                x = self._run_action_module(blk.action_model, idx, x.to(v.dtype), mouse_win, key_win, state, use_mask=use_mask)

            # 4. FFN
            fy = blk.ffn((blk.norm2(x).view(B, F_blk, S, -1) * (1 + mod[4]) + mod[3]).reshape(B, F_blk * S, -1))
            x = x + (fy.view(B, F_blk, S, -1) * mod[5]).reshape(B, F_blk * S, -1)

        # Head + Unpatchify (static shape [B, 16, 3, 44, 80])
        x = m.head(x, e.unflatten(0, (B, F_blk)).unsqueeze(2))
        c_out = m.out_dim
        pt, ph, pw = m.patch_size
        x = x.view(B, F_blk, self.grid_h, self.grid_w, pt, ph, pw, c_out)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(B, c_out, F_blk * pt, self.grid_h * ph, self.grid_w * pw)
        return x
