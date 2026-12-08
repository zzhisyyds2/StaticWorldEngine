import time
from typing import Optional
import torch
import torch.nn.functional as F
from einops import rearrange
from StaticWorldEngine.core.ring_kv_state import StaticRingKVState
from StaticWorldEngine.core.static_wan_model import StaticCausalWanEngine

def pregroup_actions_for_chunk(mouse_cond: torch.Tensor, keyboard_cond: torch.Tensor, chunk_idx: int, num_frame_per_block: int=3, vae_ratio: int=4, windows_size: int=3):
    """
    Pre-slice exact 12-frame action windows for 1 chunk (3 latent frames) on GPU
    without Python list comprehensions inside the 15 ActionModule layers.
    Matches action_module.py lines 219-233 & 336-346 bit-for-bit.
    """
    pad_t = vae_ratio * windows_size
    start_f = chunk_idx * num_frame_per_block
    end_rgb = 1 + vae_ratio * (start_f + num_frame_per_block - 1)

    def _slice_one(cond):
        if cond is None:
            return None
        c = cond[:, :end_rgb, :]
        pad = c[:, 0:1, :].expand(-1, pad_t, -1)
        c_pad = torch.cat([pad, c], dim=1)
        n_feats = (end_rgb - 1) // vae_ratio + 1
        tail = c_pad[:, vae_ratio * (n_feats - num_frame_per_block - windows_size) + pad_t:, :]
        grp = torch.stack([tail[:, vae_ratio * (i - windows_size) + pad_t:i * vae_ratio + pad_t, :] for i in range(num_frame_per_block)], dim=1)
        return grp
    m_grp = _slice_one(mouse_cond)
    if m_grp is not None:
        m_grp = m_grp.reshape(m_grp.shape[0], num_frame_per_block, -1)
    k_grp = _slice_one(keyboard_cond)
    return (m_grp, k_grp)

class StaticStreamRunner:
    """
    Unified high-performance streaming world-model runner (all audit C1-C5 & M1-M4 fixes applied):
      - V1: StaticRingKVState + Zero-Sync Backbone + O(1) Init (strict numerical parity)
      - V2: + Custom Triton Fused QKNorm+RoPE + Full-Model CUDA Graph (steady-state chunks >= 1)
      - V3: + Hardware-Optimal Quantization (FP8 on sm_89+, INT8 on sm_80)
      - V4: + Dual-Stream Async 3D VAE (DiT || VAE overlap with record_stream) + Optional 2-Step Fast Denoising
    """

    def __init__(self, pipeline, vae_encoder, use_triton_rope: bool=False, use_cuda_graph: bool=False, use_async_vae='auto', fast_2step: bool=False, use_sage_attn: bool=False, use_fast_vae: bool=False, vae_backend: str='wan21', vae_ckpt_path: Optional[str]=None, taehv_repo_dir: Optional[str]=None):
        self.pipeline = pipeline
        self.vae_encoder = vae_encoder
        self.scheduler = pipeline.scheduler
        full_steps = [float(x) for x in pipeline.denoising_step_list]
        self.denoising_step_list = [full_steps[0], full_steps[-1]] if fast_2step and len(full_steps) >= 3 else full_steps
        self.context_noise = float(getattr(pipeline.args, 'context_noise', 0.0))
        self.num_frame_per_block = pipeline.num_frame_per_block
        self.device = next(pipeline.generator.model.parameters()).device
        self.dtype = next(pipeline.generator.model.parameters()).dtype
        backend = (vae_backend or 'wan21').lower().strip()
        if use_fast_vae and backend == 'wan21':
            backend = 'fast_wan21'
        self.vae_backend = backend
        self.vae_decoder = self._init_vae_decoder(pipeline.vae_decoder, backend=backend, vae_ckpt_path=vae_ckpt_path, taehv_repo_dir=taehv_repo_dir)
        self.vae_cache_len = self._resolve_vae_cache_len(self.vae_decoder)
        self.use_cuda_graph = use_cuda_graph
        if use_async_vae == 'auto':
            sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
            self.use_async_vae = sm_count >= 80
        else:
            self.use_async_vae = bool(use_async_vae)
        self.fast_2step = fast_2step
        qknorm_rope_fn = None
        if use_triton_rope:
            from StaticWorldEngine.kernels.triton_qknorm_rope import fused_qknorm_3d_rope
            qknorm_rope_fn = fused_qknorm_3d_rope
        custom_attn_fn = None
        if use_sage_attn:
            try:
                from sageattention import sageattn

                def _sage_sdpa(q, k, v, attn_mask=None):
                    if attn_mask is not None:
                        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                    return sageattn(q, k, v, tensor_layout='HND', is_causal=False)
                custom_attn_fn = _sage_sdpa
                print('[Runner] Enabled SageAttention2 backend for steady-state self-attention.', flush=True)
            except Exception as e:
                print(f'[Runner] SageAttention unavailable ({e}); using FlashAttention SDPA.', flush=True)
        self.engine = StaticCausalWanEngine(pipeline.generator.model, num_frame_per_block=self.num_frame_per_block, custom_qknorm_rope_fn=qknorm_rope_fn, custom_attn_fn=custom_attn_fn).to(self.device)
        self.state = StaticRingKVState(num_layers=pipeline.generator.model.num_layers, action_layers=self.engine.action_layers, batch_size=1, num_frame_per_block=self.num_frame_per_block, local_attn_size=pipeline.generator.model.local_attn_size, dtype=self.dtype, device=self.device)
        sched_ts = self.scheduler.timesteps.double().to(self.device)
        sched_sig = self.scheduler.sigmas.double().to(self.device)
        self.step_sigmas = {}
        self.step_ts_tensors = {}
        for ts_val in list(self.denoising_step_list) + [self.context_noise]:
            idx = torch.argmin((sched_ts - ts_val).abs())
            self.step_sigmas[ts_val] = sched_sig[idx].float().view(1, 1, 1, 1, 1)
            self.step_ts_tensors[ts_val] = torch.full((1, self.num_frame_per_block), ts_val, device=self.device, dtype=torch.float32)
        self.dit_stream = torch.cuda.current_stream(self.device)
        self.vae_stream = torch.cuda.Stream(device=self.device) if self.use_async_vae else self.dit_stream
        self._graph = None
        self._g_inputs = None
        self._g_output = None

    def _init_vae_decoder(self, pipeline_vae_decoder, backend: str, vae_ckpt_path: Optional[str]=None, taehv_repo_dir: Optional[str]=None):
        """Instantiate the configured streaming VAE decoder backend."""
        if backend == 'wan21':
            return pipeline_vae_decoder
        if backend == 'fast_wan21':
            from StaticWorldEngine.kernels.fast_vae_decoder import FastStaticVAEDecoder
            return FastStaticVAEDecoder(pipeline_vae_decoder, use_cuda_graph=True)
        if backend in ('lighttae', 'taew2_1'):
            from StaticWorldEngine.kernels.lightweight_vae import StreamingLightTAEDecoder, resolve_lightweight_vae_paths
            raw_vae = getattr(pipeline_vae_decoder, '_orig_mod', pipeline_vae_decoder) if pipeline_vae_decoder is not None else None
            vae_mean = getattr(raw_vae, 'mean', None) if raw_vae is not None else None
            vae_std = getattr(raw_vae, 'std', None) if raw_vae is not None else None
            paths = resolve_lightweight_vae_paths(backend, vae_ckpt_path=vae_ckpt_path, taehv_repo_dir=taehv_repo_dir)
            return StreamingLightTAEDecoder(ckpt_path=paths['vae_ckpt_path'], taehv_repo_dir=paths['taehv_repo_dir'], need_scaled=backend == 'lighttae', mean=vae_mean, std=vae_std, dtype=torch.bfloat16, arch_name='taew2_1', device=self.device)
        raise ValueError(f"Unsupported vae_backend={backend!r}. Expected one of: 'wan21', 'fast_wan21', 'lighttae', 'taew2_1'.")

    @staticmethod
    def _resolve_vae_cache_len(vae_decoder) -> int:
        if hasattr(vae_decoder, 'cache_len'):
            return int(vae_decoder.cache_len)
        try:
            from pipeline.causal_inference import ZERO_VAE_CACHE
            return len(ZERO_VAE_CACHE)
        except ImportError:
            try:
                from demo_utils.constant import ZERO_VAE_CACHE
                return len(ZERO_VAE_CACHE)
            except ImportError:
                return 32

    @torch.no_grad()
    def encode_initial_image_o1(self, image_tensor: torch.Tensor, warmup_latent_frames: int=12):
        """
        O(1) constant-time session initialization (replaces O(T) full zero-video VAE encode).
        Audit M2 fix: encodes `warmup_latent_frames` (12 latent frames = 45 RGB frames) so causal 3D
        conv transients decay, returning exact chunk-0 `cond_concat_0` and converged steady-state
        `cond_concat_rest` (repeating the last converged latent frame across 3 slots).
        """
        tiler_kwargs = {'tiled': True, 'tile_size': [44, 80], 'tile_stride': [23, 38]}
        pad_rgb = torch.zeros_like(image_tensor).repeat(1, 1, 4 * (warmup_latent_frames - 1), 1, 1)
        img_cond = torch.cat([image_tensor, pad_rgb], dim=2)
        lat = self.vae_encoder.encode(img_cond, device=self.device, **tiler_kwargs).to(self.device)
        mask = torch.ones_like(lat)
        mask[:, :, 1:] = 0
        cond_all = torch.cat([mask[:, :4], lat], dim=1).to(device=self.device, dtype=self.dtype)
        visual_context = self.vae_encoder.clip.encode_video(image_tensor).to(device=self.device, dtype=self.dtype)
        cond_0 = cond_all[:, :, :3].contiguous()
        cond_rest = cond_all[:, :, -1:].expand(-1, -1, 3, -1, -1).contiguous()
        return (cond_0, cond_rest, visual_context)

    def _capture_graph(self, noisy_x, cond_c, ts_tensor, mouse_win, key_win):
        """Capture 100% static 30-layer DiT forward into a single CUDA Graph (Audit C5: handles None)."""
        self._g_inputs = {'noisy_x': noisy_x.clone(), 'cond_c': cond_c.clone(), 'ts': ts_tensor.clone(), 'mouse': mouse_win.clone() if mouse_win is not None else None, 'key': key_win.clone() if key_win is not None else None}
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self.engine.forward_step(self._g_inputs['noisy_x'], self._g_inputs['cond_c'], self._g_inputs['ts'], self._g_inputs['mouse'], self._g_inputs['key'], self.state, use_mask=False)
        torch.cuda.current_stream(self.device).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._g_output = self.engine.forward_step(self._g_inputs['noisy_x'], self._g_inputs['cond_c'], self._g_inputs['ts'], self._g_inputs['mouse'], self._g_inputs['key'], self.state, use_mask=False)
        self._graph = g

    def _run_dit_step(self, noisy_x, cond_c, ts_tensor, mouse_win, key_win, use_mask: bool):
        if self.use_cuda_graph and (not use_mask):
            if self._graph is None:
                self._capture_graph(noisy_x, cond_c, ts_tensor, mouse_win, key_win)
            self._g_inputs['noisy_x'].copy_(noisy_x)
            self._g_inputs['cond_c'].copy_(cond_c)
            self._g_inputs['ts'].copy_(ts_tensor)
            if mouse_win is not None:
                self._g_inputs['mouse'].copy_(mouse_win)
            if key_win is not None:
                self._g_inputs['key'].copy_(key_win)
            self._graph.replay()
            return self._g_output
        return self.engine.forward_step(noisy_x, cond_c, ts_tensor, mouse_win, key_win, self.state, use_mask=use_mask)

    @torch.no_grad()
    def run_stream(self, noise, cond_concat_0, cond_concat_rest, visual_context, mouse_cond, keyboard_cond, cond_concat_exact=None):
        """
        Run full streaming generation and return (videos_list, timing_breakdown_dict).
        If `cond_concat_exact` is provided, uses exact per-chunk cond_concat (for strict bit-level V1 parity test);
        otherwise uses O(1) `(cond_concat_0, cond_concat_rest)` for infinite-horizon streaming.
        """
        B, C, num_frames, H, W = noise.shape
        num_blocks = num_frames // self.num_frame_per_block
        self.state.reset()
        self.engine.precompute_crossattn_cache(visual_context, self.state)
        vae_cache = [None] * self.vae_cache_len
        videos = []
        pending_vae = None
        ev_dit, ev_kv, ev_vae = ([], [], [])
        t_total_s = torch.cuda.Event(enable_timing=True)
        t_total_e = torch.cuda.Event(enable_timing=True)
        t_total_s.record()
        for blk_i in range(num_blocks):
            use_mask = blk_i == 0
            if cond_concat_exact is not None:
                cond_c = cond_concat_exact[:, :, blk_i * 3:(blk_i + 1) * 3]
            else:
                cond_c = cond_concat_0 if blk_i == 0 else cond_concat_rest
            m_win, k_win = pregroup_actions_for_chunk(mouse_cond, keyboard_cond, blk_i, self.num_frame_per_block)
            self.state.set_chunk(blk_i)
            noisy_input = noise[:, :, blk_i * 3:(blk_i + 1) * 3]
            for step_idx, cur_ts in enumerate(self.denoising_step_list):
                ts_tensor = self.step_ts_tensors[cur_ts]
                s_e = torch.cuda.Event(enable_timing=True)
                e_e = torch.cuda.Event(enable_timing=True)
                s_e.record()
                flow_pred = self._run_dit_step(noisy_input, cond_c, ts_tensor, m_win, k_win, use_mask=use_mask)
                sigma = self.step_sigmas[cur_ts]
                denoised_pred = (noisy_input.float() - sigma * flow_pred.float()).to(self.dtype)
                e_e.record()
                ev_dit.append((s_e, e_e))
                if step_idx < len(self.denoising_step_list) - 1:
                    next_ts = self.denoising_step_list[step_idx + 1]
                    noisy_input = self.scheduler.add_noise(rearrange(denoised_pred, 'b c f h w -> (b f) c h w'), torch.randn_like(rearrange(denoised_pred, 'b c f h w -> (b f) c h w')), torch.full((B * self.num_frame_per_block,), next_ts, device=self.device, dtype=torch.float32))
                    noisy_input = rearrange(noisy_input, '(b f) c h w -> b c f h w', b=B)
            if pending_vae is not None:
                self.dit_stream.wait_stream(self.vae_stream)
                pending_vae.record_stream(self.dit_stream)
                videos.append(pending_vae)
                pending_vae = None
            vae_in = denoised_pred.transpose(1, 2)
            if self.vae_backend in ('wan21', 'fast_wan21'):
                vae_in = vae_in.half()
            ready_ev = torch.cuda.Event()
            ready_ev.record(self.dit_stream)
            with torch.cuda.stream(self.vae_stream):
                self.vae_stream.wait_event(ready_ev)
                if self.use_async_vae:
                    vae_in.record_stream(self.vae_stream)
                vs = torch.cuda.Event(enable_timing=True)
                ve = torch.cuda.Event(enable_timing=True)
                vs.record(self.vae_stream)
                vid_chunk, vae_cache = self.vae_decoder(vae_in, *vae_cache)
                ve.record(self.vae_stream)
                ev_vae.append((vs, ve))
                if self.use_async_vae:
                    pending_vae = vid_chunk
                else:
                    videos.append(vid_chunk)
            ctx_ts = self.step_ts_tensors[self.context_noise]
            ks = torch.cuda.Event(enable_timing=True)
            ke = torch.cuda.Event(enable_timing=True)
            ks.record()
            _ = self._run_dit_step(denoised_pred, cond_c, ctx_ts, m_win, k_win, use_mask=use_mask)
            ke.record()
            ev_kv.append((ks, ke))
        if pending_vae is not None:
            self.dit_stream.wait_stream(self.vae_stream)
            pending_vae.record_stream(self.dit_stream)
            videos.append(pending_vae)
        t_total_e.record()
        torch.cuda.synchronize()
        total_ms = t_total_s.elapsed_time(t_total_e)
        dit_ms = sum((s.elapsed_time(e) for s, e in ev_dit))
        kv_ms = sum((s.elapsed_time(e) for s, e in ev_kv))
        vae_ms = sum((s.elapsed_time(e) for s, e in ev_vae))
        rgb_frames = 1 + 4 * (num_frames - 1)
        return (videos, {'total_ms': round(total_ms, 1), 'fps': round(rgb_frames / (total_ms / 1000.0), 2), 'dit_denoise_ms': round(dit_ms, 1), 'kv_refresh_ms': round(kv_ms, 1), 'vae_decode_ms': round(vae_ms, 1)})
