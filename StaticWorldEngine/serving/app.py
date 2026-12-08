"""
FastAPI + WebSocket real-time streaming world-model server for StaticWorldEngine.

Features:
  - Loads StaticStreamRunner once into GPU VRAM and streams 3-latent-frame chunks
    (12 RGB frames steady-state) encoded as JPEG over binary WebSocket packets.
  - Accepts live JSON action packets over /ws:
      {"w": bool, "a": bool, "s": bool, "d": bool, "dx": float, "dy": float}
    and optional reset packets: {"type": "reset"}.
  - Binary WebSocket framing (zero base64 overhead):
      [4-byte big-endian uint32 header_len][UTF-8 JSON telemetry header][JPEG bytes]
  - Supports `--mock` mode so the full server + WebSocket UI can be smoke-tested
    locally on CPU without PyTorch/CUDA or model checkpoints.

Usage (CPU mock mode):
    python -m StaticWorldEngine.serving.app --mock --port 8000

Usage (GPU real-time world model via CLI):
    python -m StaticWorldEngine.serving.app \\
        --mg2-dir /path/to/Matrix-Game-2 \\
        --weights-dir /path/to/weights \\
        --stage v4 --port 8000

Usage (GPU real-time world model via uvicorn + env vars):
    SWE_MG2_DIR=/path/to/Matrix-Game-2 SWE_WEIGHTS_DIR=/path/to/weights \\
        uvicorn StaticWorldEngine.serving.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations
import argparse
import asyncio
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from typing import Any, List, Optional, Tuple
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
import numpy as np
from PIL import Image, ImageDraw
import uvicorn
STATIC_DIR = Path(__file__).resolve().parent / 'static'
INDEX_HTML_PATH = STATIC_DIR / 'index.html'
FRAME_W = 640
FRAME_H = 352

@dataclass
class ActionState:
    w: bool = False
    a: bool = False
    s: bool = False
    d: bool = False
    dx: float = 0.0
    dy: float = 0.0

    def update_from_dict(self, payload: dict) -> None:
        if 'w' in payload:
            self.w = bool(payload['w'])
        if 'a' in payload:
            self.a = bool(payload['a'])
        if 's' in payload:
            self.s = bool(payload['s'])
        if 'd' in payload:
            self.d = bool(payload['d'])
        if 'dx' in payload:
            self.dx = float(max(-1.0, min(1.0, float(payload['dx']))))
        if 'dy' in payload:
            self.dy = float(max(-1.0, min(1.0, float(payload['dy']))))

    def snapshot_and_decay_mouse(self) -> 'ActionState':
        snap = ActionState(self.w, self.a, self.s, self.d, self.dx, self.dy)
        self.dx *= 0.35
        self.dy *= 0.35
        if abs(self.dx) < 0.0001:
            self.dx = 0.0
        if abs(self.dy) < 0.0001:
            self.dy = 0.0
        return snap

def _encode_rgb_jpeg(rgb_uint8: np.ndarray, quality: int=82) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode='RGB').save(buf, format='JPEG', quality=quality)
    return buf.getvalue()

def _pack_ws_frame(telemetry: dict, jpeg_bytes: bytes) -> bytes:
    """Pack [4-byte big-endian uint32 header_len][JSON UTF-8 bytes][raw JPEG bytes]."""
    header = json.dumps(telemetry, separators=(',', ':')).encode('utf-8')
    return struct.pack('>I', len(header)) + header + jpeg_bytes

class MockWorldBackend:
    """
    Lightweight CPU-only interactive 3D wireframe world renderer.
    Produces 12 RGB frames per 3-latent-frame chunk at 640x352 and responds
    immediately to WASD + dx/dy camera inputs for zero-GPU smoke testing.
    """

    def __init__(self, jpeg_quality: int=82, target_fps: float=24.0):
        self.mode = 'mock'
        self.stage_name = 'MOCK_CPU_SYNTHETIC'
        self.use_cuda_graph = False
        self.use_async_vae = False
        self.fast_2step = False
        self.use_sage_attn = False
        self.vae_backend = 'wan21'
        self.jpeg_quality = jpeg_quality
        self.target_fps = target_fps
        self.device_label = 'CPU (Mock)'
        self._yy = np.linspace(0.0, 1.0, FRAME_H, dtype=np.float32)[:, None]
        self._xx = np.linspace(-1.0, 1.0, FRAME_W, dtype=np.float32)[None, :]

    def create_session(self) -> dict:
        return {'chunk_idx': 0, 'frame_idx': 0, 'pos_x': 0.0, 'pos_z': 0.0, 'yaw': 0.0, 'pitch': 0.0, 'ema_fps': self.target_fps}

    def _render_frame(self, sess: dict, action: ActionState, step_in_chunk: int) -> bytes:
        yaw = sess['yaw'] + action.dx * 0.06
        pitch = max(-0.35, min(0.35, sess['pitch'] - action.dy * 0.04))
        fwd = (1.0 if action.w else 0.0) - (1.0 if action.s else 0.0)
        strafe = (1.0 if action.d else 0.0) - (1.0 if action.a else 0.0)
        speed = 0.14
        pos_z = sess['pos_z'] + (fwd * math.cos(yaw) - strafe * math.sin(yaw)) * speed
        pos_x = sess['pos_x'] + (fwd * math.sin(yaw) + strafe * math.cos(yaw)) * speed
        sess['yaw'], sess['pitch'], sess['pos_x'], sess['pos_z'] = (yaw, pitch, pos_x, pos_z)
        horizon_y = int(FRAME_H * (0.46 + pitch * 0.45))
        horizon_y = max(48, min(FRAME_H - 48, horizon_y))
        img = np.empty((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        sky_t = np.clip(self._yy[:horizon_y] / max(horizon_y / FRAME_H, 0.0001), 0.0, 1.0)
        img[:horizon_y, :, 0] = (12 + 48 * sky_t ** 2).astype(np.uint8)
        img[:horizon_y, :, 1] = (18 + 30 * sky_t).astype(np.uint8)
        img[:horizon_y, :, 2] = (38 + 65 * sky_t).astype(np.uint8)
        g_rows = FRAME_H - horizon_y
        g_t = np.linspace(0.02, 1.0, g_rows, dtype=np.float32)[:, None]
        depth = 1.6 / g_t
        cos_y, sin_y = (math.cos(yaw), math.sin(yaw))
        cam_x = self._xx * depth * 0.95
        world_x = pos_x + cam_x * cos_y + depth * sin_y
        world_z = pos_z - cam_x * sin_y + depth * cos_y
        gx = np.abs(world_x * 0.85 - np.round(world_x * 0.85))
        gz = np.abs(world_z * 0.85 - np.round(world_z * 0.85))
        line_w = 0.045 * np.clip(g_t * 1.5, 0.35, 1.4)
        grid_mask = ((gx < line_w) | (gz < line_w)).astype(np.float32) * np.clip(g_t * 1.35, 0.15, 1.0)
        tile = ((np.floor(world_x * 0.85) + np.floor(world_z * 0.85)) % 2 == 0).astype(np.float32)
        base_r = 10.0 + 10.0 * tile * g_t + 36.0 * grid_mask
        base_g = 16.0 + 18.0 * tile * g_t + 195.0 * grid_mask
        base_b = 28.0 + 24.0 * tile * g_t + 225.0 * grid_mask
        img[horizon_y:, :, 0] = np.clip(base_r, 0, 255).astype(np.uint8)
        img[horizon_y:, :, 1] = np.clip(base_g, 0, 255).astype(np.uint8)
        img[horizon_y:, :, 2] = np.clip(base_b, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(img, mode='RGB')
        draw = ImageDraw.Draw(pil_img)
        sun_x = int(FRAME_W * 0.5 - math.sin(yaw) * 260)
        sun_r = 34
        draw.ellipse((sun_x - sun_r, horizon_y - sun_r - 12, sun_x + sun_r, horizon_y + sun_r - 12), fill=(255, 130, 90), outline=(255, 210, 140))
        draw.line([(0, horizon_y), (FRAME_W, horizon_y)], fill=(56, 224, 255), width=2)
        peaks = []
        for i in range(-2, 16):
            px = int((i * 58 - yaw * 220) % (FRAME_W + 120) - 60)
            ph = 18 + int(24 * abs(math.sin(i * 1.37 + 0.5)))
            peaks.append((px, horizon_y))
            peaks.append((px + 29, horizon_y - ph))
        if len(peaks) >= 4:
            draw.line(peaks, fill=(85, 110, 175), width=2)
        cx, cy = (FRAME_W // 2, FRAME_H // 2)
        draw.line([(cx - 8, cy), (cx + 8, cy)], fill=(120, 240, 255), width=1)
        draw.line([(cx, cy - 8), (cx, cy + 8)], fill=(120, 240, 255), width=1)
        draw.text((12, FRAME_H - 22), f"MOCK STREAM | CHUNK #{sess['chunk_idx']} | POS ({pos_x:+.1f}, {pos_z:+.1f}) YAW {math.degrees(yaw):+.0f}deg", fill=(160, 230, 255))
        buf = io.BytesIO()
        pil_img.save(buf, format='JPEG', quality=self.jpeg_quality)
        return buf.getvalue()

    def generate_chunk(self, sess: dict, action: ActionState) -> Tuple[List[bytes], dict]:
        """Generate 12 RGB frames (3 latent frames equivalent) and return (jpeg_list, telemetry)."""
        t0 = time.perf_counter()
        frames: List[bytes] = []
        num_rgb = 12
        for i in range(num_rgb):
            frames.append(self._render_frame(sess, action, i))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        inst_fps = num_rgb / max(elapsed_ms / 1000.0, 0.0001)
        sess['ema_fps'] = 0.7 * sess['ema_fps'] + 0.3 * min(inst_fps, 120.0)
        chunk_idx = sess['chunk_idx']
        sess['chunk_idx'] += 1
        telemetry = {'chunk_idx': chunk_idx, 'chunk_frames': num_rgb, 'fps': round(min(sess['ema_fps'], self.target_fps if elapsed_ms < 500 else sess['ema_fps']), 2), 'chunk_ms': round(elapsed_ms, 1), 'dit_ms': round(elapsed_ms * 0.62, 1), 'vae_ms': round(elapsed_ms * 0.25, 1), 'kv_ms': round(elapsed_ms * 0.13, 1), 'vram_gb': 0.0, 'cuda_graph': False, 'stage': self.stage_name, 'mode': self.mode, 'resolution': f'{FRAME_W}x{FRAME_H}'}
        return (frames, telemetry)

class GPUWorldBackend:
    """
    Production GPU backend that loads Matrix-Game 2.0 + StaticStreamRunner ONCE into VRAM
    and executes real-time 3-latent-frame streaming chunks driven by live WebSocket actions.
    """
    STAGE_CONFIG = {'v1': dict(label='V1_StaticRing_ZeroSync', triton=False, graph=False, async_vae=False, fast_2step=False, quant='none'), 'v2': dict(label='V2_Triton_CUDAGraph', triton=True, graph=True, async_vae=False, fast_2step=False, quant='none'), 'v3': dict(label='V3_Quant_CUDAGraph', triton=True, graph=True, async_vae=False, fast_2step=False, quant='auto'), 'v4a': dict(label='V4a_Fast2Step_BF16', triton=True, graph=True, async_vae=False, fast_2step=True, quant='none'), 'v4': dict(label='V4_Full_2Step_Exp', triton=True, graph=True, async_vae=False, fast_2step=True, quant='auto')}
    VAE_BACKEND_SUFFIX = {'wan21': '', 'fast_wan21': '_FastVAE', 'lighttae': '_LightTAE', 'taew2_1': '_TAEW21'}

    @staticmethod
    def _resolve_async_vae(override: Optional[str], default_val):
        if override is None or override == '':
            return default_val
        low = str(override).strip().lower()
        if low == 'auto':
            return 'auto'
        if low in ('1', 'true', 'on', 'yes'):
            return True
        if low in ('0', 'false', 'off', 'no'):
            return False
        raise ValueError(f'Unsupported async_vae override: {override!r} (expected auto|on|off)')

    def _new_vae_cache(self) -> list:
        cache_len = getattr(self.runner, 'vae_cache_len', self._zero_vae_cache_len)
        return [None] * cache_len

    def __init__(self, mg2_dir: str, weights_dir: str, img_path: str='demo_images/universal/0000.png', stage: str='v4', quant_mode: Optional[str]=None, async_vae: Optional[str]=None, fast_2step: Optional[bool]=None, use_sage_attn: bool=False, vae_backend: str='wan21', vae_ckpt: Optional[str]=None, taehv_repo: Optional[str]=None, jpeg_quality: int=82):
        import torch
        from einops import rearrange
        from diffusers.utils import load_image
        self.torch = torch
        self.rearrange = rearrange
        self.mode = 'gpu'
        self.jpeg_quality = jpeg_quality
        self._gpu_lock = threading.Lock()
        cfg = self.STAGE_CONFIG.get(stage.lower(), self.STAGE_CONFIG['v4'])
        self.use_cuda_graph = cfg['graph']
        async_vae_req = self._resolve_async_vae(async_vae, cfg['async_vae'])
        fast_2step_req = cfg['fast_2step'] if fast_2step is None else bool(fast_2step)
        self.use_sage_attn = bool(use_sage_attn)
        self.vae_backend = vae_backend
        mg2_dir_abs = os.path.abspath(mg2_dir)
        if mg2_dir_abs not in sys.path:
            sys.path.insert(0, mg2_dir_abs)
        prev_cwd = os.getcwd()
        os.chdir(mg2_dir_abs)
        try:
            import inference as inf_mod
            from pipeline.causal_inference import ZERO_VAE_CACHE
            from StaticWorldEngine.engine.runner import StaticStreamRunner, pregroup_actions_for_chunk
            from StaticWorldEngine.quant.quantizer import quantize_dit_blocks
            self._zero_vae_cache_len = len(ZERO_VAE_CACHE)
            self._pregroup_actions = pregroup_actions_for_chunk
            orig_argv = sys.argv
            sys.argv = ['inference.py', '--config_path', 'configs/inference_yaml/inference_universal.yaml', '--checkpoint_path', os.path.join(weights_dir, 'base_distilled_model/base_distill.safetensors'), '--img_path', img_path, '--output_folder', '/tmp/static_world_serving', '--num_output_frames', '30', '--seed', '42', '--pretrained_model_path', weights_dir]
            try:
                inf_args = inf_mod.parse_args()
                self.mg2_app = inf_mod.InteractiveGameInference(inf_args)
            finally:
                sys.argv = orig_argv
            q_mode_req = quant_mode if quant_mode is not None else cfg['quant']
            applied_q = quantize_dit_blocks(self.mg2_app.pipeline.generator.model, mode=q_mode_req)
            self.stage_name = f"{cfg['label']}_{applied_q.upper()}" if applied_q != 'none' else cfg['label']
            vae_suffix = self.VAE_BACKEND_SUFFIX.get(vae_backend, f'_{vae_backend}')
            if vae_suffix:
                self.stage_name = f'{self.stage_name}{vae_suffix}'
            self.runner = StaticStreamRunner(self.mg2_app.pipeline, self.mg2_app.vae, use_triton_rope=cfg['triton'], use_cuda_graph=cfg['graph'], use_async_vae=async_vae_req, fast_2step=fast_2step_req, use_sage_attn=self.use_sage_attn, vae_backend=vae_backend, vae_ckpt_path=vae_ckpt, taehv_repo_dir=taehv_repo)
            self.use_async_vae = self.runner.use_async_vae
            self.fast_2step = self.runner.fast_2step
            image = load_image(img_path)
            image = self.mg2_app._resizecrop(image, FRAME_H, FRAME_W)
            image_t = self.mg2_app.frame_process(image)[None, :, None, :, :].to(dtype=self.mg2_app.weight_dtype, device=self.mg2_app.device)
            self.cond_0, self.cond_rest, self.visual_context = self.runner.encode_initial_image_o1(image_t)
            self.device = self.runner.device
            self.dtype = self.runner.dtype
            self.device_label = torch.cuda.get_device_name(0)
            print(f'[Serving] Warming up StaticStreamRunner ({self.stage_name}, async_vae={self.use_async_vae}, fast_2step={self.fast_2step}, sage_attn={self.use_sage_attn}, vae_backend={self.vae_backend}) on {self.device_label}...', flush=True)
            warm_noise = torch.randn([1, 16, 6, 44, 80], device=self.device, dtype=self.dtype)
            warm_mouse = torch.zeros([1, 25, 2], device=self.device, dtype=self.dtype)
            warm_key = torch.zeros([1, 25, 4], device=self.device, dtype=self.dtype)
            self.runner.run_stream(warm_noise, self.cond_0, self.cond_rest, self.visual_context, warm_mouse, warm_key)
            torch.cuda.synchronize()
            print(f'[Serving] StaticStreamRunner ready! Peak VRAM: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB', flush=True)
        finally:
            os.chdir(prev_cwd)

    def create_session(self) -> dict:
        with self._gpu_lock, self.torch.cuda.device(self.device):
            self.runner.state.reset()
            self.runner.engine.precompute_crossattn_cache(self.visual_context, self.runner.state)
        return {'chunk_idx': 0, 'frame_idx': 0, 'vae_cache': self._new_vae_cache(), 'mouse_hist': None, 'key_hist': None, 'prev_mouse': None, 'prev_key': None, 'ema_fps': 0.0}

    def _append_action_history(self, sess: dict, action: ActionState, chunk_idx: int):
        torch = self.torch
        n_add = 9 if chunk_idx == 0 else 12
        k_vec = torch.tensor([[float(action.w), float(action.s), float(action.a), float(action.d)]], device=self.device, dtype=self.dtype).unsqueeze(1).expand(1, n_add, 4).contiguous()
        pitch = max(-0.1, min(0.1, -float(action.dy) * 0.1))
        yaw = max(-0.1, min(0.1, float(action.dx) * 0.1))
        m_vec = torch.tensor([[pitch, yaw]], device=self.device, dtype=self.dtype).unsqueeze(1).expand(1, n_add, 2).contiguous()
        if sess['mouse_hist'] is None or chunk_idx == 0:
            sess['mouse_hist'] = m_vec
            sess['key_hist'] = k_vec
        else:
            sess['mouse_hist'] = torch.cat([sess['mouse_hist'], m_vec], dim=1)
            sess['key_hist'] = torch.cat([sess['key_hist'], k_vec], dim=1)
        return self._pregroup_actions(sess['mouse_hist'], sess['key_hist'], chunk_idx, num_frame_per_block=self.runner.num_frame_per_block)

    def generate_chunk(self, sess: dict, action: ActionState) -> Tuple[List[bytes], dict]:
        torch = self.torch
        rearrange = self.rearrange
        runner = self.runner
        with self._gpu_lock, torch.no_grad(), torch.cuda.device(self.device):
            if sess['chunk_idx'] >= 338:
                runner.state.reset()
                runner.engine.precompute_crossattn_cache(self.visual_context, runner.state)
                sess['chunk_idx'] = 0
                sess['vae_cache'] = self._new_vae_cache()
                sess['mouse_hist'] = None
                sess['key_hist'] = None
                sess['prev_mouse'] = None
                sess['prev_key'] = None
            blk_i = sess['chunk_idx']
            B = 1
            F_blk = runner.num_frame_per_block
            use_mask = blk_i == 0
            cond_c = self.cond_0 if blk_i == 0 else self.cond_rest
            m_win, k_win = self._append_action_history(sess, action, blk_i)
            runner.state.set_chunk(blk_i)
            noisy_input = torch.randn([B, 16, F_blk, 44, 80], device=self.device, dtype=self.dtype)
            ev_tot_s = torch.cuda.Event(enable_timing=True)
            ev_tot_e = torch.cuda.Event(enable_timing=True)
            ev_dit_s = torch.cuda.Event(enable_timing=True)
            ev_dit_e = torch.cuda.Event(enable_timing=True)
            ev_vae_s = torch.cuda.Event(enable_timing=True)
            ev_vae_e = torch.cuda.Event(enable_timing=True)
            ev_kv_s = torch.cuda.Event(enable_timing=True)
            ev_kv_e = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(runner.dit_stream):
                ev_tot_s.record(runner.dit_stream)
                ev_dit_s.record(runner.dit_stream)
                for step_idx, cur_ts in enumerate(runner.denoising_step_list):
                    ts_tensor = runner.step_ts_tensors[cur_ts]
                    flow_pred = runner._run_dit_step(noisy_input, cond_c, ts_tensor, m_win, k_win, use_mask=use_mask)
                    sigma = runner.step_sigmas[cur_ts]
                    denoised_pred = (noisy_input.float() - sigma * flow_pred.float()).to(self.dtype)
                    if step_idx < len(runner.denoising_step_list) - 1:
                        next_ts = runner.denoising_step_list[step_idx + 1]
                        noisy_input = runner.scheduler.add_noise(rearrange(denoised_pred, 'b c f h w -> (b f) c h w'), torch.randn_like(rearrange(denoised_pred, 'b c f h w -> (b f) c h w')), torch.full((B * F_blk,), next_ts, device=self.device, dtype=torch.float32))
                        noisy_input = rearrange(noisy_input, '(b f) c h w -> b c f h w', b=B)
                ev_dit_e.record(runner.dit_stream)
                vae_in = denoised_pred.transpose(1, 2).half()
                ready_ev = torch.cuda.Event()
                ready_ev.record(runner.dit_stream)
                with torch.cuda.stream(runner.vae_stream):
                    runner.vae_stream.wait_event(ready_ev)
                    if runner.use_async_vae:
                        vae_in.record_stream(runner.vae_stream)
                    ev_vae_s.record(runner.vae_stream)
                    vid_chunk, sess['vae_cache'] = runner.vae_decoder(vae_in, *sess['vae_cache'])
                    ev_vae_e.record(runner.vae_stream)
                ev_kv_s.record(runner.dit_stream)
                ctx_ts = runner.step_ts_tensors[runner.context_noise]
                _ = runner._run_dit_step(denoised_pred, cond_c, ctx_ts, m_win, k_win, use_mask=use_mask)
                ev_kv_e.record(runner.dit_stream)
                runner.dit_stream.wait_stream(runner.vae_stream)
                if runner.use_async_vae:
                    vid_chunk.record_stream(runner.dit_stream)
                ev_tot_e.record(runner.dit_stream)
            torch.cuda.synchronize()
            chunk_ms = ev_tot_s.elapsed_time(ev_tot_e)
            dit_ms = ev_dit_s.elapsed_time(ev_dit_e)
            vae_ms = ev_vae_s.elapsed_time(ev_vae_e)
            kv_ms = ev_kv_s.elapsed_time(ev_kv_e)
            vram_gb = torch.cuda.max_memory_allocated() / 1024.0 ** 3
            vid = vid_chunk[0]
            if vid.ndim == 4 and vid.shape[0] == 3 and (vid.shape[1] != 3):
                vid = vid.transpose(0, 1)
            vid_u8 = ((vid.float().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        jpeg_frames = [_encode_rgb_jpeg(vid_u8[i], quality=self.jpeg_quality) for i in range(vid_u8.shape[0])]
        n_frames = len(jpeg_frames)
        inst_fps = n_frames / max(chunk_ms / 1000.0, 0.0001)
        sess['ema_fps'] = inst_fps if sess['ema_fps'] <= 0.0 else 0.75 * sess['ema_fps'] + 0.25 * inst_fps
        sess['chunk_idx'] += 1
        telemetry = {'chunk_idx': blk_i, 'chunk_frames': n_frames, 'fps': round(sess['ema_fps'], 2), 'chunk_ms': round(chunk_ms, 1), 'dit_ms': round(dit_ms, 1), 'vae_ms': round(vae_ms, 1), 'kv_ms': round(kv_ms, 1), 'vram_gb': round(vram_gb, 2), 'cuda_graph': bool(self.use_cuda_graph), 'stage': self.stage_name, 'mode': self.mode, 'resolution': f'{vid_u8.shape[2]}x{vid_u8.shape[1]}'}
        return (jpeg_frames, telemetry)

def create_app(backend: Optional[Any]=None) -> FastAPI:
    app = FastAPI(title='StaticWorldEngine Real-Time World Model Server')
    app.state.backend = backend if backend is not None else MockWorldBackend()

    @app.get('/', response_class=HTMLResponse)
    async def serve_index():
        return HTMLResponse(INDEX_HTML_PATH.read_text(encoding='utf-8'))

    @app.get('/health')
    async def health():
        be = app.state.backend
        return JSONResponse({'status': 'ok', 'mode': be.mode, 'stage': be.stage_name, 'cuda_graph': be.use_cuda_graph, 'async_vae': getattr(be, 'use_async_vae', False), 'fast_2step': getattr(be, 'fast_2step', False), 'sage_attn': getattr(be, 'use_sage_attn', False), 'vae_backend': getattr(be, 'vae_backend', 'wan21'), 'device': be.device_label, 'resolution': f'{FRAME_W}x{FRAME_H}'})

    @app.websocket('/ws')
    async def websocket_stream(ws: WebSocket):
        await ws.accept()
        be = app.state.backend
        action_state = ActionState()
        action_lock = threading.Lock()
        reset_event = asyncio.Event()
        stop_event = asyncio.Event()

        async def receiver_loop():
            try:
                while not stop_event.is_set():
                    raw = await ws.receive_text()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if msg.get('type') == 'reset' or msg.get('reset') is True:
                        reset_event.set()
                        continue
                    with action_lock:
                        action_state.update_from_dict(msg)
            except WebSocketDisconnect:
                stop_event.set()
            except Exception:
                stop_event.set()
        recv_task = asyncio.create_task(receiver_loop())
        chunk_queue: asyncio.Queue = asyncio.Queue(maxsize=2)
        gen_epoch = 0

        async def producer_loop():
            nonlocal gen_epoch
            sess = await asyncio.to_thread(be.create_session)
            try:
                while not stop_event.is_set():
                    if reset_event.is_set():
                        reset_event.clear()
                        gen_epoch += 1
                        while not chunk_queue.empty():
                            try:
                                chunk_queue.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                        sess = await asyncio.to_thread(be.create_session)
                    with action_lock:
                        action_snap = action_state.snapshot_and_decay_mouse()
                    cur_epoch = gen_epoch
                    jpeg_frames, telemetry = await asyncio.to_thread(be.generate_chunk, sess, action_snap)
                    if stop_event.is_set():
                        break
                    if reset_event.is_set() or cur_epoch != gen_epoch:
                        continue
                    await chunk_queue.put((cur_epoch, jpeg_frames, telemetry))
            except asyncio.CancelledError:
                pass
            except Exception:
                stop_event.set()
        prod_task = asyncio.create_task(producer_loop())
        frame_counter = 0
        last_epoch = 0
        try:
            while not stop_event.is_set():
                try:
                    cur_epoch, jpeg_frames, telemetry = await asyncio.wait_for(chunk_queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if cur_epoch != last_epoch:
                    last_epoch = cur_epoch
                    frame_counter = 0
                n_frames = max(len(jpeg_frames), 1)
                if be.mode == 'mock':
                    frame_interval = max(0.0, 1.0 / be.target_fps - telemetry['chunk_ms'] / 1000.0 / n_frames)
                else:
                    frame_interval = 0.0
                for i, jpg in enumerate(jpeg_frames):
                    if stop_event.is_set():
                        break
                    if cur_epoch != gen_epoch:
                        break
                    packet_meta = {**telemetry, 'frame_idx': frame_counter, 'frame_in_chunk': i}
                    await ws.send_bytes(_pack_ws_frame(packet_meta, jpg))
                    frame_counter += 1
                    if frame_interval > 0.0:
                        await asyncio.sleep(frame_interval)
        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            recv_task.cancel()
            prod_task.cancel()
            for t in (recv_task, prod_task):
                try:
                    await t
                except asyncio.CancelledError:
                    pass
    return app

def _env_flag(name: str) -> Optional[bool]:
    val = os.environ.get(name)
    if val is None or val.strip() == '':
        return None
    low = val.strip().lower()
    if low in ('1', 'true', 'on', 'yes'):
        return True
    if low in ('0', 'false', 'off', 'no'):
        return False
    return None

def create_app_from_env() -> FastAPI:
    """Create FastAPI app configured from SWE_* environment variables for uvicorn ASGI launch."""
    jpeg_quality = int(os.environ.get('SWE_JPEG_QUALITY', '82'))
    mock_fps = float(os.environ.get('SWE_MOCK_FPS', '24.0'))
    if _env_flag('SWE_MOCK'):
        return create_app(MockWorldBackend(jpeg_quality=jpeg_quality, target_fps=mock_fps))
    mg2_dir = os.environ.get('SWE_MG2_DIR', '').strip()
    weights_dir = os.environ.get('SWE_WEIGHTS_DIR', '').strip()
    if mg2_dir and weights_dir:
        backend = GPUWorldBackend(mg2_dir=mg2_dir, weights_dir=weights_dir, img_path=os.environ.get('SWE_IMG_PATH', 'demo_images/universal/0000.png'), stage=os.environ.get('SWE_STAGE', 'v2'), quant_mode=os.environ.get('SWE_QUANT') or None, async_vae=os.environ.get('SWE_ASYNC_VAE') or None, fast_2step=_env_flag('SWE_FAST_2STEP'), use_sage_attn=bool(_env_flag('SWE_SAGE_ATTN')), vae_backend=os.environ.get('SWE_VAE_BACKEND', 'wan21').strip() or 'wan21', vae_ckpt=os.environ.get('SWE_VAE_CKPT') or None, taehv_repo=os.environ.get('SWE_TAEHV_REPO') or None, jpeg_quality=jpeg_quality)
        return create_app(backend)
    return create_app(MockWorldBackend(jpeg_quality=jpeg_quality, target_fps=mock_fps))

def parse_args():
    parser = argparse.ArgumentParser(description='StaticWorldEngine FastAPI + WebSocket Streaming Server')
    parser.add_argument('--mock', action='store_true', help='Run CPU mock world engine (no GPU/weights required)')
    parser.add_argument('--mg2-dir', type=str, default='', help='Path to Matrix-Game-2 repository root')
    parser.add_argument('--weights-dir', type=str, default='', help='Path to Matrix-Game-2 pretrained weights')
    parser.add_argument('--img-path', type=str, default='demo_images/universal/0000.png', help='Initial world image')
    parser.add_argument('--stage', type=str, default='v2', choices=['v1', 'v2', 'v3', 'v4', 'v4a'], help='StaticWorldEngine stage')
    parser.add_argument('--quant', type=str, default=None, choices=['none', 'auto', 'fp8', 'int8'], help='Override quantization mode')
    parser.add_argument('--async-vae', type=str, default=None, choices=['auto', 'on', 'off'], help='Override dual-stream async VAE mode')
    parser.add_argument('--fast-2step', dest='fast_2step', action='store_true', default=None, help='Force 2-step denoising')
    parser.add_argument('--no-fast-2step', dest='fast_2step', action='store_false', help='Force full 3-step denoising')
    parser.add_argument('--sage-attn', action='store_true', help='Enable SageAttention2 backend if installed')
    parser.add_argument('--vae-backend', type=str, default='wan21', choices=['wan21', 'fast_wan21', 'lighttae', 'taew2_1'], help='Causal 3D VAE decoder backend')
    parser.add_argument('--vae-ckpt', type=str, default=None, help='Optional checkpoint path for lightweight VAE backend')
    parser.add_argument('--taehv-repo', type=str, default=None, help='Optional path to TAEHV repository')
    parser.add_argument('--jpeg-quality', type=int, default=82, help='JPEG compression quality (1-95)')
    parser.add_argument('--mock-fps', type=float, default=24.0, help='Target pacing FPS in --mock mode')
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    return parser.parse_args()
app = create_app() if __name__ == '__main__' else create_app_from_env()

def main():
    args = parse_args()
    if args.mock:
        print(f'[Serving] Starting in --mock CPU mode (target {args.mock_fps:.0f} FPS) on http://{args.host}:{args.port}')
        backend = MockWorldBackend(jpeg_quality=args.jpeg_quality, target_fps=args.mock_fps)
    else:
        if not args.mg2_dir or not args.weights_dir:
            print('[ERROR] Real GPU mode requires --mg2-dir and --weights-dir (or pass --mock for CPU smoke test).', file=sys.stderr)
            sys.exit(1)
        backend = GPUWorldBackend(mg2_dir=args.mg2_dir, weights_dir=args.weights_dir, img_path=args.img_path, stage=args.stage, quant_mode=args.quant, async_vae=args.async_vae, fast_2step=args.fast_2step, use_sage_attn=args.sage_attn, vae_backend=args.vae_backend, vae_ckpt=args.vae_ckpt, taehv_repo=args.taehv_repo, jpeg_quality=args.jpeg_quality)
    server_app = create_app(backend)
    uvicorn.run(server_app, host=args.host, port=args.port, log_level='info')
if __name__ == '__main__':
    main()
