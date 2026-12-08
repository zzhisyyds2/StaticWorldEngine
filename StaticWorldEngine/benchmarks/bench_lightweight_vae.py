"""
189-Frame (48-latent-frame) Lightweight Causal VAE Benchmark on RTX 4090.

Compares 4 streaming arms sequentially under identical initial conditions & actions:
  1. V2_Wan21_VAE          : BF16 3-step DiT + standard Wan2.1 compiled VAE (gold baseline)
  3. V2_LightTAE           : BF16 3-step DiT + LightTAE tiny causal decoder
  4. V4a_2Step_BF16_LightTAE: BF16 2-step DiT + LightTAE tiny causal decoder
  5. V3_LightTAE_RowFP8    : Roofline Rowwise FP8 3-step DiT + LightTAE tiny causal decoder
"""
from __future__ import annotations
import argparse
import gc
import json
import os
import sys
import traceback
from typing import Dict, List, Optional, Tuple
import numpy as np
from StaticWorldEngine.benchmarks.suite import compute_psnr_and_cossim, prepare_v0_inputs, save_visual_comparison

def laplacian_variance(frame_chw: torch.Tensor) -> float:
    """Measure high-frequency sharpness of a [-1, 1] [3, H, W] frame via 3x3 Laplacian variance."""
    img = ((frame_chw.float().clamp(-1.0, 1.0) + 1.0) * 0.5).mean(dim=0, keepdim=True).unsqueeze(0)
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    lap = torch.nn.functional.conv2d(img, k, padding=1)
    return float(lap.var().item())

def mean_tail_laplacian(vid_btchw: torch.Tensor, start_frame: int=160) -> float:
    """Compute mean Laplacian variance across frames [start_frame:] of [B, T, C, H, W] video."""
    T = vid_btchw.shape[1]
    s_idx = start_frame if start_frame < T else max(0, T - 29)
    vals = [laplacian_variance(vid_btchw[0, fi]) for fi in range(s_idx, T)]
    return float(np.mean(vals))

def _resolve_output_path(path_arg: str, report_dir: str) -> str:
    if report_dir and (not os.path.isabs(path_arg)):
        return os.path.join(report_dir, path_arg)
    return path_arg

def _load_mg2_app(mg2_dir: str, weights_dir: str, out_dir: str, frames: int):
    sys.argv = ['inference.py', '--config_path', 'configs/inference_yaml/inference_universal.yaml', '--checkpoint_path', os.path.join(weights_dir, 'base_distilled_model/base_distill.safetensors'), '--img_path', 'demo_images/universal/0000.png', '--output_folder', out_dir, '--num_output_frames', str(frames), '--seed', '42', '--pretrained_model_path', weights_dir]
    return inf_mod.InteractiveGameInference(inf_mod.parse_args())

def run_benchmark_arm(arm_name: str, pipeline, vae_encoder, image: torch.Tensor, noise: torch.Tensor, cond: dict, vae_backend: str, fast_2step: bool, async_vae, vae_ckpt: Optional[str], taehv_repo: Optional[str]) -> Tuple[torch.Tensor, dict]:
    """Warm up 2 chunks (6 latent frames), then time full 189-frame (48-latent) rollout."""
    print(f'\n>>> Running {arm_name} (vae_backend={vae_backend}, fast_2step={fast_2step})...', flush=True)
    runner = StaticStreamRunner(pipeline, vae_encoder, use_triton_rope=True, use_cuda_graph=True, use_async_vae=async_vae, fast_2step=fast_2step, vae_backend=vae_backend, vae_ckpt_path=vae_ckpt, taehv_repo_dir=taehv_repo)
    try:
        c0, crest, vctx = runner.encode_initial_image_o1(image)
        set_seed(42)
        _, _ = runner.run_stream(noise[:, :, :6], c0, crest, vctx, cond['mouse_cond'], cond['keyboard_cond'])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        set_seed(42)
        vids, metrics = runner.run_stream(noise, c0, crest, vctx, cond['mouse_cond'], cond['keyboard_cond'])
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024.0 ** 3, 2)
        vid_t = torch.cat(vids, dim=1).cpu()
        return (vid_t, {**metrics, 'peak_vram_gb': peak_vram_gb})
    finally:
        del runner
        gc.collect()
        torch.cuda.empty_cache()

def main():
    parser = argparse.ArgumentParser(description='189-Frame Lightweight Causal VAE Benchmark')
    parser.add_argument('--mg2_dir', '--mg2-dir', dest='mg2_dir', type=str, required=True)
    parser.add_argument('--weights_dir', '--weights-dir', dest='weights_dir', type=str, required=True)
    parser.add_argument('--report_dir', '--report-dir', dest='report_dir', type=str, default='')
    parser.add_argument('--frames', type=int, default=48, help='Latent frames (48 -> 189 RGB frames)')
    parser.add_argument('--async_vae', '--async-vae', dest='async_vae', type=str, default='off', choices=['auto', 'on', 'off'])
    parser.add_argument('--vae-ckpt', '--vae_ckpt', dest='vae_ckpt', type=str, default=None)
    parser.add_argument('--taehv-repo', '--taehv_repo', dest='taehv_repo', type=str, default=None)
    parser.add_argument('--json-out', '--json_out', dest='json_out', type=str, default='tinyvae_189f_results.json')
    parser.add_argument('--vis-out', '--vis_out', dest='vis_out', type=str, default='tinyvae_189f_visuals.png')
    args = parser.parse_args()
    args.mg2_dir = os.path.abspath(args.mg2_dir)
    args.weights_dir = os.path.abspath(args.weights_dir)
    if args.report_dir:
        args.report_dir = os.path.abspath(args.report_dir)
    _load_gpu_dependencies(args.mg2_dir)
    async_vae = 'auto' if args.async_vae == 'auto' else args.async_vae == 'on'
    json_out = _resolve_output_path(args.json_out, args.report_dir)
    vis_out = _resolve_output_path(args.vis_out, args.report_dir)
    for out_p in (json_out, vis_out):
        parent = os.path.dirname(os.path.abspath(out_p))
        if parent:
            os.makedirs(parent, exist_ok=True)
    os.chdir(args.mg2_dir)
    out_folder = args.report_dir if args.report_dir else os.path.dirname(os.path.abspath(json_out))
    app = _load_mg2_app(args.mg2_dir, args.weights_dir, out_folder, args.frames)
    image, noise, cond, _ = prepare_v0_inputs(app, args.frames, seed=42)
    rgb_frames = 1 + 4 * (args.frames - 1)
    bf16_arms = [('V2_Wan21_VAE', 'wan21', False), ('V2_LightTAE', 'lighttae', False), ('V4a_2Step_BF16_LightTAE', 'lighttae', True)]
    fp8_arms = [('V3_LightTAE_RowFP8', 'lighttae', False)]
    results: List[Dict] = []
    arm_videos: Dict[str, torch.Tensor] = {}
    ref_vid: Optional[torch.Tensor] = None
    gold_tail_lap: Optional[float] = None
    base_fps: Optional[float] = None

    def _record_arm(arm_name: str, vid: torch.Tensor, metrics: dict):
        nonlocal ref_vid, gold_tail_lap, base_fps
        arm_videos[arm_name] = vid
        tail_lap = mean_tail_laplacian(vid, start_frame=160)
        fps = round(rgb_frames / (metrics['total_ms'] / 1000.0), 2)
        if ref_vid is None:
            ref_vid = vid
            gold_tail_lap = tail_lap
            base_fps = fps
            c0_psnr, c0_cos = (100.0, 1.0)
        else:
            c0_psnr, c0_cos = compute_psnr_and_cossim(ref_vid[:, :9], vid[:, :9])
        speedup = round(fps / max(base_fps, 1e-06), 3)
        tail_ratio = round(tail_lap / max(gold_tail_lap, 1e-12), 4)
        row = {'arm': arm_name, 'rgb_frames': int(vid.shape[1]), 'total_ms': metrics['total_ms'], 'fps': fps, 'speedup_vs_v2': speedup, 'dit_denoise_ms': metrics['dit_denoise_ms'], 'vae_ms': metrics['vae_decode_ms'], 'kv_refresh_ms': metrics['kv_refresh_ms'], 'peak_vram_gb': metrics['peak_vram_gb'], 'chunk0_psnr': c0_psnr, 'chunk0_cos_sim': c0_cos, 'tail_sharpness_ratio': tail_ratio}
        results.append(row)
        print(f"  {arm_name:<24} | {row['total_ms']:7.1f} ms | {row['fps']:5.2f} FPS ({speedup:.2f}x) | DiT={row['dit_denoise_ms']:.1f} VAE={row['vae_ms']:.1f} KV={row['kv_refresh_ms']:.1f} | VRAM={row['peak_vram_gb']:.2f} GB | c0_PSNR={c0_psnr:.2f} Cos={c0_cos:.5f} | TailSharp={tail_ratio:.3f}", flush=True)
    for arm_name, vae_backend, fast_2step in bf16_arms:
        try:
            vid, metrics = run_benchmark_arm(arm_name, app.pipeline, app.vae, image, noise, cond, vae_backend=vae_backend, fast_2step=fast_2step, async_vae=async_vae, vae_ckpt=args.vae_ckpt, taehv_repo=args.taehv_repo)
            _record_arm(arm_name, vid, metrics)
        except Exception as exc:
            print(f'[ERROR] Arm {arm_name} failed: {exc}', file=sys.stderr, flush=True)
            traceback.print_exc()
            results.append({'arm': arm_name, 'error': str(exc)})
    del app
    gc.collect()
    torch.cuda.empty_cache()
    app_fp8 = _load_mg2_app(args.mg2_dir, args.weights_dir, out_folder, args.frames)
    image_fp8, noise_fp8, cond_fp8, _ = prepare_v0_inputs(app_fp8, args.frames, seed=42)
    q_applied = quantize_dit_blocks(app_fp8.pipeline.generator.model, mode='auto')
    print(f'\n[Benchmark] Applied DiT quantization mode={q_applied} for RowFP8 arm.', flush=True)
    for arm_name, vae_backend, fast_2step in fp8_arms:
        try:
            vid, metrics = run_benchmark_arm(arm_name, app_fp8.pipeline, app_fp8.vae, image_fp8, noise_fp8, cond_fp8, vae_backend=vae_backend, fast_2step=fast_2step, async_vae=async_vae, vae_ckpt=args.vae_ckpt, taehv_repo=args.taehv_repo)
            _record_arm(arm_name, vid, metrics)
        except Exception as exc:
            print(f'[ERROR] Arm {arm_name} failed: {exc}', file=sys.stderr, flush=True)
            traceback.print_exc()
            results.append({'arm': arm_name, 'error': str(exc)})
    with open(json_out, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'\n[Benchmark] Saved JSON results to {json_out}', flush=True)
    if arm_videos:
        save_visual_comparison(arm_videos, vis_out, sample_indices=(0, 48, 120, 171, 185))

def _load_gpu_dependencies(mg2_dir):
    global torch, set_seed, inf_mod, StaticStreamRunner, quantize_dit_blocks
    mg2_path = os.path.abspath(mg2_dir)
    if mg2_path not in sys.path:
        sys.path.insert(0, mg2_path)
    import torch
    from utils.misc import set_seed
    import inference as inf_mod
    from StaticWorldEngine.engine.runner import StaticStreamRunner
    from StaticWorldEngine.quant.quantizer import quantize_dit_blocks
    from StaticWorldEngine.benchmarks import suite
    suite._load_gpu_dependencies(mg2_path)
if __name__ == '__main__':
    main()
