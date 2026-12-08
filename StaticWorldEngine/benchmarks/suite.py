from __future__ import annotations
import os
import sys
import json
import time
import math
import argparse

def save_visual_comparison(stage_videos: dict, out_path: str, sample_indices=(0, 48, 120, 171, 185)):
    """Save a labeled side-by-side PNG grid comparing stages across key RGB frames."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception:
        return
    if not stage_videos:
        return
    stages = list(stage_videos.keys())
    first_vid = stage_videos[stages[0]]
    T = first_vid.shape[1]
    idxs = [i for i in sample_indices if i < T]
    if len(idxs) < 4 and T >= 100:
        idxs = [0, 24, 60, 108]
    if not idxs:
        idxs = [0]
    H, W = (first_vid.shape[3], first_vid.shape[4])
    tw, th = (320, 176)
    pad, header = (6, 26)
    canvas = Image.new('RGB', (len(idxs) * (tw + pad) + pad, len(stages) * (th + header + pad) + pad), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, st in enumerate(stages):
        vid = stage_videos[st]
        y0 = pad + r * (th + header + pad)
        draw.text((pad + 4, y0 + 5), st, fill=(240, 240, 240))
        for c, fi in enumerate(idxs):
            x0 = pad + c * (tw + pad)
            fr = vid[0, fi].float().clamp(-1.0, 1.0)
            arr = ((fr + 1.0) * 127.5).byte().permute(1, 2, 0).numpy()
            im = Image.fromarray(arr).resize((tw, th), Image.BILINEAR)
            canvas.paste(im, (x0, y0 + header))
            draw.text((x0 + 4, y0 + header + 4), f'f={fi}', fill=(255, 220, 80))
    canvas.save(out_path)
    print(f'[Visual] Saved side-by-side comparison grid to {out_path}', flush=True)

def compute_psnr_and_cossim(ref_vid: torch.Tensor, test_vid: torch.Tensor):
    """Compare two [B, T, C, H, W] video tensors in [-1, 1]."""
    r = ref_vid.float()
    t = test_vid.float()
    mse = torch.mean((r - t) ** 2).item()
    psnr = 100.0 if mse < 1e-12 else 10.0 * math.log10(4.0 / mse)
    cos = torch.nn.functional.cosine_similarity(r.reshape(1, -1), t.reshape(1, -1)).item()
    return (round(psnr, 2), round(cos, 5))

def prepare_v0_inputs(app, num_output_frames: int, seed: int=42):
    set_seed(seed)
    t0 = time.perf_counter()
    image = load_image(app.args.img_path)
    image = app._resizecrop(image, 352, 640)
    image = app.frame_process(image)[None, :, None, :, :].to(dtype=app.weight_dtype, device=app.device)
    padding_video = torch.zeros_like(image).repeat(1, 1, 4 * (num_output_frames - 1), 1, 1)
    img_cond = torch.concat([image, padding_video], dim=2)
    tiler_kwargs = {'tiled': True, 'tile_size': [44, 80], 'tile_stride': [23, 38]}
    img_cond = app.vae.encode(img_cond, device=app.device, **tiler_kwargs).to(app.device)
    mask_cond = torch.ones_like(img_cond)
    mask_cond[:, :, 1:] = 0
    cond_concat = torch.cat([mask_cond[:, :4], img_cond], dim=1)
    visual_context = app.vae.clip.encode_video(image)
    sampled_noise = torch.randn([1, 16, num_output_frames, 44, 80], device=app.device, dtype=app.weight_dtype)
    num_frames = (num_output_frames - 1) * 4 + 1
    cond_data = Bench_actions_universal(num_frames)
    conditional_dict = {'cond_concat': cond_concat.to(device=app.device, dtype=app.weight_dtype), 'visual_context': visual_context.to(device=app.device, dtype=app.weight_dtype), 'mouse_cond': cond_data['mouse_condition'].unsqueeze(0).to(device=app.device, dtype=app.weight_dtype), 'keyboard_cond': cond_data['keyboard_condition'].unsqueeze(0).to(device=app.device, dtype=app.weight_dtype)}
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - t0) * 1000.0
    return (image, sampled_noise, conditional_dict, init_ms)

def run_v0_baseline(app, num_frames: int, seed: int=42):
    """Run original unmodified Matrix-Game-2 CausalInferencePipeline."""
    image, noise, cond, init_ms = prepare_v0_inputs(app, num_frames, seed=seed)
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    ts = torch.cuda.Event(enable_timing=True)
    te = torch.cuda.Event(enable_timing=True)
    ts.record()
    with torch.no_grad():
        videos = app.pipeline.inference(noise=noise, conditional_dict=cond, return_latents=False, mode='universal', profile=False)
    te.record()
    torch.cuda.synchronize()
    total_ms = ts.elapsed_time(te)
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
    vid = torch.cat(videos, dim=1).cpu()
    rgb_frames = 1 + 4 * (num_frames - 1)
    return (vid, image, noise, cond, {'stage': 'V0_Baseline', 'init_ms': round(init_ms, 1), 'total_ms': round(total_ms, 1), 'fps': round(rgb_frames / (total_ms / 1000.0), 2), 'peak_vram_gb': round(peak_gb, 2), 'c0_psnr': 100.0, 'c0_cos': 1.0, 'psnr': 100.0, 'cos_sim': 1.0})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mg2_dir', type=str, required=True)
    parser.add_argument('--weights_dir', type=str, required=True)
    parser.add_argument('--report_dir', type=str, required=True)
    parser.add_argument('--frames', type=int, default=30)
    parser.add_argument('--stages', type=str, default='v0,v1,v2,v4a,v3,v4b')
    args = parser.parse_args()
    args.mg2_dir = os.path.abspath(args.mg2_dir)
    args.weights_dir = os.path.abspath(args.weights_dir)
    if args.report_dir:
        args.report_dir = os.path.abspath(args.report_dir)
    _load_gpu_dependencies(args.mg2_dir)
    os.chdir(args.mg2_dir)
    os.makedirs(args.report_dir, exist_ok=True)
    stage_list = [s.strip().lower() for s in args.stages.split(',')]
    sys.argv = ['inference.py', '--config_path', 'configs/inference_yaml/inference_universal.yaml', '--checkpoint_path', os.path.join(args.weights_dir, 'base_distilled_model/base_distill.safetensors'), '--img_path', 'demo_images/universal/0000.png', '--output_folder', args.report_dir, '--num_output_frames', str(args.frames), '--seed', '42', '--pretrained_model_path', args.weights_dir]
    inf_args = inf_mod.parse_args()
    app = inf_mod.InteractiveGameInference(inf_args)
    print('>>> Warmup VAE compiler (6 latent frames)...', flush=True)
    _, noise_w, cond_w, _ = prepare_v0_inputs(app, 6, seed=42)
    with torch.no_grad():
        _ = app.pipeline.inference(noise=noise_w, conditional_dict=cond_w, return_latents=False, mode='universal', profile=False)
    torch.cuda.synchronize()
    results = []
    stage_videos = {}
    ref_vid = None
    image, noise, cond = (None, None, None)
    if 'v0' in stage_list:
        print('\n>>> Running V0 (Original Baseline)...', flush=True)
        ref_vid, image, noise, cond, res_v0 = run_v0_baseline(app, args.frames, seed=42)
        results.append(res_v0)
        stage_videos['V0_Baseline'] = ref_vid
        print(json.dumps(res_v0, indent=2), flush=True)
        app.pipeline.kv_cache1 = None
        app.pipeline.kv_cache_mouse = None
        app.pipeline.kv_cache_keyboard = None
        app.pipeline.crossattn_cache = None
        torch.cuda.empty_cache()
    else:
        image, noise, cond, _ = prepare_v0_inputs(app, args.frames, seed=42)

    def _run_static_stage(name, use_triton=False, use_graph=False, use_async='auto', fast_2step=False, exact_cond=False, use_fast_vae=False):
        print(f'\n>>> Running {name}...', flush=True)
        runner = StaticStreamRunner(app.pipeline, app.vae, use_triton_rope=use_triton, use_cuda_graph=use_graph, use_async_vae=use_async, fast_2step=fast_2step, use_fast_vae=use_fast_vae)
        t0 = time.perf_counter()
        c0, crest, vctx = runner.encode_initial_image_o1(image)
        torch.cuda.synchronize()
        init_o1_ms = (time.perf_counter() - t0) * 1000.0
        set_seed(42)
        _, _ = runner.run_stream(noise[:, :, :6], c0, crest, vctx, cond['mouse_cond'], cond['keyboard_cond'], cond_concat_exact=cond['cond_concat'][:, :, :6] if exact_cond else None)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        set_seed(42)
        vids, metrics = runner.run_stream(noise, c0, crest, vctx, cond['mouse_cond'], cond['keyboard_cond'], cond_concat_exact=cond['cond_concat'] if exact_cond else None)
        peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        vid_t = torch.cat(vids, dim=1).cpu()
        stage_videos[name] = vid_t
        psnr, cos = compute_psnr_and_cossim(ref_vid, vid_t) if ref_vid is not None else (0.0, 0.0)
        c0_psnr, c0_cos = compute_psnr_and_cossim(ref_vid[:, :9], vid_t[:, :9]) if ref_vid is not None else (0.0, 0.0)
        res = {'stage': name, 'init_ms': round(init_o1_ms, 1), 'peak_vram_gb': round(peak_gb, 2), 'c0_psnr': c0_psnr, 'c0_cos': c0_cos, 'psnr': psnr, 'cos_sim': cos, **metrics}
        results.append(res)
        print(json.dumps(res, indent=2), flush=True)
        del runner
        torch.cuda.empty_cache()
    if 'v1' in stage_list:
        _run_static_stage('V1_StaticRing_ZeroSync', use_triton=False, use_graph=False, use_async=False, fast_2step=False, exact_cond=True, use_fast_vae=False)
    if 'v2' in stage_list:
        _run_static_stage('V2_Triton_CUDAGraph', use_triton=True, use_graph=True, use_async=False, fast_2step=False, exact_cond=False, use_fast_vae=False)
    if 'v4a' in stage_list:
        _run_static_stage('V4a_Fast2Step_BF16', use_triton=True, use_graph=True, use_async=False, fast_2step=True, exact_cond=False, use_fast_vae=False)
    if 'v3' in stage_list:
        q_mode = quantize_dit_blocks(app.pipeline.generator.model, mode='auto', fast_accum=True)
        _run_static_stage(f'V3_TritonRow{q_mode.upper()}_3Step', use_triton=True, use_graph=True, use_async=False, fast_2step=False, exact_cond=False, use_fast_vae=False)
    if 'v4b' in stage_list:
        _run_static_stage('V4b_Fast2Step_RowFP8', use_triton=True, use_graph=True, use_async=False, fast_2step=True, exact_cond=False, use_fast_vae=False)
    save_visual_comparison(stage_videos, os.path.join(args.report_dir, 'visual_comparison.png'))
    gpu_name = torch.cuda.get_device_name(0)
    base_fps = results[0]['fps'] if results else 1.0
    lines = [f'\n## StaticWorldEngine Ablation Report ({gpu_name}, {args.frames} latent / {1 + 4 * (args.frames - 1)} RGB frames)\n', '| Stage | Init (ms) | Total (ms) | FPS | Speedup | Peak VRAM (GB) | Chunk0 PSNR/Cos | Full117f PSNR/Cos |', '| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |']
    for r in results:
        sp = r['fps'] / base_fps
        lines.append(f"| {r['stage']} | {r['init_ms']} | {r['total_ms']} | **{r['fps']}** | **{sp:.2f}x** | {r['peak_vram_gb']} | {r.get('c0_psnr', 0)} dB / {r.get('c0_cos', 0)} | {r['psnr']} dB / {r['cos_sim']} |")
    md = '\n'.join(lines)
    print(md, flush=True)
    with open(os.path.join(args.report_dir, 'exp_log.md'), 'a', encoding='utf-8') as f:
        f.write(md + '\n')
    with open(os.path.join(args.report_dir, 'ablation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

def _load_gpu_dependencies(mg2_dir):
    global torch, load_image, set_seed, Bench_actions_universal, inf_mod, StaticStreamRunner, quantize_dit_blocks
    mg2_path = os.path.abspath(mg2_dir)
    if mg2_path not in sys.path:
        sys.path.insert(0, mg2_path)
    import torch
    from diffusers.utils import load_image
    from utils.misc import set_seed
    from utils.conditions import Bench_actions_universal
    import inference as inf_mod
    from StaticWorldEngine.engine.runner import StaticStreamRunner
    from StaticWorldEngine.quant.quantizer import quantize_dit_blocks
if __name__ == '__main__':
    main()
