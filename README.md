# StaticWorldEngine

A streaming inference engineering prototype for **Matrix-Game 2.0**, with a
browser HUD and explicit profiling stages. It reorganizes the inference path
around fixed-shape GPU state and incremental decoding, so individual system
changes can be measured rather than hidden inside a monolithic demo.

## What this project changes

| Component | Implementation and purpose |
| --- | --- |
| KV state | Two preallocated circular slots replace repeated cache shifts; GPU-resident indices and control values support fixed-shape execution. |
| Session initialization | Encode a constant-length initial-image sequence and reuse steady-state conditioning rather than initializing an entire future rollout. |
| DiT execution | Reuse visual cross-attention projections and capture steady-state inference in CUDA Graphs to reduce Python/launch overhead. |
| Kernels and quantization | Fuse QK normalization with 3D RoPE in Triton; provide selective rowwise FP8 linear layers and a hardware-dependent fallback. |
| Decoding | Support the original Wan decoder, an optimized streaming wrapper, and separately installed LightTAE/TAEHV tiny decoders. |
| Interactive serving | FastAPI/WebSocket binary JPEG transport, live WASD/mouse input, reset, and per-chunk telemetry in a browser HUD. |
| Measurement | Stage ablations, decoder comparisons, kernel checks, and CPU transport smoke tests. |

This source snapshot contains only the real-time inference path. Model weights,
datasets, generated images, training code and experimental long-term recall are
not distributed. Model architecture and weights are upstream work, not claims
of this project. Quantization, tiny decoders and two-step sampling can change
quality; none is described as lossless.

This is useful as an AI inference systems prototype and a starting point for
profiling streaming video models. It does not establish a new world-model
architecture, long-term scene consistency, production readiness, or a particular
speedup for the public commit. The CPU demo is verified; GPU reproducibility
still needs a recorded upstream revision and compatible environment.

## CPU HUD demo

Use Python 3.11+ in a virtual environment, from this repository root:

```sh
python -m pip install -r requirements-mock.txt
python -m StaticWorldEngine.serving.app --mock --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. WASD and mouse drag control a synthetic CPU scene;
Reset starts a new session. This proves the transport/UI, not GPU inference.

```sh
python tests/smoke_mock.py
python tests/check_source_integrity.py
```

## GPU inference (not revalidated in this snapshot)

Requires Linux, an NVIDIA CUDA GPU, compatible PyTorch/Triton, and a separately
installed Matrix-Game **2.0** checkout with its own dependencies and legally
obtained weights. Current upstream main also contains newer model generations;
do not substitute those APIs. The original tested upstream commit and GPU
package lock were not present in the local source snapshot. The GPU requirements
file lists dependencies, not a reproducibility guarantee.

```sh
python -m StaticWorldEngine.serving.app \
  --mg2-dir /path/to/Matrix-Game/Matrix-Game-2 \
  --weights-dir /path/to/weights \
  --img-path /path/to/authorized/initial-image.png \
  --stage v2 --vae-backend wan21 --async-vae off \
  --host 127.0.0.1 --port 8000
```

For selective FP8 use `--stage v3`. FP8 support depends on the GPU and PyTorch
build. Tiny TAEHV decoding uses `--vae-backend lighttae --taehv-repo
/path/to/taehv --vae-ckpt /path/to/lighttaew2_1.safetensors`; obtain its code and
weights separately and review their licenses.
The server is a local demo: keep it on loopback; it has no authentication or
multi-user GPU isolation.

## Benchmarks

### Historical RTX 4090 benchmark / pre-release implementation

The following results were reported in the owner's Gemini project records for
the **pre-release implementation**, using a single RTX 4090, one stream, and
**189 RGB frames (16 chunks)**. The private raw reports and images are not
distributed.

| Historical configuration | Throughput | Reported peak VRAM |
| --- | ---: | ---: |
| 3-step BF16 + original Wan VAE | 17.97 FPS | 13.46 GB |
| 3-step BF16 + LightTAE | 28.47 FPS | 8.67 GB |
| 3-step rowwise FP8 + LightTAE | 33.26 FPS | 7.31 GB |

Relative to the first row, the final configuration reported approximately
**1.85x throughput** and **45.7% lower peak VRAM**. These are rollout throughput
figures, **not keypress-to-display latency**. FP8 and tiny decoders may change
image quality; this table does not establish quality equivalence.

### Reproducing the measurements

To reproduce on an authorized GPU later,
run from this repository root. The benchmark adds `--mg2_dir` to its import
path before loading the upstream runtime:

```sh
python -m StaticWorldEngine.benchmarks.suite \
  --mg2_dir /path/to/Matrix-Game/Matrix-Game-2 \
  --weights_dir /path/to/weights --report_dir /path/to/new-results \
  --frames 48 --stages v0,v1,v2,v3
```

`--frames` counts latent frames (48 gives 189 RGB frames). The suite records
end-to-end/DiT/KV/VAE time, peak allocated VRAM and same-seed image differences.
PSNR/cosine versus a stochastic baseline and Laplacian sharpness do not establish
perceptual equivalence. Record driver, GPU, CUDA, all package versions, upstream
commit, warm-up and presets alongside results. Optional tiny-decoder benchmark:
`StaticWorldEngine.benchmarks.bench_lightweight_vae` (requires every selected
external backend); kernel benchmark: `StaticWorldEngine.kernels.bench_rowwise_fp8`.
Both end-to-end benchmark modules support `--help` without GPU dependencies.
Their full workloads still require CUDA and the upstream runtime; source/import
checks do not establish GPU numerical equivalence.

## Attribution and licensing

See `THIRD_PARTY_NOTICES.md` and the upstream MIT texts in `third_party/`.
The pretrained model, its architecture, and upstream implementations belong to
their respective authors. This repository contributes inference-path changes,
adapters, serving integration, and measurement tooling. Retained upstream MIT
notices apply to the relevant upstream-derived portions. **No additional
license is granted for original project additions at this time.** Public
visibility does not imply an unrestricted reuse license for those additions.
