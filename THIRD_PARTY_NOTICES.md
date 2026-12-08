# Third-party notices and provenance

The inference geometry and wrapper interfaces adapt Matrix-Game 2.0 / Wan
components. Preserve the Matrix-Game MIT copyright and permission notice in
`third_party/Matrix-Game-LICENSE.txt` for derived portions.

- Matrix-Game: https://github.com/SkyworkAI/Matrix-Game (MIT root license).
  GPU integration targets its `Matrix-Game-2` directory. Upstream HEAD observed
  during review: `51913b2bfa78a6d54de912b8348b1d318f4d36e2`.
  This is a provenance reference, NOT the original tested revision.
- TAEHV: https://github.com/madebyollin/taehv (MIT).
  Notice retained in `third_party/taehv-LICENSE.txt`. External implementation
  and checkpoints are not bundled. Observed HEAD:
  `9055eee0391548d1787938d040a161cbe396bf98`.
- PyTorch, Triton, einops, FastAPI, Starlette, Uvicorn, NumPy, Pillow,
  WebSockets, HTTPX, diffusers, transformers, safetensors and optional
  SageAttention remain external dependencies under their respective licenses.

No model/data license is granted by this source snapshot. Obtain and comply
with the separate Matrix-Game/Wan/decoder checkpoint terms. The copied upstream
requirements reference is informational and is not a validated environment lock.

No additional license is granted for original project additions at this time.
The retained upstream MIT terms continue to apply to their respective portions;
public visibility does not relicense the whole repository under MIT.
