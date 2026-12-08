# Release review validation

Pre-publication validation completed 2026-12-08 for the isolated source snapshot.

- Python 3.11.15; installed direct CPU dependency versions are pinned in requirements-mock.txt.
- PASS: real CLI --mock startup, /health, HUD HTML, action packet, binary JPEG 640x352, reset frame zero.
- PASS: all Python source parses; 29 package import symbols resolve statically and four runner/decoder call sites match keyword signatures.
- PASS: serving CLI and both end-to-end benchmark --help entry points on CPU.
- PASS: targeted text scan for private paths/host names, credential-shaped tokens, retired backend references, and research implementation identifiers; no binary assets or Git history included.
- The mock smoke process was shut down after testing. No GPU workload was started.

GPU inference, kernel accuracy, throughput, current external upstream compatibility and decoder checkpoint behavior were NOT rerun. PyTorch/Triton are absent from the local CPU environment. The original GPU package lock and originally tested upstream revision were unavailable. requirements-gpu.txt is not a verified lock.

No historical FPS number is claimed for this cleaned snapshot. Prior performance measurements belong to the original project state; private reports and images are excluded.

Upstream Matrix-Game and TAEHV MIT notices are retained. Model weights and external decoder implementation are not bundled. No additional license is granted for original additions.
