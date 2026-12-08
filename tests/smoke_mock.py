"""Exercise the real CLI, HTTP HUD, binary WebSocket frames and reset on CPU."""
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

import httpx
from PIL import Image
from websockets.sync.client import connect


def main():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith('SWE_')}
    with subprocess.Popen(
        [sys.executable, '-m', 'StaticWorldEngine.serving.app', '--mock', '--host', '127.0.0.1', '--port', str(port)],
        cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            base = f'http://127.0.0.1:{port}'
            for attempt in range(100):
                if process.poll() is not None:
                    raise RuntimeError('Mock CLI exited before health check')
                try:
                    health = httpx.get(base + '/health', timeout=1)
                    if health.status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError('Mock CLI did not become healthy')
            assert httpx.get(base, timeout=2).status_code == 200
            with connect(f'ws://127.0.0.1:{port}/ws', open_timeout=5) as ws:
                ws.send(json.dumps({'w': True, 'dx': 0.25, 'dy': -0.1}))
                packet = ws.recv(timeout=10)
                assert isinstance(packet, bytes)
                size = struct.unpack('>I', packet[:4])[0]
                telemetry = json.loads(packet[4:4 + size])
                image = Image.open(io.BytesIO(packet[4 + size:]))
                assert image.size == (640, 352)
                assert 'frame_idx' in telemetry
                ws.send(json.dumps({'type': 'reset'}))
                reset_seen = False
                for _ in range(60):
                    packet = ws.recv(timeout=10)
                    size = struct.unpack('>I', packet[:4])[0]
                    frame = json.loads(packet[4:4 + size])
                    if frame['frame_idx'] == 0:
                        reset_seen = True
                        break
                assert reset_seen, 'No frame-zero packet after reset'
            print('PASS: CLI --mock, /health, HUD HTML, action packet, binary JPEG 640x352, reset frame zero')
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == '__main__':
    main()
