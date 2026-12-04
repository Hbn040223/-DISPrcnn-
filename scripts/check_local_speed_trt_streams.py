"""Reuse the frozen stream protocol with B1 TRT FP32, isolated from PT runs."""
import json
import hashlib
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]


def main():
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground import speed_trt
    run = ROOT / 'outputs/local-speed-20261204'
    original = RouteB.run
    def configured_run(route, *args, **kwargs):
        if not getattr(route, '_stream_trt_configured', False):
            route.trt_calls = speed_trt.configure(route, run/'server-trt-001/fp32', (384,1248), 'fp32', True, True)
            route._stream_trt_configured = True
        return original(route, *args, **kwargs)
    RouteB.run = configured_run
    out = run/'final-server-trt-streams-001'
    selection = json.loads((run/'final-server-input-selection-v2.json').read_text())['selected']
    sys.argv = ['check_local_speed_server.py', '--variants', 'baseline', '--output', str(out)]
    if selection['byte_preparation']:sys.argv.append('--byte-preparation')
    if selection['cpu_metadata']:sys.argv.append('--cpu-metadata')
    try:
        runpy.run_path(str(ROOT/'scripts/check_local_speed_server.py'), run_name='__main__')
    finally:
        RouteB.run = original
    receipts = {name:json.loads((run/'server-trt-001/fp32'/(name+'-fp32-manifest.json')).read_text()) for name in ('left','stereo','idisp')}
    sources = ['scripts/check_local_speed_trt_streams.py','scripts/check_local_speed_server.py','src/lightbackbone_stereo_yolo/foreground/speed_trt.py','src/lightbackbone_stereo_yolo/foreground/speed_front_metadata.py','src/lightbackbone_stereo_yolo/foreground/speed_transfer.py']
    (out/'backend-protocol.json').write_text(json.dumps(dict(backend='TensorRT FP32 all three engines', receipts=receipts, selected_input=selection, source_sha256s={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}, weights_replaced=False, orin_acceptance=False),indent=2)+'\n')


if __name__ == '__main__':main()
