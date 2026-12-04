"""Real-weight native-shape CPU mechanism check, never a speed/quality gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    out=args.output_dir.resolve()
    if (ROOT/'outputs/local-speed-20261204').resolve() not in out.parents:
        raise ValueError('output must be inside task namespace')
    out.mkdir(parents=True,exist_ok=False)
    for key in ('YOLO_CONFIG_DIR','MPLCONFIGDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME'):
        os.environ[key]=str(out/'cache'/key)
    os.environ['YOLO_AUTOINSTALL']='false'
    import torch
    from torch.nn import functional as F
    from lightbackbone_stereo_yolo.foreground.route_b import SharedFrontend,stereo_pyramid
    from lightbackbone_stereo_yolo.foreground.shared_encoder import state_digest
    from lightbackbone_stereo_yolo.foreground.stereo_neck import StereoNeck
    from lightbackbone_stereo_yolo.foreground.speed_candidates import run_prefix,TrimmedStereoEncoder,NeckLite
    torch.set_num_threads(2)
    torch.manual_seed(17)
    assets=ROOT/'outputs/local-speed-20261204/assets'
    expected={'yolo26n-seg.pt':'361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f',
        'endpoint-2000.pt':'813be61c83126b176ba1dc1b155be4d5c10460cc9b02a58fde89ec812048dc9f'}
    for name,digest in expected.items():
        if hashlib.sha256((assets/name).read_bytes()).hexdigest()!=digest: raise ValueError('weight hash mismatch')
    frontend=SharedFrontend(assets/'yolo26n-seg.pt',torch.device('cpu'))
    old_hash=state_digest(frontend.shared)
    neck=StereoNeck().eval()
    neck.load_state_dict(torch.load(assets/'endpoint-2000.pt',map_location='cpu',weights_only=True)['neck'],strict=True)
    left,right=[torch.rand(1,3,375,1242) for _ in range(2)]
    padded=lambda x:F.pad(x,(0,6,0,9),value=114./255.)
    with torch.inference_mode():
        _,lf=frontend.shared.forward_left(padded(left))
        rf=frontend.shared.forward_right(padded(right))
        rp=run_prefix(frontend.shared,padded(right))
        baseline=stereo_pyramid(neck,lf,rf,(375,1242))
        frontend.pending_left=lf
        encoder=TrimmedStereoEncoder(frontend,neck)
        trimmed=encoder(left,right)
        assert trimmed.metadata == baseline.metadata
        features={k:float((rf[k]-rp[k]).abs().max()) for k in rp}
        errors={k:float((getattr(baseline,k)-getattr(trimmed,k)).abs().max())
            for k in ('p2_left','p2_right','p3_left','p4_left')}
        lite=NeckLite.from_neck(neck).eval()
        merged={k:torch.cat((lf[k],rp[k]),0) for k in rp}
        y=lite(merged)
        assert torch.isfinite(y).all() and y.shape==(2,96,96,312)
        assert frontend.pending_left is None
        try: encoder(left,right)
        except RuntimeError: pass
        else: raise AssertionError('stale feature cache accepted')
    assert max(features.values())==0 and max(errors.values())==0
    assert state_digest(frontend.shared)==old_hash
    report=dict(device='cpu',input_kind='seed17 synthetic RGB at native375x1242',
        shapes={k:list(v.shape) for k,v in rp.items()},prefix_errors=features,pyramid_errors=errors,
        frozen_detector_unchanged=True,single_use_cache=True,neck_lite=lite.initialization_report,
        quality_acceptance=False,orin_latency_acceptance=False,weights=expected,
        torch=torch.__version__,implementation=str(Path(sys.modules['lightbackbone_stereo_yolo.foreground.speed_candidates'].__file__)),
        source_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__),ROOT/'src/lightbackbone_stereo_yolo/foreground/speed_candidates.py')})
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
