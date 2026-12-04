"""RB1 fixed endpoint: frozen official graph, four true GT RoIs per update, no resume."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','weights','reference-weights','parent','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',choices=('control','lite'),required=True)
    a=p.parse_args()
    from lightbackbone_stereo_yolo.foreground.speed_frame_probe import checked_output
    a.output=checked_output(ROOT,a.output)
    a.output.mkdir(parents=True,exist_ok=False)
    for variable,folder in [('YOLO_CONFIG_DIR','ultralytics'),('MPLCONFIGDIR','matplotlib'),('TORCH_HOME','torch'),('HF_HOME','huggingface'),('XDG_CACHE_HOME','xdg')]:
        os.environ[variable]=str(a.output/'cache'/folder)
    os.environ['YOLO_AUTOINSTALL']='false'
    import numpy as np
    from PIL import Image
    import torch
    from lightbackbone_stereo_yolo.foreground.route_b import RouteB
    from lightbackbone_stereo_yolo.foreground.shared_encoder import state_digest
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256,source_manifest
    from lightbackbone_stereo_yolo.foreground.probes import prepare_official_tensor
    from lightbackbone_stereo_yolo.foreground.b_training import predict_rois,roi_truth
    from lightbackbone_stereo_yolo.foreground.stereo_neck import supervised_update
    torch.set_num_threads(2)
    torch.manual_seed(17);np.random.seed(17);random.seed(17)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    assert file_sha256(a.manifest)=='499deae0b2aaab79db55c79f3472952e8e7e6f2e3fd9d05176f5b1d4c12fff33'
    rows=json.loads(a.manifest.read_text())
    train=[r for r in rows if r['role']=='train' and r['objects']]
    assert train
    device=torch.device('cuda:0')
    route=RouteB.from_weights(a.weights,a.reference_weights,device,a.parent)
    shared=route.frontend.shared
    frozen_before=state_digest(shared)
    from lightbackbone_stereo_yolo.foreground.speed_candidates import NeckLite
    from lightbackbone_stereo_yolo.foreground.speed_training import validation_due,validate_capacity
    if a.arm=='lite': route.encoder.neck=NeckLite.from_neck(route.encoder.neck)
    neck,idisp=route.encoder.neck,route.idisp
    neck.train();idisp.train()
    parameters=tuple(neck.parameters())+tuple(idisp.parameters())
    optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=1e-4)
    protocol=dict(seed=17,effective_steps=6000,effective_roi_batch=4,optimizer='AdamW',lr=1e-4,weight_decay=1e-4,
        warmup_updates=100,grad_clip=10.,selection='retain every500; fixed6000 diagnostic endpoint; no quality selection until full automatic GT evaluation',precision='fp32',source=source_manifest(ROOT),
        manifest_sha256=file_sha256(a.manifest),frontend_sha256=file_sha256(a.weights),reference_sha256=file_sha256(a.reference_weights),
        initialization='strict B1 parent; Lite SVD if requested; fresh optimizer',
        frozen_detector_before=frozen_before,parent_sha256=file_sha256(a.parent),arm=a.arm,arch_id='neck-'+a.arm+'-v1',
        sampler='shuffle frames each epoch; shuffle instances within frame; groups of4 with explicit cyclic tail fill when needed',
        cache='CPU FP32 detached frozen backbone features, B-owned; no inference timing from cached features',
        train_frames=len(train),train_instances=sum(len(r['objects']) for r in train),top_crop_px=0,
        loss='unweighted original-pixel SmoothL1 on explicit instance foreground AND nonoccluded GT AND physical right FOV',
        right_shift='GT median for training only; inference uses learned coarse proposals; no right box supervision',
        drive_independence_verified=False,formal_acceptance=False,shared_gpu=True)
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    cache={}
    cache_dir=a.output/'frozen-features';cache_dir.mkdir()
    # Caches are regenerated for this B graph and source weights, never imported from A.
    with torch.no_grad():
        for row in rows:
            for key,path in row['paths'].items():
                assert file_sha256(Path(path))==row['file_sha256'][key],(row['frame_id'],key)
            views=[]
            for side in ('left','right'):
                rgb=np.array(Image.open(row['paths'][side]).convert('RGB'))
                image,_=prepare_official_tensor(rgb,'native')
                # No head is needed while building stereo-only train caches.
                features=shared.forward_right(image.to(device))
                views.append({k:v.cpu() for k,v in features.items()})
            path=cache_dir/(row['frame_id']+'.pt')
            torch.save({'left':views[0],'right':views[1],'frontend_sha256':file_sha256(a.weights)},path)
            cache[row['frame_id']]=views
            print('CACHE',row['frame_id'],flush=True)
    # A fixed real training image audits the complete detection output around optimizer updates.
    probe_rgb=np.array(Image.open(train[0]['paths']['left']).convert('RGB'))
    probe,_=prepare_official_tensor(probe_rgb,'native');probe=probe.to(device)
    from check_foreground_stereo_b import flatten
    with torch.no_grad():
        probe_before={k:v.cpu().clone() for k,v in flatten(shared.forward_left(probe)[0]).items()}
    (a.output/'initial-capacity.json').write_text(json.dumps(validate_capacity(neck,idisp,rows,cache,device),indent=2)+'\n')
    rng=random.Random(17);order_digest=hashlib.sha256();step=0;attempts=0;skipped=0;epoch=0;start=time.perf_counter()
    initial_neck=state_digest(neck);initial_idisp=state_digest(idisp)
    with (a.output/'updates.jsonl').open('w') as log, (a.output/'sample-order.jsonl').open('w') as order_log:
        while step<6000:
            epoch+=1
            frames=list(train);rng.shuffle(frames)
            for row in frames:
                objects=list(row['objects']);rng.shuffle(objects)
                views=cache[row['frame_id']]
                left,right=[{k:v.to(device) for k,v in features.items()} for features in views]
                disparity=torch.from_numpy(np.array(Image.open(row['paths']['disparity']),dtype=np.float32)/256.).to(device)
                instance=torch.from_numpy(np.array(Image.open(row['paths']['instance']),dtype=np.int64)).to(device)
                noc=torch.from_numpy(np.array(Image.open(row['paths']['nonoccluded']),dtype=np.float32)/256.).to(device)
                for offset in range(0,len(objects),4):
                    selected=objects[offset:offset+4]
                    selected=selected+[objects[i%len(objects)] for i in range(4-len(selected))]
                    identities=[x['instance_value'] for x in selected]
                    key=json.dumps([epoch,row['frame_id'],identities],separators=(',',':'))
                    order_digest.update(key.encode());order_log.write(key+'\n')
                    boxes=torch.tensor([x['box'] for x in selected],device=device,dtype=torch.float32)
                    shifts=torch.tensor([x['gt_centre_shift'] for x in selected],device=device)
                    prediction,geometry=predict_rois(neck,idisp,left,right,boxes,shifts,row['image_hw'])
                    truth,valid,supported=roi_truth(disparity,instance,noc,identities,geometry,row['calibration']['cx_offset'])
                    for group in optimizer.param_groups:
                        group['lr']=1e-4*min(1.,(step+1)/100.)
                    result=supervised_update(prediction.absolute,truth,valid,optimizer,parameters)
                    attempts+=1
                    if result is None:
                        skipped+=1
                        if attempts>20000 and step==0:raise RuntimeError('no usable supervision')
                        continue
                    step+=1
                    result.update(step=step,epoch=epoch,frame_id=row['frame_id'],instance_values=identities,
                        lr=optimizer.param_groups[0]['lr'],unsupported_gt_pixels=int((valid&~supported).sum()),
                        near_pixels=int((valid&(row['calibration']['fb']/(truth-row['calibration']['cx_offset']).clamp_min(1e-6)<=10)).sum()),
                        elapsed_s=time.perf_counter()-start)
                    log.write(json.dumps(result,allow_nan=False)+'\n');log.flush();order_log.flush()
                    if step%20==0 or step==1:print('UPDATE',json.dumps(result),flush=True)
                    if step==1:
                        assert state_digest(shared)==frozen_before
                        assert state_digest(neck)!=initial_neck and state_digest(idisp)!=initial_idisp
                        (a.output/'first-update-audit.json').write_text(json.dumps(dict(frozen_unchanged=True,neck_changed=True,idisp_changed=True,**result),indent=2)+'\n')
                    if validation_due(step):
                        assert state_digest(shared)==frozen_before
                        payload=dict(neck=neck.state_dict(),idisp=idisp.state_dict(),optimizer=optimizer.state_dict(),
                            effective_steps=step,arch_id='neck-'+a.arm+'-v1',parent_sha256=file_sha256(a.parent),
                            frontend_sha256=file_sha256(a.weights),reference_sha256=file_sha256(a.reference_weights),
                            frozen_detector_hash=frozen_before,protocol=protocol)
                        torch.save(payload,a.output/('checkpoint-%06d.pt'%step))
                        report=validate_capacity(neck,idisp,rows,cache,device)
                        report['effective_steps']=step
                        (a.output/('validation-%06d.json'%step)).write_text(json.dumps(report,indent=2)+'\n')
                        print('VALIDATION',step,flush=True)
                    if step==6000:break
                if step==6000:break
    after=state_digest(shared);assert after==frozen_before
    with torch.no_grad():
        probe_after=flatten(shared.forward_left(probe)[0])
        assert probe_before.keys()==probe_after.keys()
        for key,value in probe_before.items():assert torch.equal(value,probe_after[key].cpu()),key
    payload=dict(neck=neck.state_dict(),idisp=idisp.state_dict(),optimizer=optimizer.state_dict(),effective_steps=step,arch_id='neck-'+a.arm+'-v1',parent_sha256=file_sha256(a.parent),
        frontend_sha256=file_sha256(a.weights),reference_sha256=file_sha256(a.reference_weights),
        manifest_sha256=file_sha256(a.manifest),frozen_detector_hash=after,protocol=protocol)
    temporary=a.output/'endpoint-6000.pt.tmp';torch.save(payload,temporary);os.replace(temporary,a.output/'endpoint-6000.pt')
    result=dict(effective_steps=step,attempts=attempts,skipped_no_supervision=skipped,epochs=epoch,
        sample_order_sha256=order_digest.hexdigest(),frozen_detector_before=frozen_before,frozen_detector_after=after,
        detection_probe_raw_exact=True,endpoint_sha256=file_sha256(a.output/'endpoint-6000.pt'),
        elapsed_s=time.perf_counter()-start,formal_acceptance=False)
    (a.output/'training-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()


