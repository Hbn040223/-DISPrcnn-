"""Freeze real KITTI supervision, excluding the historical cohort before training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--annotated-root',type=Path,required=True)
    p.add_argument('--historical-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.resolve().relative_to((ROOT/'outputs/foreground-stereo-route-b-20261203').resolve())
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from PIL import Image
    from lightbackbone_stereo_yolo.foreground.preflight import file_sha256
    historical=[json.loads(x) for x in a.historical_manifest.read_text().splitlines() if x.strip()]
    exclude_ids={r['canonical_frame_id'] for r in historical if r['dataset']=='KITTI_Stereo2015'}
    exclude_hashes=set()
    for row in historical:
        for side in ('left','right'):
            exclude_hashes.add(hashlib.sha256(np.array(Image.open(row[side]).convert('RGB')).tobytes()).hexdigest())
    groups={24:'person',25:'rider',26:'vehicle',27:'vehicle',28:'vehicle',31:'vehicle',32:'two_wheeler',33:'two_wheeler'}
    records=[]
    rejected=[]
    counts={}
    for split,role in [('train','train'),('val','selection')]:
        source=a.annotated_root/'annotations'/f'{split}.json'
        for original in json.loads(source.read_text()):
            fid=Path(original['name']).stem
            if fid in exclude_ids:
                rejected.append(dict(frame_id=fid,reason='historical_identity'))
                continue
            paths={key:str(a.dataset_root/'training'/folder/(fid+'.png')) for key,folder in
                   [('left','image_2'),('right','image_3'),('instance','instance'),('disparity','disp_occ_0'),('nonoccluded','disp_noc_0')]}
            decoded={side:np.array(Image.open(paths[side]).convert('RGB')) for side in ('left','right')}
            hashes={side:hashlib.sha256(decoded[side].tobytes()).hexdigest() for side in decoded}
            if any(h in exclude_hashes for h in hashes.values()):
                rejected.append(dict(frame_id=fid,reason='historical_decoded_hash'))
                continue
            instance=np.array(Image.open(paths['instance']),dtype=np.int64)
            disparity=np.array(Image.open(paths['disparity']),dtype=np.float32)/256.
            h,w=instance.shape
            assert decoded['left'].shape==decoded['right'].shape==(h,w,3)
            assert disparity.shape==(h,w)
            objects=[]
            for value in sorted(np.unique(instance).tolist()):
                category=value//256
                # Low-byte zero is a class/group region in the existing owning
                # annotation generator, not an explicit separated instance.
                if category not in groups or value%256==0:
                    continue
                mask=instance==value
                y,x=np.nonzero(mask)
                valid=mask & np.isfinite(disparity) & (disparity>0)
                if not valid.any():
                    continue
                objects.append(dict(instance_value=value,source_category=category,group=groups[category],
                    box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1],
                    valid_pixels=int(valid.sum()),foreground_pixels=int(mask.sum()),
                    gt_centre_shift=float(np.median(disparity[valid]))))
                counts[role+':'+groups[category]]=counts.get(role+':'+groups[category],0)+1
            records.append(dict(frame_id=fid,role=role,drive_id=None,drive_status='unknown',paths=paths,
                decoded_sha256=hashes,file_sha256={key:file_sha256(Path(path)) for key,path in paths.items()},
                image_hw=[h,w],objects=objects,calibration=original['calibration'],
                supervision='explicit original KITTI instance IDs and disp_occ_0, supervised only on disp_noc_0 support; no derived right boxes or pseudo labels',
                source_split_sha256=file_sha256(source)))
    assert not ({r['frame_id'] for r in records if r['role']=='train'} & {r['frame_id'] for r in records if r['role']=='selection'})
    (a.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    report=dict(train_frames=sum(r['role']=='train' for r in records),selection_frames=sum(r['role']=='selection' for r in records),
                objects=counts,rejected=rejected,historical_frames_excluded=len(exclude_ids),decoded_hash_exclusion=True,
                drive_independence_verified=False,pretraining_exposure='unknown',formal_holdout_available=False,
                checkpoint_selection='fixed endpoint2000; selection metrics descriptive only; historical40 never used for selection',
                labels='Only explicit foreground semantic instance IDs; no detector/Mask supervision, unknown regions not negatives',
                rider_semantics='25 retained as rider separately; no unvalidated merge with a bicycle',
                manifest_sha256=file_sha256(a.output/'manifest.json'))
    (a.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
