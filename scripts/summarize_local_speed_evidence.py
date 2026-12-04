"""Compact auditable tables from completed isolated runs; never select fast repeats."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    from lightbackbone_stereo_yolo.foreground.speed_queue_audit import audit_queue
    from lightbackbone_stereo_yolo.foreground.speed_stream import stats
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    output=dict(scope='server diagnostics, no board or independent field acceptance',streams=[],paired=[],quality=[],attribution=[],training=[],checkpoint_matrices=[],microbenchmarks=[],sources=[])
    for f in sorted(a.evidence.rglob('*.json')):
        r=json.loads(f.read_text(encoding='utf-8-sig'))
        if not isinstance(r,dict):
            if f.name.endswith('attribution.json'):
                output['attribution'].append(dict(path=f.relative_to(a.evidence).as_posix(),rows=r))
            continue
        record=None
        if 'full_cohort_p95_ms' in r and 'rows' in r:
            counts=Counter(r['actual_window_counts'])
            record={k:r.get(k) for k in ('variant','mode','expected','recorded','completed_at_cutoff','completed_final','errors','unfinished_final','remaining_at_cutoff','service','waiting','completed_only_e2e','full_cohort_p95_ms','fully_evaluable','target_pass','drain_s','throughput_at_cutoff_fps','source_frames','actual_all_at_least18','actual_all_exactly18','gpu_before','gpu_after','byte_preparation','cpu_metadata','weights')}
            record.update(path=f.relative_to(a.evidence).as_posix(),window_histogram=dict(sorted(counts.items())),queue_audit=audit_queue(r['rows'],r['arrivals'],r['cutoff_s']))
            record['per_source']={fid:dict(count=sum(s==fid for s in [r['source_frames'][i%len(r['source_frames'])] for i in range(len(r['rows']))]),e2e=stats([(row['done']-r['arrivals'][i])*1000 for i,row in enumerate(r['rows']) if r['source_frames'][i%len(r['source_frames'])]==fid and row['status']=='ok'])) for fid in r['source_frames']}
            output['streams'].append(record)
        elif 'observations' in r and 'variants' in r:
            record=dict(path=f.relative_to(a.evidence).as_posix(),variants=r['variants'],all_pairs_exact=r['all_pairs_exact'],pairs=len(r['comparisons']),timings={label:stats([x['wall_ms'] for x in r['observations'] if x['variant']==label]) for label in r['variants']},per_frame=r.get('summary'))
            output['paired'].append(record)
        elif 'quality_classification' in r:
            record={k:r.get(k) for k in ('provenance','summary','observed_regressions','missing_support','quality_classification','formal_acceptance')}
            record['path']=f.relative_to(a.evidence).as_posix();output['quality'].append(record)
        elif 'effective_steps' in r and 'frozen_detector_before' in r:
            record=dict(path=f.relative_to(a.evidence).as_posix(),result=r)
            output['training'].append(record)
        elif 'checkpoints' in r and 'complete' in r:
            record=dict(path=f.relative_to(a.evidence).as_posix(),result=r)
            output['checkpoint_matrices'].append(record)
        elif 'windows' in r and ('input_kind' in r or r.get('kind')=='balanced-head-only'):
            def compact(window):
                return {k:v for k,v in window.items() if 'samples' not in k}
            record=dict(path=f.relative_to(a.evidence).as_posix(),metadata={k:v for k,v in r.items() if k not in ('windows','orders')},windows={k:compact(v) for k,v in r['windows'].items()})
            output['microbenchmarks'].append(record)
        if record is not None:
            output['sources'].append(dict(path=f.relative_to(a.evidence).as_posix(),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Server replay ledger','', 'All arrival-cohort samples, including drain. Each row is a separate run. Shared GPU conditions differ; these are not board acceptance.','', '| Run | Model / mode | W | Service P95 ms | Wait P95 ms | E2E P95 ms | Cutoff / final | Drain s |','|---|---|---|---:|---:|---:|---|---:|']
    for r in output['streams']:
        lines.append('| {} | {} / {} | {} | {:.2f} | {:.2f} | {:.2f} | {} / {} | {:.3f} |'.format(r['path'].split('/')[0],r['variant'],r['mode'],','.join(str(k) for k in r['window_histogram']),r['service']['p95_ms'],r['waiting']['p95_ms'],r['full_cohort_p95_ms'],r['completed_at_cutoff'],r['completed_final'],r['drain_s']))
    a.output.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(streams=len(output['streams']),paired=len(output['paired']),quality=len(output['quality']))))


if __name__=='__main__':main()
