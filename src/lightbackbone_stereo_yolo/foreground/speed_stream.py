"""Arrival-cohort measurement; no model, GPU, or deployment claims."""
from math import isfinite
from queue import Queue
from threading import Thread
from time import perf_counter, sleep


def stats(values):
    values = sorted(values)
    def percentile(p):
        if not values: return None
        x = (len(values)-1)*p
        lo = int(x)
        return values[lo] + (values[min(lo+1,len(values)-1)]-values[lo])*(x-lo)
    return dict(count=len(values), p50_ms=percentile(.5), p95_ms=percentile(.95),
                mean_ms=sum(values)/len(values) if values else None,
                max_ms=max(values) if values else None)


def summarize_cohort(rows, arrivals, cutoff_s):
    if not arrivals or not isfinite(cutoff_s) or any(not isfinite(x) or x < 0 or x >= cutoff_s for x in arrivals):
        raise ValueError('finite nonempty arrival cohort before cutoff required')
    if any(a >= b for a,b in zip(arrivals,arrivals[1:])):
        raise ValueError('arrivals must increase')
    seen = set()
    for r in rows:
        i = r['seq']
        if not isinstance(i,int) or i in seen or not 0 <= i < len(arrivals):
            raise ValueError('invalid or duplicate sequence id')
        seen.add(i)
        if r['status'] not in ('ok','error','timeout','pending'):
            raise ValueError('invalid status')
        clocks = [r[key] for key in ('arrival','enqueue','start','done') if r.get(key) is not None]
        if any(not isfinite(v) for v in clocks) or any(a>b for a,b in zip(clocks,clocks[1:])):
            raise ValueError('invalid timestamp order')
        if abs(r['arrival']-arrivals[i]) > 1e-9:
            raise ValueError('arrival differs from frozen schedule')
        if r['status']=='ok' and any(r.get(key) is None for key in ('enqueue','start','done')):
            raise ValueError('successful delivery requires all clock records')
    valid = [r for r in rows if r['status']=='ok']
    service = stats([(r['done']-r['start'])*1000 for r in valid])
    waiting = stats([(r['start']-r['arrival'])*1000 for r in valid])
    total = stats([(r['done']-r['arrival'])*1000 for r in valid])
    terminal = [r for r in rows if r.get('done') is not None]
    full = len(valid)==len(arrivals)
    p95 = total['p95_ms'] if full else None
    complete_at_cutoff = sum(r['done']<=cutoff_s+1e-9 for r in valid)
    terminal_at_cutoff = sum(r['done']<=cutoff_s+1e-9 for r in terminal)
    end = max([cutoff_s]+[r['done'] for r in terminal])
    events = [(r['enqueue'],1) for r in rows if r.get('enqueue') is not None] + [(r['start'],-1) for r in rows if r.get('start') is not None]
    grouped = {}
    for t,delta in events: grouped[t] = grouped.get(t,0)+delta
    curve = []
    depth = 0
    for t,delta in sorted(grouped.items()):
        depth += delta
        curve.append(dict(time_s=t, waiting_frames=depth))
    dispatch_ok = len(rows)==len(arrivals) and all(r.get('enqueue') is not None and r['enqueue']<cutoff_s for r in rows)
    return dict(expected=len(arrivals), recorded=len(rows), completed_at_cutoff=complete_at_cutoff,
        completed_final=len(valid), errors=sum(r['status']=='error' for r in rows),
        unfinished_final=len(arrivals)-len(terminal), remaining_at_cutoff=len(arrivals)-terminal_at_cutoff,
        service=service, waiting=waiting, completed_only_e2e=total, full_cohort_p95_ms=p95,
        fully_evaluable=full, target_pass=bool(full and dispatch_ok and p95<150.),
        drain_s=end-cutoff_s, throughput_at_cutoff_fps=complete_at_cutoff/cutoff_s,
        tail_backlog=terminal_at_cutoff<len(arrivals), queue_curve=curve,
        queue_definition='actually enqueued and not started; excludes in-service frames',
        runtime_state='inspect segmented queue/throughput; tail backlog alone is not overload',
        percentile_method='linear', dispatch_within_window=dispatch_ok)


def run_replay(items, callback, *, rate_hz=5.):
    """Independent-clock producer; callback must return only after CPU delivery.

    Returns raw relative timestamps. Errors are retained; callback output is not
    silently marked valid when its frame_status is failed. No CUDA configuration
    or model state is shared with the caller's old experiments.
    """
    if not items or not isfinite(rate_hz) or rate_hz<=0:
        raise ValueError('nonempty items and positive finite rate required')
    arrivals = [i/rate_hz for i in range(len(items))]
    queue = Queue()
    rows = []
    origin = perf_counter()
    def worker():
        while True:
            task = queue.get()
            if task is None: break
            i,item,enqueued = task
            row = dict(seq=i,arrival=arrivals[i],enqueue=enqueued,start=perf_counter()-origin)
            try:
                result = callback(item)
                state = result.get('frame_status') if isinstance(result,dict) else getattr(result,'frame_status',None)
                row['status'] = 'error' if state=='failed' else 'ok'
                if isinstance(result,dict): row['metadata']=result
                if state=='failed': row['error']='frame-level runtime failure'
            except Exception as error:
                row.update(status='error',error=type(error).__name__+': '+str(error))
            row['done']=perf_counter()-origin
            rows.append(row)
    thread = Thread(target=worker, name='local-speed-consumer')
    thread.start()
    try:
        for i,item in enumerate(items):
            delay = origin+arrivals[i]-perf_counter()
            if delay>0: sleep(delay)
            queue.put((i,item,perf_counter()-origin))
    finally:
        queue.put(None)
        thread.join()
    return rows,arrivals,len(items)/rate_hz
