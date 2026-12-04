import pytest
from lightbackbone_stereo_yolo.foreground.speed_stream import summarize_cohort, run_replay

def rows_for(services, period=.2):
    finish = 0.
    rows = []
    for i, service in enumerate(services):
        arrival = i * period
        start = max(finish, arrival)
        finish = start + service
        rows.append(dict(seq=i, arrival=arrival, enqueue=arrival, start=start, done=finish, status='ok'))
    return rows

def test_drained_frames_remain():
    r = summarize_cohort(rows_for([.25]*600), [i*.2 for i in range(600)], 120.)
    assert r['full_cohort_p95_ms'] == pytest.approx(28702.5)
    assert r['completed_at_cutoff'] == 480
    assert r['completed_final'] == 600
    assert r['drain_s'] == pytest.approx(30.)
    assert not r['target_pass']

def test_service_is_not_e2e():
    s = [.1]*100
    for i in (10,40,70): s[i] = .28
    r = summarize_cohort(rows_for(s), [i*.2 for i in range(100)], 20.)
    assert r['service']['p95_ms'] == pytest.approx(100.)
    assert r['full_cohort_p95_ms'] == pytest.approx(180.)
    assert not r['target_pass']

@pytest.mark.parametrize('kind', ['missing','error'])
def test_failure_does_not_disappear(kind):
    rows = rows_for([.1]*10)
    if kind == 'missing': rows.pop()
    else: rows[-1]['status'] = 'error'
    r = summarize_cohort(rows, [i*.2 for i in range(10)], 2.)
    assert r['full_cohort_p95_ms'] is None
    assert not r['target_pass']

def test_not_started_pending_frame_stays_in_cohort():
    rows=rows_for([.1,.1])
    rows[-1].update(status='pending',enqueue=None,start=None,done=None)
    r=summarize_cohort(rows,[0.,.2],.4)
    assert r['recorded']==r['expected']==2
    assert r['unfinished_final']==1
    assert r['full_cohort_p95_ms'] is None
    assert not r['target_pass']

def test_invalid_records_rejected():
    rows = rows_for([.1]*2)
    with pytest.raises(ValueError): summarize_cohort(rows+rows[:1], [0.,.2], .4)
    rows[0]['start'] = -.1
    with pytest.raises(ValueError): summarize_cohort(rows, [0.,.2], .4)

def test_independent_replay_retains_errors():
    def callback(item):
        if item == 1: raise RuntimeError('example')
        return {'frame_status':'complete'}
    rows, arrivals, cutoff = run_replay([0,1,2], callback, rate_hz=1000.)
    assert len(rows) == 3
    assert arrivals == pytest.approx([0.,.001,.002])
    assert cutoff == .003
    assert [r['status'] for r in rows] == ['ok','error','ok']

def test_stable_pass_and_late_dispatch_fails():
    assert summarize_cohort(rows_for([.14]*10), [i*.2 for i in range(10)], 2.)['target_pass']
    rows = rows_for([.1]*10)
    rows[0].update(enqueue=2.1,start=2.1,done=2.2)
    assert not summarize_cohort(rows, [i*.2 for i in range(10)], 2.)['target_pass']
