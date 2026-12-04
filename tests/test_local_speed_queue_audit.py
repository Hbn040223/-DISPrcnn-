from lightbackbone_stereo_yolo.foreground.speed_queue_audit import audit_queue

def rows(services):
    end=0;result=[]
    for i,service in enumerate(services):
        arrival=i*.2;start=max(arrival,end);end=start+service
        result.append(dict(seq=i,arrival=arrival,start=start,done=end,status='ok'))
    return result

def test_continuous_overload_is_distinct_from_one_tail_slow_frame():
    slow=audit_queue(rows([.25]*600),[i*.2 for i in range(600)],120)
    tail=audit_queue(rows([.05]*599+[.4]),[i*.2 for i in range(600)],120)
    assert slow['continuous_growth_at_sample_resolution'] and slow['tail_backlog']
    assert tail['tail_backlog'] and not tail['continuous_growth_at_sample_resolution']

def test_recovered_bursts_are_not_called_continuous_overload():
    services=[.05]*600
    for i in (100,200,300):services[i]=2.
    report=audit_queue(rows(services),[i*.2 for i in range(600)],120)
    assert not report['tail_backlog'] and not report['continuous_growth_at_sample_resolution']
