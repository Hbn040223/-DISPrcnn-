"""Queue diagnostics supplement, never replace, the whole arrival-cohort P95."""

def audit_queue(rows,arrivals,cutoff):
    if cutoff<=0 or not arrivals:raise ValueError('nonempty bounded arrival cohort required')
    by_id={r['seq']:r for r in rows}
    def backlog(t):
        return sum(a<=t and (by_id.get(i,{}).get('done') is None or by_id[i]['done']>t) for i,a in enumerate(arrivals))
    points=[cutoff*(.5+i/12) for i in range(7)]
    depths=[backlog(t) for t in points]
    start=cutoff/2
    terminal=[r for r in rows if r.get('done') is not None and start<=r['done']<cutoff]
    successful=[r for r in terminal if r['status']=='ok']
    arrivals_in_half=sum(start<=a<cutoff for a in arrivals)
    rate=arrivals_in_half/(cutoff-start)
    throughput=len(terminal)/(cutoff-start)
    continuous=all(a<b for a,b in zip(depths,depths[1:])) and throughput<rate
    return dict(tail_backlog=backlog(cutoff)>0,continuous_growth_at_sample_resolution=continuous,
        logical_backlog_samples=[dict(time_s=t,scheduled_arrivals_not_terminal=n) for t,n in zip(points,depths)],
        sampling_interval_s=cutoff/12,half_window_arrival_rate_fps=rate,half_window_terminal_throughput_fps=throughput,
        half_window_successful_throughput_fps=len(successful)/(cutoff-start),
        net_backlog_growth=depths[-1]-depths[0],
        qualification='Continuous growth is a sufficient sampled observation; nonmonotonic cases remain bursty/uncertain. No latency acceptance from queue state.')
