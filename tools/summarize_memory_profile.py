"""Summarize observed process plateaus without importing model libraries."""
import argparse
import json
from pathlib import Path
import statistics

MIB=1024**2


def trend(points):
    start=points[0][0];x=[(t-start)/60000 for t,_ in points];y=[v/MIB for _,v in points]
    mean=statistics.mean(x);den=sum((v-mean)**2 for v in x)
    slope=sum((t-mean)*(v-statistics.mean(y)) for t,v in zip(x,y))/den if den else None
    third=max(1,len(y)//3);delta=statistics.median(y[-third:])-statistics.median(y[:third])
    duration=x[-1]
    return dict(samples=len(y),observed_minutes=duration,first_third_median_mib=statistics.median(y[:third]),
        last_third_median_mib=statistics.median(y[-third:]),median_change_mib=delta,
        linear_slope_mib_per_minute=slope,min_mib=min(y),max_mib=max(y),
        assessment=('insufficient_window' if duration<1.5 else
                    'bounded_in_observed_window' if abs(delta)<=64 and abs(slope)<=8 else 'growth_or_change_requires_review'))


def summarize(folder):
    rows=[json.loads(line) for line in (folder/'samples.jsonl').read_text().splitlines()]
    result=dict(warmup_seconds=60,minimum_postwarmup_seconds=90,
        criteria='abs(first/last-third median change)<=64MiB AND abs(linear slope)<=8MiB/min',devices={},
        limitation='Finite-window evidence cannot prove leak absence over a 100k run; system commit includes other applications and driver/system allocations')
    for device in ('cpu','cuda'):
        active=[r for r in rows if r['device']==device and any(p['role']=='trainer' for p in r['processes'])]
        if not active:continue
        cutoff=active[0]['unix_ms']+60000
        warm=[r for r in active if r['unix_ms']>=cutoff]
        d=dict(sample_count=len(active),observed_seconds=(active[-1]['unix_ms']-active[0]['unix_ms'])/1000,roles={})
        for role in ('trainer','launcher','emulator'):
            points=[(r['unix_ms'],p['private_bytes']) for r in warm for p in r['processes'] if p['role']==role]
            if points:d['roles'][role]=trend(points)
        d['system_commit_limit_changed']=len({r['system_commit_limit_bytes'] for r in active})>1
        phase=[r for r in rows if r['device'] in (device,device+'_baseline',device+'_cleanup')]
        d['commit_limit_first_bytes']=phase[0]['system_commit_limit_bytes']
        d['commit_limit_after_cleanup_bytes']=phase[-1]['system_commit_limit_bytes']
        d['commit_limit_change_including_cleanup_bytes']=phase[-1]['system_commit_limit_bytes']-phase[0]['system_commit_limit_bytes']
        if warm:
            d['system_commit']=trend([(r['unix_ms'],r['system_committed_bytes']) for r in warm])
            d['unattributed_system_commit']=trend([(r['unix_ms'],r['system_committed_bytes']-sum(p['private_bytes'] for p in r['processes'])) for r in warm])
        metrics=folder/device/'updates.jsonl'
        if metrics.exists():
            updates=[json.loads(line) for line in metrics.read_text().splitlines()]
            d['optimizer_updates']=len(updates)
            d['gpu_allocator']={key:dict(first=updates[0].get(key),last=updates[-1].get(key),max=max(u.get(key,0) for u in updates))
                for key in ('cuda_allocated_bytes','cuda_reserved_bytes','cuda_peak_allocated_bytes')} if updates else {}
        summary=folder/device/'summary.json'
        if summary.exists():
            s=json.loads(summary.read_text());d['run_status']=s['status'];d['stop_reason']=s.get('resource_stop_reason');d['error']=s.get('error');d['decisions']=s['steps_this_run']
        result['devices'][device]=d
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('folder',type=Path);args=parser.parse_args()
    report=summarize(args.folder)
    (args.folder/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
