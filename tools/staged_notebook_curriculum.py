"""Promote entry, pickup and zoo-entry skills only after frozen mastery checks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import math
from tools.storage_guard import StorageGuard


def mastery(case):
    rows=case.get('episodes',[])
    return case.get('checkpoint_unchanged') is True and len(rows)==20 and all(row.get('minimum_health')==2000 for row in rows) and all(sum(row['success'] for row in rows[start:start+10])>=9 for start in (0,10))


def choose_screen(report):
    if report.get('status')!='complete' or report.get('training') is not False:raise ValueError('Completed frozen entry screening required')
    cases=report['cases']
    if any(not case.get('checkpoint_unchanged') for case in cases):raise ValueError('Screening checkpoint hash changed')
    def rank(case):
        successful=[row['decisions'] for row in case['episodes'] if row['success']]
        return (case['successes']/len(case['episodes']),-sum(successful)/len(successful) if successful else -float('inf'))
    return max(cases,key=rank)


def cleanup_private(allowed):
    import psutil
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    owned=json.loads(Path(manifest['environment_config']).read_text()).get('owned_process',{})
    try:process=psutil.Process(owned['pid'])
    except (psutil.NoSuchProcess,KeyError):return
    if (owned['pid'],owned['created']) not in allowed:return
    if process.create_time()!=owned['created'] or Path(process.exe()).resolve()!=Path(manifest['executable']).resolve():
        raise RuntimeError('Private process identity mismatch during supervisor cleanup')
    process.terminate();process.wait(timeout=10)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--entry-screen',type=Path,required=True)
    p.add_argument('--speed',type=float,default=10);p.add_argument('--max-stage-episodes',type=int,default=50)
    p.add_argument('--max-seconds',type=float,default=14400);a=p.parse_args()
    if not 10<=a.max_stage_episodes<=50 or a.max_stage_episodes%10:p.error('Stage budget must be 10..50 in ten-episode chunks')
    if not math.isfinite(a.max_seconds) or not 0<a.max_seconds<=14400:p.error('Whole curriculum wall budget must be positive and at most four hours')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    selected=choose_screen(json.loads(a.entry_screen.read_text()));checkpoint=Path(selected['checkpoint'])
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=selected['sha256']:raise ValueError('Selected entry source changed')
    report=dict(status='running',selected_entry=selected,selection_rule='Screening success rate, then mean successful entry decisions',
        criterion='Two consecutive frozen sampled ten-episode batches, at least nine successes in each',
        evaluation_mode='sample',requested_speed=a.speed,stages=[],demonstrations=False)
    started=time.monotonic();serial=0;owned_processes=set()
    stop=Path('STOP_POLICY');curriculum_stop=Path('STOP_CURRICULUM')
    def persist():(a.output/'curriculum.json').write_text(json.dumps(report,indent=2)+'\n')
    def track(child):
        import psutil
        try:
            manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
            owned=json.loads(Path(manifest['environment_config']).read_text())['owned_process']
            process=psutil.Process(owned['pid'])
            if process.ppid()==child.pid and process.create_time()==owned['created'] and Path(process.exe()).resolve()==Path(manifest['executable']).resolve():
                owned_processes.add((owned['pid'],owned['created']))
        except (OSError,KeyError,ValueError,psutil.Error):pass
    def run(module,arguments,log):
        guard.check(force=True)
        if stop.exists() or curriculum_stop.exists():raise KeyboardInterrupt()
        if time.monotonic()-started>=a.max_seconds:raise TimeoutError('Whole curriculum wall budget')
        with log.open('w') as stream:
            child=subprocess.Popen([sys.executable,'tools/project.py',module,*map(str,arguments)],stdout=stream,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
            try:
                while child.poll() is None:
                    track(child)
                    guard.check()
                    if stop.exists() or curriculum_stop.exists():raise KeyboardInterrupt()
                    if time.monotonic()-started>=a.max_seconds:raise TimeoutError('Whole curriculum wall budget')
                    time.sleep(.2)
            except BaseException:
                track(child)
                stop.write_text('Curriculum supervisor requested stop\n')
                curriculum_stop.write_text('Curriculum supervisor requested stop\n')
                try:child.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    cleanup_private(owned_processes);child.terminate();child.wait(timeout=10)
                raise
        if child.returncode:raise RuntimeError(f'{module} failed; inspect {log}')
    def evaluate(path,directory,seed):
        run('tools.evaluate_curriculum_policy',['--checkpoints',path,'--episodes',20,'--mode','sample','--seed',seed,
            '--speed',a.speed,'--max-seconds',min(2400,a.max_seconds-(time.monotonic()-started)),'--stop-file',curriculum_stop,
            '--output',directory],directory.with_suffix('.log'))
        result=json.loads((directory/'evaluation.json').read_text())
        if result['status']!='complete' or not all(result['source_unchanged'].values()) or not result.get('private_process_stopped'):
            raise RuntimeError('Incomplete or unsafe frozen mastery evaluation')
        case=result['cases'][0]
        return dict(artifact=str(directory/'evaluation.json'),successes=case['successes'],
            sha256=case['sha256'],
            windows=[sum(r['success'] for r in case['episodes'][start:start+10]) for start in (0,10)],mastered=mastery(case))
    try:
        for marker in (stop,curriculum_stop):
            if marker.exists():shutil.copyfile(marker,a.output/(marker.name+'_previous.txt'));marker.unlink()
        persist()
        for stage in ('entry','pickup','exit','zoo'):
            row=dict(stage=stage,source_checkpoint=str(checkpoint),chunks=[],mastered=False);report['stages'].append(row);persist()
            if stage=='entry':
                baseline=evaluate(checkpoint,a.output/'entry_baseline',20270101);row['baseline']=baseline
                if baseline['mastered']:
                    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=baseline['sha256']:raise RuntimeError('Mastered entry checkpoint changed')
                    promoted=a.output/'entry_mastered.pt';shutil.copyfile(checkpoint,promoted);checkpoint=promoted
                    row['mastered']=True;row['promoted_checkpoint']=str(checkpoint);persist();continue
            if stage=='pickup':
                proof=a.output/'pickup_mechanical_proof'
                run('tools.probe_notebook_gate_flow',['--pickup-only','--speed',a.speed,'--stop-file',curriculum_stop,'--output',proof],
                    a.output/'pickup_mechanical_proof.log')
                evidence=json.loads((proof/'result.json').read_text())
                if not evidence.get('notebook_pickup_verified'):raise RuntimeError('Pickup terminal is not mechanically verified')
                row['mechanical_proof']=str(proof/'result.json');persist()
            if stage=='exit':
                proof=a.output/'exit_mechanical_proof'
                run('tools.probe_notebook_gate_flow',['--exit-only','--speed',a.speed,'--stop-file',curriculum_stop,'--output',proof],a.output/'exit_mechanical_proof.log')
                evidence=json.loads((proof/'result.json').read_text())
                if not evidence.get('restaurant_exit_verified'):raise RuntimeError('Qualified restaurant exit is not mechanically verified')
                row['mechanical_proof']=str(proof/'result.json');persist()
            if stage=='zoo':
                proof=a.output/'zoo_mechanical_proof'
                run('tools.probe_notebook_gate_flow',['--flow','--enter-zoo','--speed',a.speed,'--stop-file',curriculum_stop,'--output',proof],
                    a.output/'zoo_mechanical_proof.log')
                evidence=json.loads((proof/'result.json').read_text())
                if not evidence.get('zoo_entry_verified'):raise RuntimeError('Actual zoo entry is not mechanically verified')
                row['mechanical_proof']=str(proof/'result.json');persist()
            best=-1;flat=0
            for index in range(a.max_stage_episodes//10):
                remaining=a.max_stage_episodes-sum(chunk['episodes'] for chunk in row['chunks'])
                if remaining<=0:break
                serial+=1;directory=a.output/f'{stage}_chunk_{index+1:02d}'
                run('tools.train_curriculum_chunk',['--checkpoint',checkpoint,'--stage',stage,'--episodes',min(10,remaining),'--speed',a.speed,
                    '--max-seconds',min(3600,a.max_seconds-(time.monotonic()-started)),'--output',directory],directory.with_suffix('.log'))
                outcome=json.loads((directory/'result.json').read_text())
                if not outcome.get('restore_verified') or outcome['training']['resource_stop_reason'] is not None or not all(outcome['source_unchanged'].values()) or not outcome.get('checkpoint_source_unchanged'):
                    raise RuntimeError('Chunk restoration or resources invalid')
                candidate=directory/'training/last.pt';checkpoint=candidate
                count=outcome['successes'];rate=count/outcome['episodes'] if outcome['episodes'] else 0.
                improved=rate>best
                flat=0 if improved else flat+1;best=max(best,rate)
                item=dict(artifact=str(directory/'result.json'),episodes=outcome['episodes'],successes=count,improved=improved,flat_windows=flat)
                row['chunks'].append(item)
                if improved:
                    shutil.copyfile(candidate,a.output/f'{stage}_best_training.pt');row['best_training_checkpoint']=str(a.output/f'{stage}_best_training.pt')
                persist()
                if rate>=.8:
                    frozen=evaluate(candidate,a.output/f'{stage}_evaluation_{index+1:02d}',20270200+serial*100)
                    item['frozen_evaluation']=frozen;persist()
                    if frozen['mastered']:
                        if hashlib.sha256(candidate.read_bytes()).hexdigest()!=frozen['sha256']:raise RuntimeError('Mastered checkpoint changed')
                        promoted=a.output/f'{stage}_mastered.pt';shutil.copyfile(candidate,promoted)
                        row.update(mastered=True,promoted_checkpoint=str(promoted));checkpoint=promoted;persist();break
                if index>=2 and flat>=2:
                    row['stop_reason']='no_primary_goal_improvement';break
            if not row['mastered']:
                report.update(status='stopped',stop_reason=f'{stage}_not_mastered');persist();break
        else:report['status']='all_stages_mastered'
    except KeyboardInterrupt:report.update(status='stopped',stop_reason='operator_or_guard_stop')
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        try:cleanup_private(owned_processes)
        except Exception as exc:report.update(status='failed',cleanup_error=f'{type(exc).__name__}: {exc}')
        if not stop.exists():stop.write_text('Staged curriculum ended; explicit resume required\n')
        report.update(wall_seconds=time.monotonic()-started,resources=guard.report());persist()
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
