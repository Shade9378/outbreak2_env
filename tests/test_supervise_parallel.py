import contextlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from tools import supervise_parallel as runner


class SupervisorTests(unittest.TestCase):
    def test_headroom_and_job_commit_baseline_do_not_get_relaxed(self):
        memory=dict(physical_available=7*runner.GIB,commit_available=7*runner.GIB,commit_limit=40*runner.GIB)
        self.assertTrue(runner.headroom_ready(memory,40*runner.GIB,.125*runner.GIB))
        self.assertFalse(runner.headroom_ready(dict(memory,commit_available=2*runner.GIB),40*runner.GIB,.125*runner.GIB))
        with self.assertRaisesRegex(RuntimeError,'commit limit expanded'):
            runner.headroom_ready(dict(memory,commit_limit=41*runner.GIB),40*runner.GIB,.125*runner.GIB)

    def test_only_clean_resource_stops_are_retryable(self):
        result=dict(status='failed',all_workers_stopped=True,ports_closed=True,source_unchanged={'source':True})
        summary=dict(resource_stop_reason='Windows memory headroom is too low')
        self.assertEqual(runner.classify_result(result,summary),'wait_resources')
        self.assertEqual(runner.classify_result(result,dict(summary,status='stopped',resource_stop_reason='Physical RAM reserve: 1.5 GiB')),'wait_resources')
        self.assertEqual(runner.classify_result(dict(result,ports_closed=False),summary),'halt_cleanup')
        self.assertEqual(runner.classify_result(dict(result,source_unchanged={}),summary),'halt_integrity')
        self.assertEqual(runner.classify_result(result,dict(error='native input fault')),'halt_error')
        self.assertEqual(runner.classify_result(result,dict(checkpoint_error='failed')),'halt_checkpoint')
        self.assertEqual(runner.classify_result(result,dict(resource_stop_reason='Windows memory commit limit expanded')),'halt_error')

    def test_resource_resume_preserves_checkpoint_and_remaining_episode_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'derived/verification/job';source=root/'source.pt'
            def checkpoint(path,text):
                path.parent.mkdir(parents=True,exist_ok=True)
                with zipfile.ZipFile(path,'w') as archive:archive.writestr('state',text)
            checkpoint(source,'source');clock=SimpleNamespace(now=0);calls=[]
            def start(command,**kwargs):
                calls.append((command,kwargs,clock.now))
                target=Path(command[command.index('--output')+1]);checkpoint(target/'training/last.pt',str(len(calls)))
                summary=dict(episodes=[dict(task_success=len(calls)==2,task_milestones=[])],steps_this_run=512,
                    updates_this_run=1,checkpoint_error=None,error=None)
                if len(calls)==1:summary['resource_stop_reason']='Windows memory headroom is too low'
                result=dict(status='failed' if len(calls)==1 else 'complete',all_workers_stopped=True,ports_closed=True,
                    source_unchanged={'source':True},training_result=summary)
                (target/'result.json').write_text(json.dumps(result))
                return SimpleNamespace(pid=123,poll=lambda:0,returncode=0)
            memory=dict(physical_available=9*runner.GIB,commit_available=9*runner.GIB,commit_limit=40*runner.GIB)
            args=['runner','--checkpoint',str(source),'--output',str(output),'--episodes','2','--max-seconds','1200',
                '--baseline-commit-limit',str(40*runner.GIB)]
            with patch.object(runner,'ROOT',root),patch('sys.argv',args),patch.object(runner,'windows_memory',return_value=memory),\
                 patch.object(runner.time,'monotonic',side_effect=lambda:clock.now),\
                 patch.object(runner.time,'sleep',side_effect=lambda seconds:setattr(clock,'now',clock.now+seconds)),\
                 patch.object(runner.shutil,'disk_usage',return_value=SimpleNamespace(free=20*runner.GIB)),\
                 patch.object(runner.subprocess,'Popen',side_effect=start),\
                 patch.dict(os.environ,{'PCSX_RL_COMMIT_HEADROOM_MIB':'4096','PCSX_RL_COMMIT_GROWTH_GIB':'.0625'}),\
                 contextlib.redirect_stdout(io.StringIO()):runner.main()
            status=json.loads((output/'status.json').read_text())
            self.assertEqual(status['status'],'complete');self.assertEqual(status['completed_episodes'],2)
            self.assertEqual(status['baseline_commit_limit'],40*runner.GIB)
            self.assertEqual([c[0][c[0].index('--episodes')+1] for c in calls],['2','1'])
            self.assertGreaterEqual(calls[0][2],60);self.assertGreaterEqual(calls[1][2],120)
            self.assertEqual(Path(calls[1][0][calls[1][0].index('--checkpoint')+1]).resolve(),(output/'attempt_01/training/last.pt').resolve())
            self.assertEqual(calls[0][1]['env']['PCSX_RL_COMMIT_HEADROOM_MIB'],'4096.0')
            self.assertEqual(calls[0][1]['env']['PCSX_RL_COMMIT_GROWTH_GIB'],'0.0625')

    def test_watchdog_resource_interrupt_is_not_hidden_by_budget_wrapper(self):
        result=dict(status='failed',all_workers_stopped=True,ports_closed=True,source_unchanged={'source':True},
            error='RuntimeError: Parallel training did not finish its decision budget',
            watchdog_failures=['ResourceLimitError: Windows memory headroom is too low for sustained training'])
        summary=dict(status='interrupted',error=None,checkpoint_error=None)
        self.assertEqual(runner.classify_result(result,summary),'wait_resources')
        self.assertEqual(runner.classify_result(result,dict(summary,status='stopped',resource_stop_reason='Physical RAM reserve: 1.5 GiB')),'wait_resources')
        self.assertEqual(runner.classify_result(result,dict(summary,error='animation timeout')),'halt_error')
        self.assertEqual(runner.classify_result(dict(result,error='native input fault'),summary),'halt_error')
        self.assertEqual(runner.classify_result(dict(result,watchdog_failures=['Windows memory commit limit expanded']),summary),'halt_error')
        self.assertEqual(runner.classify_result(dict(result,watchdog_failures=result['watchdog_failures']+['native input fault']),summary),'halt_error')
        self.assertEqual(runner.classify_result(dict(result,ports_closed=False),summary),'halt_cleanup')

    def test_low_memory_waits_without_launch_and_user_stop_is_preserved(self):
        for stop in (False,True):
            with self.subTest(stop=stop),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);output=root/'derived/verification/job';source=root/'source.pt'
                with zipfile.ZipFile(source,'w') as archive:archive.writestr('state','source')
                marker=root/'STOP_PARALLEL_TRAINING'
                if stop:marker.write_text('keep')
                clock=SimpleNamespace(now=0)
                memory=dict(physical_available=2*runner.GIB,commit_available=2*runner.GIB,commit_limit=40*runner.GIB)
                args=['runner','--checkpoint',str(source),'--output',str(output),'--max-seconds','120']
                with patch.object(runner,'ROOT',root),patch('sys.argv',args),patch.object(runner,'windows_memory',return_value=memory),\
                     patch.object(runner.time,'monotonic',side_effect=lambda:clock.now),\
                     patch.object(runner.time,'sleep',side_effect=lambda seconds:setattr(clock,'now',clock.now+seconds)),\
                     patch.object(runner.subprocess,'Popen') as launch,contextlib.redirect_stdout(io.StringIO()):runner.main()
                launch.assert_not_called();state=json.loads((output/'status.json').read_text())
                self.assertEqual(state['status'],'stopped_by_user' if stop else 'wall_budget')
                if stop:self.assertEqual(marker.read_text(),'keep')


if __name__=='__main__':unittest.main()
