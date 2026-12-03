"""Episode-budget and plateau stops at completed PPO rollout boundaries."""
import json
import time


def episode_progress(episodes,target,window=10,final_stage=False):
    windows=[];best=-1.;flat=0
    for start in range(0,len(episodes)-window+1,window):
        group=episodes[start:start+window];wins=sum(bool(row.get('task_success')) for row in group)
        rate=wins/window
        progress=sum(min(7,len(row.get('task_milestones',[]))) for row in group)/(7*window) if final_stage else rate
        improved=progress>best;flat=0 if improved else flat+1;best=max(best,progress)
        windows.append(dict(first_episode=start+1,last_episode=start+window,successes=wins,rate=rate,progress_score=progress,improved=improved,flat_windows=flat))
    reason='episode_target' if len(episodes)>=target else ('milestone_progress_plateau' if final_stage else 'pickup_success_plateau') if len(windows)>=3 and flat>=2 else None
    return dict(target_episodes=target,completed_episodes=len(episodes),successes=sum(bool(e.get('task_success')) for e in episodes),
        windows=windows,stop_reason=reason,stop_boundary='after PPO optimization; may exceed episode target within final rollout')


class EpisodeBudgetMixin:
    def configure_episode_budget(self,target,final_stage=False,plateau_stop=True):
        self.episode_target=target;self.final_stage=final_stage;self.plateau_stop=plateau_stop;self.curriculum_progress=None;self.curriculum_stop_reason=None
    def check_stop(self):
        super().check_stop()
        if getattr(self,'curriculum_stop_reason',None):self.stopped=True;raise KeyboardInterrupt()
    def after_update(self,scope):
        super().after_update(scope)
        if not getattr(self,'episode_target',0):return
        self.curriculum_progress=episode_progress(self.episodes,self.episode_target,final_stage=self.final_stage)
        if not self.plateau_stop and self.curriculum_progress['stop_reason'] not in (None,'episode_target'):
            self.curriculum_progress['plateau_would_stop']=self.curriculum_progress['stop_reason'];self.curriculum_progress['stop_reason']=None
        self.curriculum_progress['plateau_stop_enabled']=self.plateau_stop
        self.curriculum_progress.update(decisions=self.interactions-self.initial_step,updates=self.updates-self.initial_updates,
            wall_seconds=time.monotonic()-self.started,checkpoint=str(self.output/'last.pt'))
        temporary=self.output/'curriculum_progress.json.tmp'
        temporary.write_text(json.dumps(self.curriculum_progress,indent=2)+'\n');temporary.replace(self.output/'curriculum_progress.json')
        self.curriculum_stop_reason=self.curriculum_progress['stop_reason']
        if self.curriculum_stop_reason:self.save(scope)
