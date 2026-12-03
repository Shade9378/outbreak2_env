"""Operational early-stop rule based on actual entries rather than door proximity."""
import statistics


class EntryProgressMonitor:
    def __init__(self,target=50):
        self.target=target;self.processed=0;self.history=[];self.best_count=None;self.best_time=None;self.flat=0

    def observe(self,rows):
        while len(rows)>=self.processed+10:
            group=rows[self.processed:self.processed+10];success=[row for row in group if row['task_success']]
            times=[(row['game_counter']-row['episode_start_counter'])/30 for row in success
                if row.get('game_counter') is not None and row.get('episode_start_counter') is not None]
            duration=statistics.median(times) if times else None;count=len(success)
            improved=self.best_count is None or count>self.best_count or (duration is not None and
                (self.best_time is None or duration<.8*self.best_time))
            self.flat=0 if improved else self.flat+1
            self.best_count=count if self.best_count is None else max(count,self.best_count)
            if duration is not None:self.best_time=duration if self.best_time is None else min(duration,self.best_time)
            self.processed+=10
            self.history.append(dict(through_episode=self.processed,entries=count,median_entry_seconds=duration,
                measured_improvement=improved,flat_windows=self.flat))
        if len(rows)>=self.target:return 'episode_target'
        if len(rows)>=20 and not any(row['task_success'] for row in rows):return 'no_actual_entries_after_20'
        if self.processed>=30 and self.flat>=2:return 'no_entry_improvement'
        return None
