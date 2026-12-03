"""Document macros verify pages and recover early exits with bounded controls."""
from types import SimpleNamespace
import unittest
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from src.environment.semantic_actions import catalog
from src.environment.navigation_prompt_actions import NavigationPromptActionEnv


class DocumentEnv(gym.Env):
    action_space=spaces.Discrete(25)
    observation_space=spaces.Box(-1,1,(1,),np.float32)
    def __init__(self):
        self.catalog=catalog();self.owned=True;self.open=True;self.page=0;self.tab=3;self.stuck=False;self.calls=[];self.refresh()
    def refresh(self):
        state=dict(notebook_owned=self.owned,document_visible=self.open and self.tab==3,document_id=2,
            page=self.page,page_count=3,raw=dict(kind=int(self.open),tab=self.tab,mode=2))
        self._last=SimpleNamespace(diagnostics=dict(notebook_gate=state,ui=dict(active=self.open,valid=True)))
    def step(self,action):
        action=int(action);self.calls.append(action)
        if action==24:self.open=not self.open;self.tab=0
        elif action==25:self.tab=(self.tab+1)%3
        elif action==9 and self.open and self.tab==2:self.tab=3;self.page=0
        elif action==4 and self.open and self.tab==3 and not self.stuck:self.page=min(2,self.page+1)
        elif action==3 and self.open and self.tab==3:self.page=max(0,self.page-1)
        elif action==10:self.open=False
        self.refresh()
        return np.zeros(1,np.float32),0.,False,False,dict(diagnostics=self._last.diagnostics,
            total_elapsed_updates=4,semantic_phases=[dict(input_applied=True)])


class NotebookPromptTests(unittest.TestCase):
    def test_interact_handles_an_already_open_joseph_viewer(self):
        raw=DocumentEnv();env=NavigationPromptActionEnv(raw);info=env.step(4)[4]
        self.assertTrue(info['contextual_document_confirm']);self.assertTrue(info['document_read_exit_verified'])
        self.assertFalse(raw.open)

    def test_read_macro_retries_an_ignored_inventory_open(self):
        raw=DocumentEnv();raw.open=False;raw.refresh();step=raw.step;refused=False
        def delayed(index):
            nonlocal refused
            if int(index)==24 and not refused:
                refused=True;return step(0)
            return step(index)
        raw.step=delayed;env=NavigationPromptActionEnv(raw);info=env.step(5)[4]
        self.assertTrue(refused);self.assertTrue(info['document_read_exit_verified'])

    def test_gate_waits_selects_and_confirms_with_short_recipes(self):
        raw=DocumentEnv();raw.open=False;raw.refresh()
        state=dict(gate_prompt_visible=True,gate_prompt_ready=False,gate_choice=1,
            raw=dict(gate_allocated=1))
        raw._last.diagnostics['notebook_gate']=state
        calls=[]
        def step(index):
            calls.append(int(index))
            if int(index)==0:state['gate_prompt_ready']=True
            elif int(index)==26:state['gate_choice']=0
            elif int(index)==28:state.update(gate_prompt_visible=False,raw=dict(gate_allocated=0))
            return np.zeros(1,np.float32),0.,False,False,dict(diagnostics=dict(notebook_gate=state),total_elapsed_updates=4)
        raw.step=step;env=NavigationPromptActionEnv(raw);info=env.step(4)[4]
        self.assertEqual(calls,[0,26,28]);self.assertEqual(info['gate_question_answer'],'yes')
        self.assertEqual(raw.catalog['actions'][28]['phases'][0]['updates'],6)

    def test_completed_gate_actor_needs_scoped_start_cleanup(self):
        raw=DocumentEnv();state=dict(gate_prompt_visible=True,gate_prompt_ready=True,gate_choice=0,
            raw=dict(gate_allocated=1,gate_phase=1));raw._last.diagnostics['notebook_gate']=state
        calls=[]
        def step(index):
            calls.append(int(index))
            if int(index)==28:state.update(gate_prompt_visible=False,raw=dict(gate_allocated=1,gate_phase=5))
            if int(index)==29:state.update(raw=dict(gate_allocated=0,gate_phase=0))
            return np.zeros(1,np.float32),0.,False,False,dict(diagnostics=dict(notebook_gate=state,
                ui=dict(valid=True,active=False)),total_elapsed_updates=4)
        raw.step=step;env=NavigationPromptActionEnv(raw);env.step(4)
        self.assertEqual(calls,[0,28]+[0]*30+[29]);self.assertEqual(raw.catalog['actions'][29]['phases'][0]['extra'],['START'])

    def test_live_cleanup_path_restores_duration_and_releases_buttons(self):
        raw=DocumentEnv();state=dict(gate_prompt_visible=True,gate_prompt_ready=True,gate_choice=0,
            raw=dict(gate_allocated=1,gate_phase=1));raw._last.diagnostics['notebook_gate']=state
        buttons=[];raw.updates_per_action=4
        raw.backend=SimpleNamespace(set_extra_buttons=lambda value:buttons.append(value),release=lambda:buttons.append([]))
        def step(index):
            duration=4
            if isinstance(index,np.ndarray):
                self.assertEqual(raw.updates_per_action,6);duration=6
                state.update(raw=dict(gate_allocated=0,gate_phase=0))
            elif int(index)==28:state.update(gate_prompt_visible=False,raw=dict(gate_allocated=1,gate_phase=5))
            return np.zeros(1,np.float32),0.,False,False,dict(diagnostics=dict(notebook_gate=state,
                ui=dict(valid=True,active=False)),total_elapsed_updates=duration,input_applied=True,
                input_start_tick=100,input_release_tick=106)
        raw.step=step;info=NavigationPromptActionEnv(raw).step(4)[4]
        self.assertEqual(buttons,[['START'],[]]);self.assertEqual(raw.updates_per_action,4)
        self.assertEqual(info['semantic_phases'][-1]['input_start_tick'],100)
        self.assertEqual(info['total_elapsed_updates'],134)

    def test_reads_all_pages_and_exits(self):
        raw=DocumentEnv();env=NavigationPromptActionEnv(raw)
        info=env.step(5)[4]
        self.assertEqual(info['document_pages_visited'],[0,1,2]);self.assertTrue(info['document_read_exit_verified'])
        self.assertFalse(raw.open)
    def test_rewinds_if_started_on_last_page(self):
        raw=DocumentEnv();raw.page=2;raw.refresh();info=NavigationPromptActionEnv(raw).step(5)[4]
        self.assertTrue(info['document_read_exit_verified']);self.assertIn(3,raw.calls)
    def test_reopens_collected_notebook_after_early_cancel(self):
        raw=DocumentEnv();raw.open=False;raw.refresh();info=NavigationPromptActionEnv(raw).step(5)[4]
        self.assertTrue(info['document_read_exit_verified']);self.assertIn(24,raw.calls)
    def test_stuck_page_stops_without_false_read_reward(self):
        raw=DocumentEnv();raw.stuck=True
        with self.assertRaisesRegex(RuntimeError,'bounded read/exit'):NavigationPromptActionEnv(raw).step(5)
        self.assertLess(len(raw.calls),20)


if __name__=='__main__':unittest.main()
