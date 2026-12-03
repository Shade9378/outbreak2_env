import unittest

import numpy as np

from src.environment.observations import ObservationEncoder
from src.environment.outbreak_env import OutbreakEnv
from src.environment.semantic_actions import SemanticActionEnv, recipes
from tests.test_policy_modes import Backend
from tools.ui_context import ui_context


class AnimatedBackend(Backend):
    def __init__(self, busy_until=0):
        super().__init__()
        self.busy_until=busy_until
        self.sent=[]

    def snapshot(self, **kwargs):
        action=[1,47,1] if self.tick<self.busy_until else [1,0,11]
        kwargs.setdefault('diagnostics',dict(player_action=action,player_action_valid=True,
            ui=dict(kind=0,active=False,valid=True)))
        return super().snapshot(**kwargs)

    def apply(self, action):
        self.sent.append((self.tick,action.copy()))
        if action[0]==2 and action[3]:self.busy_until=self.tick+18
        super().apply(action)


class UiAndTapTests(unittest.TestCase):
    def test_unknown_submenu_refreshes_then_opens_main_inventory_only(self):
        for resolve in (True,False):
            with self.subTest(resolve=resolve):
                class Changing(AnimatedBackend):
                    def __init__(self):super().__init__();self.menu=True;self.starts=0;self.cancels=0
                    def snapshot(self,**kwargs):
                        snap=super().snapshot(**kwargs)
                        submenu=False if resolve and self.tick>=8 else None
                        snap.diagnostics['ui']=dict(kind=int(self.menu),active=self.menu,valid=True,submenu=submenu)
                        return snap
                    def apply(self,action):
                        if action[3]:self.cancels+=1
                        if self.extras==('START',):self.starts+=1;self.menu=False
                        super().apply(action)
                backend=Changing();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0));self.addCleanup(env.close);env.reset()
                index=next(i for i,r in enumerate(recipes()) if r['name']=='inventory_toggle')
                *_,info=env.step(index)
                self.assertEqual(backend.cancels,0)
                self.assertEqual(backend.starts,int(resolve))
                if not resolve:
                    self.assertEqual(info['inventory_toggle_result'],'submenu_unresolved_input_withheld')
                    self.assertEqual(info['total_elapsed_updates'],24)

    def test_inventory_cancel_refusal_and_full_close_never_send_start(self):
        for response in ('refused','closed','unknown'):
            with self.subTest(response=response):
                class Menu(AnimatedBackend):
                    def __init__(self):super().__init__();self.cancelled=False;self.starts=0
                    def snapshot(self,**kwargs):
                        snap=super().snapshot(**kwargs)
                        closed=self.cancelled and response=='closed'
                        snap.diagnostics['ui']=dict(kind=0 if closed else 1,valid=not(self.cancelled and response=='unknown'),active=not closed,submenu=not closed)
                        return snap
                    def apply(self,action):
                        if action[3]:self.cancelled=True
                        if self.extras==('START',):self.starts+=1
                        super().apply(action)
                backend=Menu();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
                self.addCleanup(env.close);env.reset()
                index=next(i for i,r in enumerate(recipes()) if r['name']=='inventory_toggle')
                if response=='unknown':
                    with self.assertRaisesRegex(RuntimeError,'context became unknown'):env.step(index)
                else:
                    *_,info=env.step(index)
                    self.assertEqual(info['inventory_transition_observed'],response=='closed')
                    self.assertIn('inventory_toggle_result',info)
                    self.assertFalse(info['semantic_outcome_verified'])
                self.assertEqual(backend.starts,0)
    def test_idle_refused_ready_attempt_aborts_followup_direction(self):
        backend=AnimatedBackend();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='aim_down')
        *_,info=env.step(index)
        self.assertEqual(info['ready_attempt_result'],'idle_after_bounded_ready_attempt')
        self.assertEqual(info['total_elapsed_updates'],120)
        self.assertEqual(len(backend.sent),1)
        self.assertEqual(backend.sent[0][1][0],0)
        self.assertFalse(info['semantic_outcome_verified'])

    def test_delayed_ready_completion_is_not_prematurely_treated_as_refusal(self):
        class Delayed(AnimatedBackend):
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                if self.tick>=60:snap.diagnostics['player_action']=[2,1,13]
                return snap
        env=SemanticActionEnv(OutbreakEnv(Delayed(),reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='weapon_ready_forward')
        *_,info=env.step(index)
        self.assertEqual(info['total_elapsed_updates'],60)
        self.assertNotIn('ready_attempt_result',info)
    def test_observed_action96_and_zero_health_do_not_wait_for_ready_pose(self):
        for action,health in (([1,96,2],100),([1,0,11],0)):
            with self.subTest(action=action,health=health):
                class NonReady(AnimatedBackend):
                    def snapshot(self,**kwargs):
                        snap=super().snapshot(**kwargs)
                        snap.diagnostics.update(player_action=action,player_health=health)
                        return snap
                env=SemanticActionEnv(OutbreakEnv(NonReady(),reward_mode='zero',poll_interval=0))
                self.addCleanup(env.close);env.reset()
                index=next(i for i,r in enumerate(recipes()) if r['name']=='weapon_ready_auto')
                *_,info=env.step(index)
                self.assertEqual(info['total_elapsed_updates'],24)
                self.assertFalse(info['semantic_outcome_verified'])
    def test_inventory_waits_for_ready_turn_to_lower_before_start(self):
        class ReadyTurn(AnimatedBackend):
            def __init__(self):super().__init__();self.menu=False;self.starts=[]
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                snap.diagnostics['player_action']=[2,5,51] if self.tick<12 else [1,0,11]
                snap.diagnostics['ui']=dict(kind=int(self.menu),active=self.menu,valid=True,submenu=False)
                return snap
            def apply(self,action):
                if self.extras==('START',):
                    self.starts.append(self.tick)
                    if self.tick>=12:self.menu=not self.menu
                super().apply(action)
        backend=ReadyTurn();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='inventory_toggle')
        *_,info=env.step(index)
        self.assertTrue(info['inventory_transition_observed'])
        self.assertEqual(len(backend.starts),1);self.assertGreaterEqual(backend.starts[0],12)

    def test_ignored_inventory_input_is_observed_noop_without_retry(self):
        class Ignored(AnimatedBackend):
            def __init__(self):super().__init__();self.starts=0
            def apply(self,action):
                if self.extras==('START',):self.starts+=1
                super().apply(action)
        backend=Ignored();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='inventory_toggle')
        *_,info=env.step(index)
        self.assertFalse(info['inventory_transition_observed']);self.assertEqual(backend.starts,1)
        self.assertFalse(info['semantic_outcome_verified'])

    def test_grabbed_actor_does_not_wait_forever_for_weapon_ready(self):
        class Grabbed(AnimatedBackend):
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs);snap.diagnostics['player_action']=[5,1,6]
                return snap
        env=SemanticActionEnv(OutbreakEnv(Grabbed(),reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='attack_auto_attempt')
        *_,info=env.step(index)
        self.assertFalse(info['semantic_outcome_verified'])
        self.assertEqual(info['total_elapsed_updates'],29)

    def test_reload_waits_for_observed_round_insertion_animation(self):
        class Reloading(AnimatedBackend):
            def apply(self,action):
                if action[5]:self.busy_until=self.tick+12
                super().apply(action)
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                if self.tick<self.busy_until:snap.diagnostics['player_action']=[1,56,43]
                return snap
        backend=Reloading();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='reload_attempt')
        *_,info=env.step(index)
        self.assertEqual(env._diagnostics()['player_action'],[1,0,11])
        self.assertGreaterEqual(info['total_elapsed_updates'],14)
        self.assertEqual(sum(bool(action[5]) for tick,action in backend.sent),1)

    def test_pickup_confirmation_uses_longer_press_without_changing_raw_contract(self):
        class Pickup(AnimatedBackend):
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                snap.diagnostics['ui']=dict(kind=3,name='pickup_prompt',active=True,valid=True)
                return snap
        env=SemanticActionEnv(OutbreakEnv(Pickup(),reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='interact_confirm_attempt')
        *_,info=env.step(index)
        press=next(p for p in info['semantic_phases'] if p['action'][1])
        self.assertEqual(press['updates'],6)
        self.assertEqual(next(r for r in recipes() if r['name']=='interact_confirm_attempt')['phases'][0]['updates'],3)

    def test_pickup_prompt_requires_coherent_actor_and_manager_pair(self):
        sample=dict(ui_kind=1,ui_kind_start=1,ui_active=0,ui_active_start=0,player_allocated=1,player_allocated_start=1)
        self.assertFalse(ui_context(sample)['valid'])
        for key,value in zip(('action_category','action_id','action_phase'),(1,22,5)):
            sample[key]=sample[key+'_start']=value
        self.assertEqual(ui_context(sample)['name'],'pickup_prompt')
        self.assertTrue(ui_context(sample)['active'])
        self.assertEqual(ObservationEncoder(item_count=0).encode(sample)['ui_context'].tolist(),[0,0,0,0,1,1])
        sample['action_phase_start']=3
        self.assertFalse(ui_context(sample)['valid'])

    def test_release_edge_can_start_unready_animation_before_tap(self):
        class Lowering(AnimatedBackend):
            def __init__(self):super().__init__();self.lowering=False
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                if not self.lowering:snap.diagnostics['player_action']=[2,1,13]
                return snap
            def apply(self,action):
                if not self.lowering and not action.any():self.lowering=True;self.busy_until=self.tick+8
                super().apply(action)
        backend=Lowering();env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='interact_confirm_attempt')
        env.step(index)
        self.assertEqual([t for t,a in backend.sent if a[1]],[8])

    def test_completion_wait_keeps_the_original_input_held(self):
        backend=Backend();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset()
        action=np.array([0,0,0,0,0,0,1,0,0],dtype=np.int64)
        _,_,_,_,info=env.step(action,completion=lambda s:s.tick>=8)
        self.assertEqual(len(backend.actions),1)
        np.testing.assert_array_equal(backend.actions[0][0],action)
        self.assertEqual(info['elapsed_updates'],8)
        self.assertEqual(info['completion_wait_updates'],4)

    def test_pause_can_close_with_frozen_game_counter(self):
        class Paused(Backend):
            def __init__(self):super().__init__();self.ui_tick=100
            def snapshot(self,**kwargs):
                return super().snapshot(diagnostics=dict(ui_tick=self.ui_tick,
                    ui=dict(kind=4 if self.ui_tick<104 else 0,valid=True)))
            def read(self):self.ui_tick+=1;return self.snapshot()
        backend=Paused();env=OutbreakEnv(backend,reward_mode='zero',updates_per_action=3,poll_interval=0)
        self.addCleanup(env.close);env.reset()
        _,_,term,trunc,info=env.step(np.zeros(9,dtype=np.int64))
        self.assertFalse(term or trunc)
        self.assertEqual(info['input_clock'],'ui_counter')
        self.assertEqual(info['elapsed_updates'],0)
        self.assertEqual(info['ui_elapsed_ticks'],6)

    def test_pause_without_counter_releases_and_refuses_to_guess(self):
        class Paused(Backend):
            def snapshot(self,**kwargs):
                return super().snapshot(diagnostics=dict(ui=dict(kind=4,valid=True)))
        backend=Paused();env=OutbreakEnv(backend,reward_mode='zero',poll_interval=0)
        self.addCleanup(env.close);env.reset()
        with self.assertRaisesRegex(RuntimeError,'valid UI counter'):
            env.step(np.zeros(9,dtype=np.int64))
        self.assertTrue(env._needs_reset)
        self.assertGreater(backend.released,0)

    def test_menu_guard_masks_unavailable_changing_and_contradictory(self):
        self.assertFalse(ui_context({})['valid'])
        for kind,active,name in [(0,0,'gameplay'),(1,1,'inventory'),(2,1,'map'),(4,1,'pause'),(3,1,'other_ui')]:
            sample=dict(ui_kind=kind,ui_kind_start=kind,ui_active=active,ui_active_start=active)
            self.assertEqual(ui_context(sample)['name'],name)
            obs=ObservationEncoder(item_count=0).encode(sample)
            self.assertEqual(obs['ui_context'][5],1)
            sample['ui_kind_start']=99
            self.assertFalse(ui_context(sample)['valid'])
            self.assertFalse(ObservationEncoder(item_count=0).encode(sample)['ui_context'].any())
        self.assertFalse(ui_context(dict(ui_kind=0,ui_kind_start=0,ui_active=1,ui_active_start=1))['valid'])

    def test_tap_waits_for_busy_animation_and_a_real_neutral_edge(self):
        backend=AnimatedBackend(busy_until=10)
        env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close)
        env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='interact_confirm_attempt')
        _,_,term,trunc,info=env.step(index)
        sent=[tick for tick,action in backend.sent if action[1]]
        self.assertEqual(sent,[12])
        self.assertFalse(term or trunc)
        self.assertEqual(info['total_elapsed_updates'],17)
        self.assertTrue(all(not action.any() for tick,action in backend.sent if tick<12))

    def test_quick_turn_does_not_return_mid_animation(self):
        backend=AnimatedBackend()
        env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close)
        env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='quick_turn')
        _,_,_,_,info=env.step(index)
        self.assertGreaterEqual(info['total_elapsed_updates'],18)
        self.assertEqual(env._diagnostics()['player_action'],[1,0,11])
        self.assertTrue(all(not action.any() for tick,action in backend.sent[1:]))

    def test_tap_overrides_cannot_reintroduce_one_tick_edges(self):
        rows=recipes(dict(tap=1,release=1))
        inventory=next(r for r in rows if r['name']=='inventory_toggle')
        self.assertEqual(inventory['phases'][0]['updates'],3)
        self.assertEqual(inventory['phases'][1]['updates'],2)

    def test_inventory_close_cancels_submenu_without_waiting_for_frozen_actor(self):
        class InventoryBackend(AnimatedBackend):
            def __init__(self):super().__init__(busy_until=10000);self.menu=True;self.submenu=True
            def snapshot(self,**kwargs):
                snap=super().snapshot(**kwargs)
                snap.diagnostics['ui']=dict(kind=int(self.menu),active=self.menu,valid=True,submenu=self.submenu)
                return snap
            def apply(self,action):
                if action[3]:self.submenu=False
                if self.extras==('START',):
                    self.assert_main_menu()
                    self.menu=False;self.busy_until=self.tick+12
                super().apply(action)
            def assert_main_menu(self):
                if self.submenu:raise AssertionError('Start sent before submenu canceled')
        backend=InventoryBackend()
        env=SemanticActionEnv(OutbreakEnv(backend,reward_mode='zero',poll_interval=0))
        self.addCleanup(env.close);env.reset()
        index=next(i for i,r in enumerate(recipes()) if r['name']=='inventory_toggle')
        _,_,term,trunc,info=env.step(index)
        self.assertFalse(term or trunc or backend.menu or backend.submenu)
        self.assertEqual(env._diagnostics()['player_action'],[1,0,11])
        self.assertIn('close_item_submenu',[p['reason'] for p in info['semantic_phases']])
