"""Combine the bounded learning audit into one reproducible evidence index."""
import argparse
import json
import math
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--plot',action='store_true');a=p.parse_args()
    read=lambda path:json.loads((a.root/path).read_text())
    offline=read('offline.json');network=read('network.json');live=read('live/results.json')
    paths={'simple':'positive_control/positive_control.json','raw_map':'map_control/raw_map/positive_control.json',
           'scaled_map':'map_control/scaled_map/positive_control.json','dynamic_only':'dynamic_control/dynamic_only/positive_control.json'}
    controls={k:read(v) for k,v in paths.items()}
    probabilities=offline['weights']['observed_state_behavior']
    result=dict(optimization=dict(adam_steps=offline['weights']['optimizer']['step_counts'],
            updates=offline['update_count'],actor_parameter_change=offline['weights']['seeded_initial_comparison']['actor']),
        actual_observed_state_policy=dict(samples=probabilities['observations'],entropy=probabilities['final_entropy'],
            max_probability_sd=max(probabilities['final_probability_std_across_states']),
            critic_value_range=probabilities['critic_values'],varying_features=probabilities['varying_input_features']),
        live_comparison=live['aggregate'],positive_controls=controls,
        confirmed_mechanisms=dict(map_dominated_saturation=True,argmax_repetition=True,
            optimizer_gap_terminal_rewards_not_in_actor_rollout=offline['episodes']['optimizer_gap_terminals']),
        objective=dict(training_episodes=offline['episodes']['count'],successes=offline['episodes']['successes'],
            emitted_policy_terminal_rewards=offline['episodes']['policy_step_terminals'],
            gamma=.99,gae_lambda=.95,gae_trace_weight_50_decisions=(.99*.95)**50,
            gae_trace_weight_100_decisions=(.99*.95)**100,
            identical_elapsed_time_terminal_returns=dict(ten_decisions=-.99**9,two_decisions=-.99)),
        conclusion=dict(numerical_learning='CONFIRMED',gameplay_skill_improvement='NOT DEMONSTRATED',
            map_contribution_to_saturation='CONFIRMED ON CAPTURED STATES',
            static_feature_interference_with_context_learning='SUPPORTED BY MATCHED SYNTHETIC INTERVENTION',
            scaling_map_alone_solves_learning='REJECTED FOR THIS CONTROL',
            sparse_reward_as_exclusive_or_primary_cause='UNRESOLVED WITHOUT MATCHED REAL-GAME TRAINING ABLATIONS',
            all_game_observations_or_inputs_missing='REJECTED AS GLOBAL EXPLANATION'),
        cautions=['One training seed and initial save; live comparison has three episodes per condition',
            'Synthetic controls use two actions, immediate dense reward and artificial context; they do not solve the game',
            'Only captured starting-room states were tested for numerical sensitivity',
            'Weights were never updated in the live intervention; original checkpoint is preserved'])
    result['mean_seconds_between_zero_hp_and_terminal']=statistics.mean(r['game_seconds']-r['first_zero_health_seconds'] for r in live['episodes'] if r['first_zero_health_seconds'] is not None)
    (a.root/'conclusions.json').write_text(json.dumps(result,indent=2)+'\n')
    if a.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        axes[0].bar(['Full observation','Map pixels zeroed'],[network['cases']['full']['actor']['first_tanh_abs_gt_099']*100,
            network['cases']['zero_map_pixels']['actor']['first_tanh_abs_gt_099']*100],color=['#b45158','#447eae'])
        axes[0].set(ylabel='Saturated first-layer actor activations (%)',ylim=(0,110),title='Saved game policy: 113 captured states')
        labels=['Raw static features','Map scaled 1/64','Constant features zeroed']
        values=[controls[k]['final_correct_probability']*100 for k in ('raw_map','scaled_map','dynamic_only')]
        axes[1].bar(labels,values,color=['#b45158','#bd8f3b','#447eae'])
        axes[1].axhline(50,color='gray',linestyle='--',label='Chance')
        axes[1].set(ylabel='Mean correct-action probability (%)',ylim=(0,100),title='Matched synthetic controls: 4,096 decisions each')
        axes[1].tick_params(axis='x',labelsize=8);axes[1].legend()
        fig.suptitle('Observation representation obstructed learning; game improvement remains unproven',fontsize=11)
        fig.savefig(a.root/'evidence.png',dpi=170);plt.close(fig)
    print(json.dumps(dict(conclusion=result['conclusion'],control_probabilities={k:v['final_correct_probability'] for k,v in controls.items()},
        mean_seconds_between_zero_hp_and_terminal=result['mean_seconds_between_zero_hp_and_terminal'])))


if __name__=='__main__':main()
