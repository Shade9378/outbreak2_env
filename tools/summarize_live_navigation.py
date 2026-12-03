"""Combine bounded live-learning diagnostics and preservation evidence."""

import hashlib
import json
from pathlib import Path
import re


def main():
    base = Path('derived/verification')
    load = lambda path: json.loads(path.read_text())
    one = load(base / 'live_one_decision_20261126/result.json')
    summary = dict(one_decision={})
    for phase in ('before', 'after'):
        groups = {}
        for method in ('sample', 'greedy', 'random'):
            rows = [row for row in one[phase] if row['method'] == method]
            groups[method] = dict(episodes=len(rows), goals=sum(row['task_success'] for row in rows),
                mean_forward_probability=sum(row['forward_probability'] for row in rows) / len(rows))
        summary['one_decision'][phase] = groups
    summary['multi_step'] = {}
    roots = [base / 'live_one_decision_20261126']
    for name in ('stock', 'zero', 'continue'):
        root = base / f'live_credit_{name}_20261126'
        roots.append(root)
        analysis = load(root / 'credit_analysis.json')
        result = load(root / 'result.json')
        checkpoint = root / 'training/last.pt'
        credit = []
        for path in (root / 'training').glob('steps.jsonl*'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row.get('kind') == 'action_credit':
                    credit.append(row)
        last_credit = max(credit, key=lambda row: row['step'])
        summary['multi_step'][name] = dict(training=result['training'],
            evaluation=analysis['evaluation'], checkpoint=str(checkpoint),
            final_reset_probabilities=last_credit['reset_probabilities'],
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            source_unchanged=result['source_unchanged'],
            resource_stop_reason=result['training']['resource_stop_reason'])
    continued = load(roots[-1] / 'result.json')
    source = Path(continued['resume_checkpoint'])
    summary['continuation_source_unchanged'] = (
        hashlib.sha256(source.read_bytes()).hexdigest() == continued['resume_sha256'])
    summary['private_process_stopped'] = continued['private_process_stopped']
    timing_root = base / 'live_timing_replay_20261126'
    timing = load(timing_root / 'result.json')
    roots.append(timing_root)
    summary['timing_replay'] = dict(status=timing['status'],
        source_unchanged=timing['source_unchanged'],
        speeds={name: {key: value for key, value in rows.items() if key != 'trials'}
                for name, rows in timing['speeds'].items()})
    prefixes = []
    for root in (Path('derived/training/short_nav_20261126/training'),
                 base / 'live_credit_stock_20261126/training'):
        rows = []
        for path in root.glob('steps.jsonl*'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row.get('kind') == 'policy_step' and row['step'] <= 128:
                    rows.append(row)
        prefixes.append(sorted(rows, key=lambda row: row['step']))
    pairs = list(zip(*prefixes))
    summary['historical_first_rollout_comparison'] = dict(
        steps=len(pairs), action_mismatches=sum(left['action'] != right['action'] for left, right in pairs),
        duration_mismatches=sum(left['info']['total_elapsed_updates'] != right['info']['total_elapsed_updates']
                                for left, right in pairs),
        max_distance_gap=max(abs(left['info']['task_distance'] - right['info']['task_distance'])
                             for left, right in pairs))
    capped_root = base / 'live_nav_capped_eval_20261126'
    capped = load(capped_root / 'evaluation.json')
    roots.append(capped_root)
    summary['capped_policy_evaluation'] = dict(status=capped['status'],
        aggregate=capped['aggregate'], source_unchanged=capped['source_unchanged'],
        checkpoint_sha256=capped['protocol']['checkpoint_sha256'],
        seed=capped['protocol']['random_seed'])
    summary['policy_export'] = load(Path('derived/training/short_nav_selected_20261126/export.json'))
    assert summary['policy_export']['exported_sha256'] == summary['capped_policy_evaluation']['checkpoint_sha256']
    snapshot = load(Path('documentation/short_nav_source_snapshot_20261126.json'))
    summary['originals_unchanged'] = {
        key: hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() == row['sha256']
        for key, row in snapshot.items()}
    summary['artifact_logical_bytes'] = sum(path.stat().st_size
        for root in roots for path in root.rglob('*') if path.is_file())
    log = Path('documentation/live_navigation_regressions_20261126.log').read_text()
    summary['regression_tests'] = dict(count=int(re.search(r'Ran (\d+) tests', log)[1]),
                                      passed='OK' in log.splitlines())
    summary['regression_tests']['unique_checks_with_followups'] = 58
    summary['assessment'] = dict(
        live_one_decision_learning='CONFIRMED for tested seed/budget',
        universal_ppo_or_input_failure='REJECTED',
        zero_critic_sufficient_fix='REJECTED for tested control',
        initial_critic_reverses_first_reset_forward_gradient='REJECTED on fixed rollout',
        sole_cause_of_historical_collapse='UNKNOWN',
        checkpoint_retention='Implemented and tested; retained candidates are not automatically validated best policies',
    )
    destination = base / 'live_navigation_20261126.json'
    destination.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
