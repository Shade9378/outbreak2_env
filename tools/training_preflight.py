"""Offline readiness report; never connects, loads a save or creates a controller."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
from src.environment.episode_signals import profile_verified


def inspect(config_path=None):
    report=dict(python=platform.python_version(),dependencies={},live_operations_performed=False)
    for name in ('numpy','gymnasium','torch','vgamepad','tyro','tensorboard'):
        report['dependencies'][name]=bool(importlib.util.find_spec(name))
    if report['dependencies']['torch']:
        import torch
        report.update(torch_version=str(torch.__version__),cuda_available=torch.cuda.is_available(),
                      cuda_build=torch.version.cuda)
    config=json.loads(Path(config_path).read_text(encoding='utf-8')) if config_path and Path(config_path).is_file() else None
    checks={}
    if config:
        reset=config.get('reset',{})
        checks.update(existing_reset_file=bool(reset.get('state_file') and Path(reset['state_file']).is_file()),
                      reset_anchors=bool(reset.get('expected')),controls_verified=config.get('controls_verified') is True,
                      success_verified=profile_verified(config,'success') or bool((config.get('success_condition') or {}).get('verified')),
                      failure_verified=profile_verified(config,'failure') or bool((config.get('failure_condition') or {}).get('verified')))
    else:checks['local_configuration_exists']=False
    report['configuration_checks']=checks
    report['cleanrl_integration_implemented']=Path('tools/cleanrl_runtime.py').is_file() and Path('third_party/cleanrl/UPSTREAM.json').is_file()
    report['online_task_reward_configured']=bool(config and config.get('env',{}).get('reward_mode') in ('outcome','game_score')
        and checks.get('success_verified') and checks.get('failure_verified'))
    report['live_ready']=False
    report['reason']='Live inputs/reset/observations/outcomes must still be tested; offline checks do not prove readiness.'
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config');p.add_argument('--output',type=Path)
    a=p.parse_args();result=json.dumps(inspect(a.config),indent=2)+'\n'
    if a.output:a.output.write_text(result,encoding='utf-8')
    print(result)
