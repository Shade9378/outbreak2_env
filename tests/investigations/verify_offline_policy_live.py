"""Evaluate an exported d3rlpy policy only in an owned private emulator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tools.train_session import start_instance,stop_instance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',action='store_true');p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=128)
    args=p.parse_args()
    if not args.live:p.error('--live required; creates only the private virtual controller')
    if args.output.exists():p.error('New output directory required')
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    config=json.loads(Path(manifest['environment_config']).read_text())
    interface=json.loads((args.run/'run.json').read_text())['interface']
    config.update(raw_menu_buttons=interface['raw_menu_buttons'],exclude_raw_pause=interface['exclude_raw_pause'])
    path=Path('data/verification_offline_policy.local.json')
    path.write_text(json.dumps(config,indent=2)+'\n');manifest['environment_config']=str(path.resolve())
    process=start_instance(manifest)
    try:
        command=[sys.executable,'tools/offline_project.py','tools.evaluate_offline','--live','--run',str(args.run),
                 '--config',str(path),'--output',str(args.output),'--steps',str(args.steps),'--max-seconds','120']
        raise SystemExit(subprocess.run(command).returncode)
    finally:stop_instance(process)


if __name__=='__main__':main()
