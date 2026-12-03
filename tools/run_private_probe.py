import argparse
import json
from pathlib import Path
import subprocess
import sys
from tools.train_session import start_instance,stop_instance


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--instance',type=Path,default=Path('derived/training/emulator/instance.json'))
    p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=600);p.add_argument('--unlimited',action='store_true')
    p.add_argument('--visible',action='store_true')
    a=p.parse_args();manifest=json.loads(a.instance.read_text())
    if a.config:manifest['environment_config']=str(a.config.resolve())
    process=start_instance(manifest,visible=a.visible,unlimited=a.unlimited)
    try:
        command=[sys.executable,str(Path(__file__).with_name('project.py')),'tools.live_action_validation',
            '--live','--world-probe','--episode-probe','--config',manifest['environment_config'],
            '--output',str(a.output),'--seconds',str(a.seconds)]
        raise SystemExit(subprocess.run(command).returncode)
    finally:stop_instance(process)


if __name__=='__main__':main()
