"""Export one recording with explicit bindings and optional outcome annotations."""
import argparse
import json
from pathlib import Path
from src.data_pipeline.demonstrations import export_session,split_sessions


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    export=sub.add_parser('export');export.add_argument('session',type=Path);export.add_argument('--output',type=Path,required=True)
    export.add_argument('--bindings',type=Path,required=True);export.add_argument('--annotations',type=Path)
    export.add_argument('--scenario',type=Path,default=Path('derived/wild_things_scenario.json'))
    export.add_argument('--allow-incomplete',action='store_true')
    export.add_argument('--reward-mode',choices=['outcome','game_score'],default='outcome')
    export.add_argument('--score-scale',type=float,default=.001)
    split=sub.add_parser('split');split.add_argument('datasets',nargs='+');split.add_argument('--output',type=Path,required=True)
    split.add_argument('--seed',type=int,default=0)
    a=parser.parse_args()
    def read(path):return json.loads(path.read_text(encoding='utf-8'))
    if a.command=='export':
        result=export_session(a.session,a.output,read(a.bindings),read(a.scenario),read(a.annotations) if a.annotations else None,
            allow_incomplete=a.allow_incomplete,reward_mode=a.reward_mode,score_scale=a.score_scale)
        print(json.dumps(result['report'],indent=2))
    else:
        a.output.write_text(json.dumps(split_sessions(a.datasets,a.seed),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
