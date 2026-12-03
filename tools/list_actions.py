"""Display the named Type A action recipes without connecting to an emulator."""
import argparse
import json
from pathlib import Path
from src.environment.semantic_actions import catalog


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    config=json.loads(a.config.read_text(encoding='utf-8')) if a.config else {}
    result=catalog(config.get('semantic_timing'))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for i,row in enumerate(result['actions']):
        print(f"{i:2d}  {row['name']:32s} {sum(p['updates'] for p in row['phases']):3d} requested counter units; {len(row['phases'])} phases")
    print('Control mapping: US Type A tank; timing/outcomes require live validation')


if __name__=='__main__':main()
