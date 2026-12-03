"""Launch optional d3rlpy tools with their isolated Gymnasium dependency."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT/'.offline_deps').exists():
    sys.path.insert(0, str(ROOT/'.offline_deps'))
for name in ('.training_cuda_deps', '.training_deps', '.cleanrl_deps', '.recorder_deps', '.venv/Lib/site-packages'):
    if (ROOT/name).exists():
        sys.path.append(str(ROOT/name))
if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python tools/offline_project.py tools.train_offline [arguments]')
    runpy.run_module(sys.argv.pop(1), run_name='__main__')
