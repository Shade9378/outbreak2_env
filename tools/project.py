"""Launch project modules with optional repository-local dependencies."""
from pathlib import Path
import os
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def configure_cpu_threads(argv,environ):
    if '--low-memory' not in argv:return {}
    limits={name:'1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}
    environ.update(limits)
    return limits


def dependency_folders(argv,environ):
    folders=['.training_cuda_deps','.training_deps','.cleanrl_deps','.recorder_deps','.venv/Lib/site-packages']
    cpu=any(arg=='--device=cpu' or arg=='--device' and index+1<len(argv) and argv[index+1]=='cpu'
            for index,arg in enumerate(argv))
    if environ.get('PCSX_RL_CPU_ONLY')=='1' or cpu:folders.remove('.training_cuda_deps')
    return folders


configure_cpu_threads(sys.argv,os.environ)
folders=dependency_folders(sys.argv,os.environ)
for path in (ROOT/name for name in folders):
    if path.exists():sys.path.append(str(path))
if __name__=='__main__':
    if len(sys.argv)<2:raise SystemExit('Usage: python tools/project.py tools.train_online [arguments]')
    module=sys.argv.pop(1)
    runpy.run_module(module,run_name='__main__')
