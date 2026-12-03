"""Validate explicitly registered private sampler endpoints before ablation."""
import json
from pathlib import Path

VERSION='private_sampler_worker_v1'
BASE_PORT=28121
MAX_WORKERS=4


def validate_parallel_endpoint(config):
    if config.get('port')==28111 and not config.get('parallel_worker'):return
    worker=config.get('parallel_worker') or {}
    index=worker.get('index')
    if worker.get('version')!=VERSION or type(index) is not int or not 0<=index<MAX_WORKERS:
        raise ValueError('Unregistered private sampler endpoint')
    root=Path(worker.get('root','')).resolve()
    project=Path(__file__).resolve().parents[2]
    if not root.is_relative_to((project/'derived/verification').resolve()):
        raise ValueError('Private worker directory is outside verification storage')
    port=BASE_PORT+index
    manifest=json.loads((root/'instance.json').read_text())
    expected={'data_path':root,'application_data_path':root/'PCSX2',
        'environment_config':root/'environment.local.json',
        'executable':project/'derived/pcsx2_input_isolated/pcsx2-qt.exe'}
    if config.get('port')!=port or manifest.get('port')!=port or manifest.get('parallel_worker')!=worker:
        raise ValueError('Private sampler registration or port mismatch')
    if any(Path(manifest.get(k,'')).resolve()!=v.resolve() for k,v in expected.items()):
        raise ValueError('Private sampler manifest paths mismatch')
    if Path(config['input_guard']['settings_file']).resolve()!=(root/'PCSX2/inis/PCSX2.ini').resolve():
        raise ValueError('Private sampler input settings mismatch')
    if not Path(config['reset']['state_file']).resolve().is_relative_to((root/'PCSX2/sstates').resolve()):
        raise ValueError('Private sampler reset is outside its own directory')
