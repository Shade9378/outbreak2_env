import hashlib
import shutil
import time
from pathlib import Path
import zipfile


def checkpoint_path(config, slot):
    root = Path(__file__).resolve().parents[1] / 'derived/training'
    if not isinstance(slot, int) or isinstance(slot, bool) or not 1 <= slot <= 10:
        raise ValueError('Checkpoint slot must be1..10')
    if slot == config['reset']['slot']:
        raise ValueError('Cannot overwrite the configured reset fixture')
    state = Path(config['reset']['state_file']).resolve()
    settings = Path(config['input_guard']['settings_file']).resolve()
    application = settings.parent.parent
    if (not application.is_relative_to(root.resolve()) or
            settings != application/'inis/PCSX2.ini' or
            state.parent != application/'sstates' or config['port'] == 28011):
        raise ValueError('Checkpoint requires an owned private training instance')
    suffix = f".{config['reset']['slot']:02d}.p2s"
    if not state.name.endswith(suffix):
        raise ValueError('Reset filename does not match its numbered slot')
    target = state.with_name(state.name[:-len(suffix)] + f'.{slot:02d}.p2s')
    if target.resolve() != target:
        raise ValueError('Checkpoint slot must not redirect to another file')
    return target


def save_checkpoint(client, config, slot, folder):
    target = checkpoint_path(config, slot)
    peer = client.socket.getpeername()
    if peer[0] != '127.0.0.1' or peer[1] != config['port']:
        raise ValueError('Checkpoint connection does not match the owned instance port')
    folder = Path(folder).resolve()
    if not folder.is_relative_to(Path(__file__).resolve().parents[1]/'derived'):
        raise ValueError('Checkpoint evidence must remain under derived')
    folder.mkdir(parents=True, exist_ok=True)
    previous = target.stat().st_mtime_ns if target.exists() else None
    backup = None
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        backup = folder/f'before_slot{slot}_{digest}.p2s'
        if not backup.exists():
            with target.open('rb') as source, backup.open('xb') as dest:
                shutil.copyfileobj(source, dest)
    if client._request(bytes([9, slot])):
        raise RuntimeError('Unexpected save-state response')
    deadline = time.monotonic()+20
    while True:
        try:
            if target.stat().st_mtime_ns != previous:
                with zipfile.ZipFile(target) as archive:
                    if archive.namelist():
                        break
        except (OSError, zipfile.BadZipFile):
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError('Private checkpoint archive did not finish')
        time.sleep(.1)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    evidence = folder/f'slot{slot}_{digest}.p2s'
    if not evidence.exists():
        with target.open('rb') as source, evidence.open('xb') as dest:
            shutil.copyfileobj(source, dest)
    return dict(slot=slot, state_file=str(target), sha256=digest,
                evidence=str(evidence), replaced_private_copy_backup=str(backup) if backup else None)
