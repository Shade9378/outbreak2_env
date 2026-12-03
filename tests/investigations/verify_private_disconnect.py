import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np

from src.environment.outbreak_env import OutbreakEnv
from src.environment.pcsx2_backend import verify_state_hash
from src.environment.telemetry_backend import TelemetryBackend
from src.environment.virtual_controller import xinput_reader
from tools.train_session import start_instance, stop_instance


def main():
    p = argparse.ArgumentParser(description='Verify private emulator disconnect releases its owned pad')
    p.add_argument('--live', action='store_true')
    p.add_argument('--instance', type=Path, default=Path('derived/training/emulator/instance.json'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.live:
        p.error('--live required; loads and terminates only the private test emulator')
    if args.output.exists():
        p.error('Output already exists')
    manifest = json.loads(args.instance.read_text())
    config = json.loads(Path(manifest['environment_config']).read_text())
    process = start_instance(manifest)
    env = worker = None
    report = dict(status='failed')
    try:
        backend = TelemetryBackend(config)
        env = OutbreakEnv(backend, **dict(config['env'], reward_mode='zero'))
        env.reset()
        reader = xinput_reader()
        def disconnect():
            time.sleep(.3)
            report['input_at_fault'] = reader(backend.controller.user_index)
            stop_instance(process)
        worker = threading.Thread(target=disconnect)
        worker.start()
        env.updates_per_action = 120
        started = time.monotonic()
        try:
            env.step(np.array([3,0,0,0,0,0,0,0,0], dtype=np.int64))
        except (RuntimeError, OSError) as exc:
            report['observed_error'] = f'{type(exc).__name__}: {exc}'
        report['seconds_to_error'] = time.monotonic()-started
        report['input_after_error'] = reader(backend.controller.user_index)
        worker.join(timeout=15)
        if (worker.is_alive() or not report.get('observed_error') or
                not report.get('input_at_fault', {}).get('buttons') or
                any(report.get('input_after_error', {}).values()) or
                report['input_after_error'] is None or process.poll() is None):
            raise RuntimeError('Disconnect/release test did not meet its criteria')
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if worker:
            worker.join(timeout=15)
        try:
            if env:
                env.close()
        finally:
            stop_instance(process)
            verify_state_hash(config['reset'])
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report))


if __name__ == '__main__':
    main()
