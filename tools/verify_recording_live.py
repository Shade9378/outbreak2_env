import argparse
import json
from pathlib import Path
import time

import numpy as np

from src.data_pipeline.demonstrations import export_session
from src.environment.actions import from_input
from src.environment.telemetry_backend import TelemetryBackend
from tools.debug_recording import DualSense, Recording, WindowsCapture
from tools.train_session import start_instance, stop_instance


def main():
    p = argparse.ArgumentParser(description='Bounded private virtual-pad recording/export verification')
    p.add_argument('--live', action='store_true')
    p.add_argument('--instance', type=Path, default=Path('derived/training/emulator/instance.json'))
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.live:
        p.error('--live required; sends owned virtual inputs and loads the private save')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.instance.read_text())
    config = json.loads(Path(manifest['environment_config']).read_text())
    process = start_instance(manifest, visible=True)
    backend = recorder = device = None
    report = {'status': 'failed', 'human_dualsense_verified': False}
    try:
        capture = WindowsCapture()
        deadline = time.monotonic() + 60
        window = None
        while time.monotonic() < deadline:
            windows = [w for w in capture.windows() if w['pid'] == process.pid]
            if windows:
                window = max(windows, key=lambda w: w['region']['width'] * w['region']['height'])
                break
            time.sleep(.1)
        if window is None:
            raise RuntimeError('Owned render window unavailable')
        print(json.dumps({'event': 'awaiting_owned_foreground', 'pid': process.pid, 'window': window}), flush=True)
        while capture.foreground() != window['hwnd']:
            if time.monotonic() >= deadline:
                raise TimeoutError('Owned render window was not foregrounded')
            time.sleep(.1)
        backend = TelemetryBackend(config)
        backend.reset()
        device = DualSense()
        pads = [v for v in device.devices() if 'xbox' in v['name'].lower()]
        if len(pads) != 1:
            raise RuntimeError('Expected exactly one SDL-visible virtual Xbox pad')
        identity = device.select(pads[0]['index'])
        binding = json.loads(Path('data/controller_bindings.example.json').read_text())
        binding.update(mode='tank', verified=True, raw_menu_buttons=False, exclude_raw_pause=False)
        recorder = Recording(args.output / 'session', 15, window, identity,
                             dict(player=1, state_hz=10, input_hz=100, action_mode='tank',
                                  diagnostic_virtual_pad=True, port=manifest['port'],
                                  scenario_hash=backend.encoder.map_hash, scenario_path=config['scenario_file']))
        recorder.start_video(capture)
        start = time.monotonic()
        next_state = start
        last_phase = None
        checked = mismatches = 0
        report['commands'] = []
        phases = [0, 3, 0, 4, 0, 1, 0]
        while time.monotonic() - start < len(phases):
            if recorder.error:
                raise RuntimeError(recorder.error)
            if capture.foreground() != window['hwnd']:
                raise RuntimeError('Owned render lost focus during recording test')
            phase = min(int(time.monotonic() - start), len(phases)-1)
            action = np.array([phases[phase]] + [0]*8, dtype=np.int64)
            if phase != last_phase:
                backend.apply(action)
                report['commands'].append(dict(**recorder.clock.stamp(), expected=action.tolist()))
                last_phase = phase
            poll_start = time.perf_counter_ns()
            values = device.poll()
            poll_end = time.perf_counter_ns()
            recorder.input(values, poll_start, poll_end)
            checked += 1
            mismatches += int(not np.array_equal(from_input(values, binding), action))
            if time.monotonic() >= next_state:
                read_start = time.perf_counter_ns()
                sample = backend.client.read(backend.fields)
                read_end = time.perf_counter_ns()
                recorder.state({'sample': sample}, {}, read_start, read_end)
                next_state = time.monotonic() + .1
            time.sleep(.01)
        backend.release()
        recorder.close()
        if recorder.error:
            raise RuntimeError(recorder.error)
        result = export_session(recorder.folder, args.output/'dataset', binding, backend.encoder.scenario)
        import imageio_ffmpeg
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(recorder.folder/'pcsx2.mp4'))
        with np.load(args.output/'dataset/transitions.npz') as data:
            checks = dict(finite_observations=bool(np.isfinite(data['obs']).all()),
                          causal_intervals=bool((data['end_ns'] > data['start_ns']).all()),
                          visual_transitions=int(data['visual_mask'].sum()),
                          unverified_outcome_rl_disabled=not bool(data['rl_mask'].any()))
        report.update(status='passed', input_polls=checked, input_mismatches=mismatches,
                      decoded_frames=frames, decoded_video_seconds=seconds,
                      indexed_frames=recorder.frame_count, export=result['report'], checks=checks)
        if mismatches or frames != recorder.frame_count or not all(checks.values()):
            raise RuntimeError('Recording/export evidence did not satisfy the test criteria')
        backend.reset()
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if recorder and not recorder.stop_event.is_set():
                recorder.error = report.get('error')
                recorder.close()
            if device:
                device.close()
            if backend:
                backend.close()
        finally:
            stop_instance(process)
            (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
