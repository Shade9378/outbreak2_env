import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from src.data_pipeline.demonstrations import export_session
from src.environment.outbreak_env import OutbreakEnv
from src.environment.pcsx2_backend import PineClient
from src.environment.telemetry_backend import TelemetryBackend
from tools.debug_recording import DualSense, Recording, WindowsCapture
from tools.train_session import start_instance, stop_instance


class CapturingClient:
    def __init__(self, client):
        self.client = client
        self.latest = None

    def __getattr__(self, name):
        return getattr(self.client, name)

    def read(self, fields):
        values = self.client.read(fields)
        if 'tick' in values and 'action_category' in values:
            self.latest = values
        return values


class RecordedBackend(TelemetryBackend):
    def __init__(self, config):
        self.recorder = self.device = None
        self.first_failure_ns = None
        self.first_score_ns = None
        self.next_input = self.next_state = 0
        super().__init__(config, client=CapturingClient(PineClient(config['port'])))

    def read(self):
        start = time.perf_counter_ns()
        snapshot = super().read()
        end = time.perf_counter_ns()
        if self.recorder:
            if end >= self.next_input:
                poll_start = time.perf_counter_ns()
                values = self.device.poll()
                poll_end = time.perf_counter_ns()
                self.recorder.input(values, poll_start, poll_end)
                self.next_input = poll_end + 10_000_000
            first = snapshot.failure and self.first_failure_ns is None
            first_score = snapshot.failure and snapshot.score_ready and self.first_score_ns is None
            if end >= self.next_state or first or first_score:
                self.recorder.state({'sample': self.client.latest}, {}, start, end)
                self.next_state = end + 100_000_000
                if first:
                    self.first_failure_ns = end - self.recorder.clock.origin_ns
                if first_score:
                    self.first_score_ns = end - self.recorder.clock.origin_ns
        return snapshot


def main():
    p = argparse.ArgumentParser(description='Record a natural private failure and verify outcome-labelled export')
    p.add_argument('--live', action='store_true')
    p.add_argument('--config', type=Path, default=Path('data/verification_slot4.local.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=int, default=120)
    p.add_argument('--unlimited', action='store_true')
    args = p.parse_args()
    if not args.live or not 10 <= args.seconds <= 300:
        p.error('--live and duration10..300 required')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    manifest['environment_config'] = str(args.config.resolve())
    config = json.loads(args.config.read_text())
    if config['env'].get('reward_mode') != 'game_score':
        p.error('This alignment check requires online game_score reward mode')
    process = start_instance(manifest, visible=True, unlimited=args.unlimited)
    backend = env = recorder = device = None
    report = dict(status='failed', synthetic=False, diagnostic_unlimited=args.unlimited,
                  human_dualsense_verified=False)
    try:
        capture = WindowsCapture()
        deadline = time.monotonic()+60
        window = None
        while time.monotonic() < deadline:
            windows = [w for w in capture.windows() if w['pid'] == process.pid]
            if windows:
                window = max(windows, key=lambda w: w['region']['width']*w['region']['height'])
                break
            time.sleep(.1)
        if window is None:
            raise RuntimeError('Owned render window unavailable')
        print(json.dumps(dict(event='awaiting_owned_foreground', window=window)), flush=True)
        while capture.foreground() != window['hwnd']:
            if time.monotonic() >= deadline:
                raise TimeoutError('Owned render did not become foreground')
            time.sleep(.1)
        backend = RecordedBackend(config)
        env = OutbreakEnv(backend, **config['env'])
        env.reset()
        if env._last.success or env._last.failure:
            raise RuntimeError('Failure recording requires an unfinished baseline')
        if env._last.diagnostics.get('ui', {}).get('kind') == 4:
            backend.set_extra_buttons(['BACK'])
            backend.apply(np.zeros(9, dtype=np.int64))
            time.sleep(.12)
            backend.release()
            backend.set_extra_buttons([])
            env.synchronize()
        if env._last.diagnostics.get('ui', {}).get('kind') != 0:
            raise RuntimeError('Recording requires gameplay after saved pause resumes')
        device = DualSense()
        pads = [v for v in device.devices() if 'xbox' in v['name'].lower()]
        if len(pads) != 1:
            raise RuntimeError('Expected exactly one owned virtual Xbox pad')
        identity = device.select(pads[0]['index'])
        recorder = Recording(args.output/'session', 15, window, identity,
                             dict(player=1, state_hz=10, input_hz=100, action_mode='tank',
                                  diagnostic_virtual_pad=True, diagnostic_unlimited=args.unlimited,
                                  scenario_hash=backend.encoder.map_hash,
                                  scenario_path=config['scenario_file'], online_reward_mode=config['env']['reward_mode']))
        backend.recorder, backend.device = recorder, device
        recorder.start_video(capture)
        stop_at = time.monotonic()+args.seconds
        waypoints = [[14700, 13450], [14000, 13400]]
        result = None
        while time.monotonic() < stop_at:
            if recorder.error or capture.foreground() != window['hwnd']:
                raise RuntimeError(recorder.error or 'Owned render lost focus')
            values = backend.client.latest
            action = np.zeros(9, dtype=np.int64)
            env.updates_per_action = 4
            if waypoints and values['health'] >= 500:
                da = waypoints[0][0]-values['position_a']
                db = waypoints[0][1]-values['position_b']
                distance = math.hypot(da, db)
                if distance <= 100:
                    waypoints.pop(0)
                else:
                    desired = math.atan2(da, db)*65536/(2*math.pi)
                    error = (desired-values['heading']+32768)%65536-32768
                    if abs(error) > 2500:
                        action[0] = 3 if error > 0 else 4
                        env.updates_per_action = min(6, max(1, int(abs(error)/1000)))
                    else:
                        action[0], action[3] = 1, 1
                        env.updates_per_action = 12
            result = env.step(action)
            if result[2] or result[3]:
                break
        if not result or not result[2] or not result[4].get('failure') or not result[4].get('score_ready'):
            raise RuntimeError('No guarded natural failure/results within recording limit')
        if backend.first_failure_ns is None or backend.first_score_ns is None:
            raise RuntimeError('No recorded fresh failure sample')
        backend.release()
        backend.recorder = None
        recorder.close()
        if recorder.error:
            raise RuntimeError(recorder.error)
        annotation = dict(verified=True, outcome='failure', end_ns=backend.first_failure_ns,
                          verification_basis='fresh production-profile failure followed by guarded results',
                          result_score=result[4]['result_score'], score_verified=True,
                          score_recorded_ns=backend.first_score_ns, diagnostic_unlimited=args.unlimited)
        (recorder.folder/'annotations.json').write_text(json.dumps(annotation, indent=2)+'\n')
        binding = json.loads(Path('data/controller_bindings.example.json').read_text())
        binding.update(mode='tank', verified=True, raw_menu_buttons=False, exclude_raw_pause=False)
        exported = export_session(recorder.folder, args.output/'dataset', binding,
                                  backend.encoder.scenario, annotation)
        score_exported = export_session(recorder.folder, args.output/'dataset_game_score', binding,
                                        backend.encoder.scenario, annotation, reward_mode='game_score',
                                        score_scale=config['env']['score_scale'])
        import imageio_ffmpeg
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(recorder.folder/'pcsx2.mp4'))
        with np.load(args.output/'dataset/transitions.npz') as data:
            terminal_count = int(data['terminated'].sum())
            reward_sum = float(data['rewards'].sum())
            finite = bool(np.isfinite(data['obs']).all())
        with np.load(args.output/'dataset_game_score/transitions.npz') as data:
            score_reward = float(data['rewards'].sum())
        if (exported['report']['rl_eligible'] < 1 or terminal_count != 1 or reward_sum != -1 or
                not finite or frames != recorder.frame_count or score_exported['report']['rl_eligible'] < 1 or
                not np.isclose(score_reward, result[1])):
            raise RuntimeError('Recorded failure did not produce a verified terminal RL transition')
        env.reset()
        report.update(status='passed', export=exported['report'], terminal_count=terminal_count,
                      offline_reward_sum=reward_sum, online_reward=float(result[1]),
                      game_score_export=score_exported['report'], game_score_reward_sum=score_reward,
                      actual_result_score=result[4]['result_score'], decoded_frames=frames,
                      indexed_frames=recorder.frame_count, video_seconds=seconds,
                      first_failure_ns=backend.first_failure_ns, finite_observations=finite)
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        try:
            if backend:
                backend.recorder = None
            if recorder and not recorder.stop_event.is_set():
                recorder.error = report.get('error')
                recorder.close()
            if device:
                device.close()
            if env:
                env.close()
            elif backend:
                backend.close()
        finally:
            stop_instance(process)
            (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
