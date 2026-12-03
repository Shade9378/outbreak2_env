import argparse
import json
from pathlib import Path
import time
import tkinter as tk
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.environment.pcsx2_backend import PineClient, Field
from tools.train_session import start_instance, stop_instance
from tools.debug_recording import Recording
import tools.record_demonstration as recorder_module


def collect(config_path, manifest):
    config = json.loads(config_path.read_text())
    own = dict(manifest, environment_config=str(config_path.resolve()))
    process = start_instance(own)
    client = None
    try:
        client = PineClient(config['port'])
        dashboard = recorder_module.dashboard
        scenario = json.loads(Path(config['scenario_file']).read_text())
        kinds = {'B':'u8', 'H':'u16', 'h':'i16', 'I':'u32', 'f':'f32'}
        fields = [Field(n, address, kinds[fmt]) for n, _, address, fmt in
                  dashboard.build_fields(1, 255, dashboard.ENEMY_BASES, scenario)]
        deadline = time.monotonic()+10
        while True:
            start = time.perf_counter_ns()
            sample = client.read(fields)
            end = time.perf_counter_ns()
            if all(abs(sample[k]-v['value']) <= v.get('tolerance',0)
                   for k,v in config['reset']['expected'].items()):
                return dict(sample=sample, source_read_start_ns=start, source_read_end_ns=end,
                            config=str(config_path))
            if time.monotonic() >= deadline:
                raise RuntimeError('Map sample did not match private reset anchors')
            time.sleep(.05)
    finally:
        if client:
            client.close()
        stop_instance(process)


def main():
    p = argparse.ArgumentParser(description='Verify room-visit map snapshots using real private-memory samples')
    p.add_argument('--live', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.live:
        p.error('--live required; starts private emulators and reads memory without creating a pad')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('derived/training/emulator/instance.json').read_text())
    sources = [collect(Path(manifest['environment_config']), manifest),
               collect(Path('data/verification_slot4.local.json'), manifest)]
    (args.output/'source_samples.json').write_text(json.dumps(sources, indent=2)+'\n')
    dashboard = recorder_module.dashboard
    scenario_path = Path('derived/wild_things_scenario.json')
    scenario = json.loads(scenario_path.read_text())
    settings = SimpleNamespace(player=1, difficulty='AUTO', enemy_bases=dashboard.ENEMY_BASES,
                               virus_max=None, output=args.output, scenario=scenario_path,
                               hz=5, fps=15, input_hz=100, port=28111, action_mode='tank')
    root = tk.Tk()
    root.withdraw()
    recording = ui = None
    report = dict(status='failed', diagnostic_map_replay=True,
                  live_controller_video_alignment_tested=False)
    try:
        with patch.object(recorder_module,'DualSense') as pad, patch.object(recorder_module,'WindowsCapture') as capture:
            pad.return_value.devices.return_value = []
            capture.return_value.windows.return_value = []
            ui = recorder_module.RecorderDashboard(root, scenario, dashboard.load_catalog(), settings)
            root.geometry('1450x920+25000+25000')
            root.deiconify()
            root.update()
            root.withdraw()
            recording = Recording(args.output/'map_replay',15,dict(hwnd=0,title='diagnostic replay'),
                                  dict(name='no controller'),dict(player=1,diagnostic_map_replay=True))
            ui.recording = recording
            visits = []
            for index in (0,1,1,0):
                sample = dict(sources[index]['sample'])
                start = time.perf_counter_ns()
                sample['_read_started_ns'] = start
                sample['_read_finished_ns'] = time.perf_counter_ns()
                ui.previous = ui.sample
                ui.sample = sample
                ui.refresh()
                root.update_idletasks()
                if recording.error:
                    raise RuntimeError(recording.error)
                visits.append(ui.view['room'])
            ui.recording = None
            recording.close()
            maps = sorted((recording.folder/'maps').glob('*.json'))
            expected = [visits[0], visits[1], visits[3]]
            actual = [json.loads(path.read_text())['room'] for path in maps]
            if len(maps) != 3 or actual != expected:
                raise AssertionError('Room visits did not create exactly three matching snapshots')
            images = []
            for path in maps:
                metadata = json.loads(path.read_text())
                with Image.open(path.with_suffix('.png')) as image:
                    colors = {color for _,color in image.convert('RGB').getcolors(image.width*image.height)}
                    if min(image.size) < 250 or (192,132,252) not in colors:
                        raise AssertionError('Map snapshot missing layout or player marker')
                    images.append(dict(file=str(path.with_suffix('.png')),size=list(image.size),
                                       player_marker_present=True,table_names=list(metadata['initial_tables'])))
                labels = [row[0] for row in metadata['initial_tables']['Episode']['rows']]
                if any('survivors' in label.lower() for label in labels):
                    raise AssertionError('Obsolete clear-flag-as-survivors label remains')
            report.update(status='passed', replayed_rooms=visits, saved_rooms=actual,
                          state_records=recording.state_count, images=images,
                          duplicate_same_room_snapshot_suppressed=True)
    except BaseException as exc:
        report.update(error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if ui:
            ui.recording = None
            ui.controller.close()
        if recording and not recording.stop_event.is_set():
            recording.error = report.get('error')
            recording.close()
        root.destroy()
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
