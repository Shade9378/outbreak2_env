"""Summarize recorded probes without opening PCSX2 or a controller."""
import argparse
import json
from pathlib import Path


def summarize(path):
    commands = []
    current = None
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    for row in rows:
        event = row['event']
        if event == 'command_begin':
            current = dict(tag=row['command'].get('tag', row['command'].get('name')),
                command=row['command'], start_seconds=row['monotonic_seconds'],
                before=row['state'], samples=[], windows=[])
        elif event == 'sample' and current is not None:
            current['samples'].append(row)
        elif event == 'command_done' and current is not None:
            samples = current.pop('samples')
            window = None
            rooms = [current['before']['resource_room']]
            for sample in samples:
                state = sample['state']
                if state['resource_room'] != rooms[-1]:
                    rooms.append(state['resource_room'])
                blocked = state['door_detector']['active']
                if blocked is True:
                    if window is None:
                        window = dict(start_seconds=sample['monotonic_seconds'],
                            start_tick=state['tick'], retained_samples=0,
                            xinput_missing=0, nonneutral_after_entry_tick=0,
                            nonneutral_at_entry_tick=0)
                    window['retained_samples'] += 1
                    virtual = state.get('virtual_input')
                    if virtual is None:
                        window['xinput_missing'] += 1
                    elif any(value != 0 for value in virtual.values()):
                        key = 'nonneutral_after_entry_tick' if state['tick'] > window['start_tick'] else 'nonneutral_at_entry_tick'
                        window[key] += 1
                elif blocked is False and window is not None:
                    window.update(end_seconds=sample['monotonic_seconds'], end_tick=state['tick'],
                        wall_seconds=sample['monotonic_seconds']-window['start_seconds'],
                        counter_units=state['tick']-window['start_tick'])
                    current['windows'].append(window)
                    window = None
            if window is not None:
                current['windows'].append(dict(window, incomplete=True))
            before, after = current['before'], row['after']
            current.update(after=after, room_sequence=rooms, actions_seen=row['actions_seen'],
                aim_range=row['aim_range'], displacement_ab=[after['position_a']-before['position_a'],
                    after['position_b']-before['position_b']],
                heading_delta_wrapped=(after['heading']-before['heading']+32768)%65536-32768,
                outcomes=row['outcomes'], wall_seconds=row['monotonic_seconds']-current['start_seconds'])
            commands.append(current)
            current = None
    return dict(source=str(path), commands=commands,
        closed=any(r['event'] == 'closed' for r in rows),
        reset_restored=any(r['event'] == 'restored' for r in rows),
        failures=[r for r in rows if r['event'] == 'failed'],
        interpretation='Measured transport/state evidence; semantic effects require context-specific assessment')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Input and output must differ')
    report = summarize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(commands=len(report['commands']), failures=len(report['failures']),
        closed=report['closed'], output=str(args.output))))


if __name__ == '__main__':
    main()
