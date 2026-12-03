"""Passive physical DualSense/PINE/video alignment check; sends no game inputs."""
import argparse
import bisect
import json
from pathlib import Path
import time
import numpy as np
from src.environment.pcsx2_backend import PineClient,Field
from src.environment.telemetry_backend import telemetry_fields
from src.environment.observations import ObservationEncoder
from src.environment.actions import from_input
from src.data_pipeline.demonstrations import export_session
from tools.debug_recording import DualSense,Recording,WindowsCapture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--pid',type=int,required=True)
    p.add_argument('--port',type=int,default=28011);p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    device=DualSense();client=None;recorder=None
    report=dict(status='failed',physical_inputs_generated=False,controller_bindings_changed=False)
    try:
        pads=[d for d in device.devices() if 'dualsense' in d['name'].lower() or 'ps5' in d['name'].lower()]
        if len(pads)!=1:raise RuntimeError('Wake/connect exactly one physical DualSense before recording')
        identity=device.select(pads[0]['index'])
        capture=WindowsCapture();windows=[w for w in capture.windows() if w['pid']==a.pid]
        if not windows:raise RuntimeError('Selected normal emulator has no visible render window')
        window=max(windows,key=lambda w:w['region']['width']*w['region']['height'])
        client=PineClient(a.port)
        if client.game_id()!='SLUS-20984':raise RuntimeError('Unexpected game ID')
        deadline=time.monotonic()+180
        while client.read([Field('health',0x4C6350,'u16')])['health']==0:
            if time.monotonic()>=deadline:raise TimeoutError('Physical check needs a living player; no inputs were sent')
            device.poll();time.sleep(.1)
        scenario=json.loads(Path('derived/wild_things_scenario.json').read_text())
        encoder=ObservationEncoder(scenario)
        binding=json.loads(Path('data/controller_bindings.example.json').read_text())
        binding.update(verified=True,mode='tank',device_guid=identity['guid'],raw_menu_buttons=True,exclude_raw_pause=False)
        candidate=dict(binding,verified=False,validation_status='diagnostic candidate; physical controls not yet correlated')
        (a.output/'physical_binding_candidate.json').write_text(json.dumps(candidate,indent=2)+'\n')
        recorder=Recording(a.output/'session',15,window,identity,dict(player=1,state_hz=10,input_hz=100,
            action_mode='tank',diagnostic_physical_verification=True,scenario_hash=encoder.map_hash,
            scenario_path='derived/wild_things_scenario.json',port=a.port))
        recorder.start_video(capture)
        ready=dict(event='recording',controller=identity,window=window,stop_file=str(a.output/'STOP'))
        (a.output/'ready.json').write_text(json.dumps(ready,indent=2)+'\n');print(json.dumps(ready),flush=True)
        inputs=[];states=[];last_action=None;changes=[];next_state=0.;end=time.monotonic()+a.seconds
        while time.monotonic()<end and not (a.output/'STOP').exists():
            if recorder.error:raise RuntimeError(recorder.error)
            start=time.perf_counter_ns();values=device.poll();finish=time.perf_counter_ns()
            recorder.input(values,start,finish);action=from_input(values,binding)
            inputs.append((finish,action.copy()))
            if last_action is None or not np.array_equal(action,last_action):
                changes.append(dict(**recorder.clock.stamp(finish),action=action.tolist()));last_action=action.copy()
            if time.monotonic()>=next_state:
                start=time.perf_counter_ns();sample=client.read(telemetry_fields());finish=time.perf_counter_ns()
                recorder.state(dict(sample=sample),{},start,finish);states.append((finish,sample))
                next_state=time.monotonic()+.1
            time.sleep(.006)
        recorder.close()
        if recorder.error:raise RuntimeError(recorder.error)
        times=[t for t,_ in inputs];counts=dict(left_intervals=0,left_positive=0,right_intervals=0,right_negative=0,ready_intervals=0,ready_observed=0)
        for (t,s),(u,n) in zip(states,states[1:]):
            i=bisect.bisect_right(times,t)-1;j=bisect.bisect_right(times,u)-1
            if i<0 or j<i or any(not np.array_equal(inputs[k][1],inputs[i][1]) for k in range(i,j+1)):continue
            action=inputs[i][1];yaw=(n['heading']-s['heading']+32768)%65536-32768
            if n['tick']<=s['tick']:continue
            if action[0]==3:counts['left_intervals']+=1;counts['left_positive']+=int(yaw>0)
            if action[0]==4:counts['right_intervals']+=1;counts['right_negative']+=int(yaw<0)
            if action[6]:
                counts['ready_intervals']+=1;counts['ready_observed']+=int(n['action_category']==2 and n['action_id'] in (0,1))
        import imageio_ffmpeg
        frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(recorder.folder/'pcsx2.mp4'))
        result=export_session(recorder.folder,a.output/'dataset',binding,scenario)
        checks=dict(left_correlated=counts['left_positive']>=2,right_correlated=counts['right_negative']>=2,
                    ready_correlated=counts['ready_observed']>=1,video_index_matches=frames==recorder.frame_count,
                    bc_intervals_available=result['report']['bc_eligible']>0)
        manifest_path=a.output/'dataset/manifest.json'
        diagnostic=json.loads(manifest_path.read_text())
        diagnostic['binding'].update(verified=False,validation_status='diagnostic subset check; not a fully calibrated training binding')
        manifest_path.write_text(json.dumps(diagnostic,indent=2)+'\n')
        report.update(status='passed' if all(checks.values()) else 'incomplete',checks=checks,counts=counts,
            controller=identity,input_polls=len(inputs),state_samples=len(states),changes=changes,
            decoded_frames=frames,decoded_video_seconds=seconds,export=result['report'],
            limitations=['Host-clock sampling and frame timestamps; not exact emulated input consumption',
                         'No manual video semantic review implied; all raw channels retained',
                         'Only the sampled physical controls can be validated'])
    except BaseException as exc:
        report['error']=f'{type(exc).__name__}: {exc}';raise
    finally:
        if recorder and not recorder.stop_event.is_set():recorder.close()
        if client:client.close()
        device.close();(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
