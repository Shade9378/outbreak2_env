import argparse
import configparser
import hashlib
import json
from pathlib import Path
import shutil
from src.environment.episode_signals import PROFILE,documented_profile

ROOT=Path(__file__).resolve().parents[1]


def read_ini(path):
    ini=configparser.ConfigParser(interpolation=None,strict=False);ini.optionxform=str
    if not ini.read(path,encoding='utf-8-sig'):raise ValueError(f'Missing settings: {path}')
    return ini


def prepare(source, executable, iso, config_file, output, port=28111, episode_profile=None):
    if episode_profile not in (None,PROFILE):raise ValueError('Unknown episode profile')
    source,executable,iso,output=map(lambda p:Path(p).resolve(),(source,executable,iso,output))
    if output.exists():raise ValueError('Training data directory already exists; reuse its manifest or choose a new directory')
    if not 1024<=port<=65535:raise ValueError('Invalid PINE port')
    if not executable.is_file() or not iso.is_file():raise ValueError('PCSX2 executable and game ISO must exist')
    if any((executable.parent/name).exists() for name in ('portable.ini','portable.txt')):
        raise ValueError('Executable has a portable marker; private -datapath cannot be assumed')
    ini=read_ini(source/'inis/PCSX2.ini')
    original_hash=hashlib.sha256((source/'inis/PCSX2.ini').read_bytes()).hexdigest()
    profile=read_ini(source/'inputprofiles/Outbreak_Bot_Probe.ini')
    config=json.loads(Path(config_file).read_text(encoding='utf-8'))
    state=Path(config['reset']['state_file'])
    bios=(source/ini['Folders']['Bios']/ini['Filenames']['BIOS']).resolve()
    if not bios.is_file() or not state.is_file():raise ValueError('Selected BIOS/save file missing')
    output.mkdir(parents=True)
    application=output/'PCSX2';application.mkdir()
    for folder in ('inis','bios','sstates','memcards','logs','cache','inputprofiles','gamesettings','snaps','videos','cheats','patches','resources','textures'):
        (application/folder).mkdir()
    shutil.copy2(bios,application/'bios'/bios.name)
    shutil.copy2(state,application/'sstates'/state.name)
    card_hashes={}
    for key,value in ini.items('MemoryCards'):
        if not key.endswith('_Filename') or not value:continue
        path=Path(value)
        if not path.is_absolute():path=source/ini['Folders']['MemoryCards']/path
        if path.is_file():
            name=path.name;shutil.copy2(path,application/'memcards'/name)
            card_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            ini['MemoryCards'][key]=name
    directories={'Bios':'bios','Savestates':'sstates','MemoryCards':'memcards','Logs':'logs','Cache':'cache',
                 'InputProfiles':'inputprofiles','Snapshots':'snaps','Videos':'videos','Cheats':'cheats',
                 'Patches':'patches','UserResources':'resources','Textures':'textures'}
    for key,value in directories.items():ini['Folders'][key]=str(application/value)
    ini['UI'].update(StartPaused='false',PauseOnFocusLoss='false',StartFullscreen='false',SetupWizardIncomplete='false')
    ini['EmuCore'].update(EnablePINE='true',PINESlot=str(port),SaveStateOnShutdown='false',EnableCheats='false')
    ini['EmuCore']['EnableDiscordPresence']='false'
    if ini.has_section('Achievements'):ini.remove_section('Achievements')
    ini.add_section('Achievements');ini['Achievements']['Enabled']='false'
    ini['Framerate']['NominalScalar']='1'
    if not ini.has_section('InputSources'):ini.add_section('InputSources')
    ini['InputSources'].update(SDL='false',DInput='false',XInput='true')
    for section in ('Pad','Pad1'):
        if ini.has_section(section):ini.remove_section(section)
        ini.add_section(section);ini[section].update(dict(profile.items(section)))
    for section in ('Pad2','Pad3','Pad4','Pad5','Pad6','Pad7','Pad8'):
        if ini.has_section(section):ini.remove_section(section)
        ini.add_section(section);ini[section]['Type']='None'
    with (application/'inis/PCSX2.ini').open('w',encoding='utf-8') as stream:ini.write(stream)
    config.update(port=port,controls_verified=False,
        input_guard=dict(settings_file=str(application/'inis/PCSX2.ini'),xinput_index=0))
    if episode_profile:
        config['episode_profile']=documented_profile()
        config.setdefault('env',{}).update(reward_mode='game_score',score_scale=.001,max_steps=60000,result_timeout=120)
    config['reset']['state_file']=str(application/'sstates'/state.name)
    config['reset']['state_sha256']=hashlib.sha256(state.read_bytes()).hexdigest()
    config_path=output/'environment.local.json';config_path.write_text(json.dumps(config,indent=2)+'\n')
    manifest=dict(executable=str(executable),iso=str(iso),data_path=str(output),port=port,
        application_data_path=str(application),
        environment_config=str(config_path),source_settings=str(source/'inis/PCSX2.ini'),
        source_settings_sha256=original_hash,source_save=str(state),source_save_sha256=config['reset']['state_sha256'],
        source_card_hashes=card_hashes,controls_validated=False)
    (output/'instance.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--executable',type=Path,required=True)
    p.add_argument('--iso',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'derived/training/emulator');p.add_argument('--port',type=int,default=28111)
    p.add_argument('--episode-profile',choices=[PROFILE])
    a=p.parse_args();print(json.dumps(prepare(a.source,a.executable,a.iso,a.config,a.output,a.port,a.episode_profile),indent=2))
