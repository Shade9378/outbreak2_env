"""Resource identity from mined metadata; behavioral capabilities stay unknown."""
import json
from functools import lru_cache
from pathlib import Path

TYPE_NAMES = {1:'Human zombie',2:'Zombie dog · probable',
    0x11:'Zombie crowd resource · probable',0x1F:'Unused zombie resource · probable',
    0x20:'Elephant · probable',0x25:'Low-poly zombie resource · probable',
    0x41:'Hyena · probable'}


@lru_cache(maxsize=1)
def catalog():
    path=Path(__file__).resolve().parents[1]/'derived/enemy_type_catalog.json'
    try: data=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError): return {}
    return {(r['type'],v['variant']):v for r in data['types'] for v in r['variants']}


def identity(kind,variant=None,stable=True):
    name=TYPE_NAMES.get(kind,f'Creature type {kind} (unmapped)')
    if variant is None or not stable:return name,None
    descriptor=catalog().get((kind,variant))
    model=descriptor.get('model_path') if descriptor else None
    model=model.rsplit('\\',1)[-1] if model else None
    if kind==1 and model in ('E01_31','E01_32'):
        name='Green / plant zombie · probable'
    return f'{name} · variant {variant} · {model or "model unresolved"}',model
