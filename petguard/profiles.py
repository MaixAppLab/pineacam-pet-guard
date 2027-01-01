"""Profile persistence, media validation and access permissions."""
from pathlib import Path
import hashlib
import io
import json
import os
import tempfile
import threading
import wave

from . import paths
from .audio import wav_pcm
from .i18n import tr
from .traits import editor_profile


PROFILE_LOCK = threading.RLock()
PROFILE_REV = 0


def media_file(root, folder, name):
    if not isinstance(name,str) or not name or Path(name).name != name or name in ('.','..'):
        return None
    for base in (paths.DATA/'media'/folder, root/folder):
        p = base/name
        if not p.is_symlink() and p.is_file() and p.resolve().parent == base.resolve():
            return p
    return None


def profile_path(root):
    managed = paths.DATA/'profiles.json'
    if managed.is_file():
        return managed
    return root / 'config/pets.json'


def permission_overrides(path):
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict) or any(type(v) is not bool for v in values.values()):
        raise ValueError('Invalid saved permissions')
    return values


def effective_pets(profile, permissions):
    pets = json.loads(profile.read_text(encoding='utf-8'))['pets']
    values = {} if profile == paths.DATA/'profiles.json' else permission_overrides(permissions)
    for pet in pets:
        if pet['name'] in values:
            pet['allowed'] = values[pet['name']]
    return pets


class ProfileError(ValueError):
    pass


def web_profiles(root):
    pets = effective_pets(profile_path(root),paths.DATA/'permissions.json')
    rev = hashlib.sha256(json.dumps(pets,sort_keys=True).encode()).hexdigest()
    return [editor_profile(pet) for pet in pets], rev


def media_choices(root):
    def names(folder, extensions):
        files = set()
        for base in (root/folder,paths.DATA/'media'/folder):
            if base.is_dir():
                files.update(p.name for p in base.iterdir() if p.suffix.lower() in extensions
                             and not p.is_symlink() and p.is_file())
        return sorted(files)
    return dict(images=names('pet_images',{'.jpg','.jpeg','.png'}), sounds=names('sounds',{'.wav'}))


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp = f.name; f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp and os.path.exists(temp): os.unlink(temp)


def save_managed_profiles(pets):
    global PROFILE_REV
    atomic_bytes(paths.DATA/'profiles.json',(json.dumps({'pets':pets},ensure_ascii=False,indent=2)+'\n').encode())
    PROFILE_REV += 1


def store_media(data, kind):
    if kind == 'avatar' and data.startswith(b'\xff\xd8\xff'):
        folder,ext = 'pet_images','.jpg'
    elif kind == 'avatar' and data.startswith(b'\x89PNG\r\n\x1a\n'):
        folder,ext = 'pet_images','.png'
    elif kind == 'wav':
        with wave.open(io.BytesIO(data),'rb') as w:
            if (w.getframerate(),w.getnchannels(),w.getsampwidth()) != (24000,1,2) or not 0 < w.getnframes() <= 240000 or len(w.readframes(w.getnframes())) != 2*w.getnframes():
                raise ProfileError(tr('badWav'))
        folder,ext = 'sounds','.wav'
    else:
        raise ProfileError(tr('badFile'))
    name = 'upload-'+hashlib.sha256(data).hexdigest()[:20]+ext
    atomic_bytes(paths.DATA/'media'/folder/name,data)
    return name


def validate_profiles(rows,root):
    if not isinstance(rows,list) or not 1 <= len(rows) <= 12:
        raise ProfileError(tr('badCount'))
    pets, used = [], set()
    for row in rows:
        if not isinstance(row,dict): raise ProfileError(tr('badProfile'))
        def text(key,limit):
            v = row.get(key)
            if not isinstance(v,str) or not v.strip() or len(v.strip())>limit:
                raise ProfileError(tr('badField',field=tr(key),limit=limit))
            return v.strip()
        name = text('name',48)
        if name.casefold() in used|{'unknown'} or any(c in name for c in '/\\') or not name.isprintable():
            raise ProfileError(tr('badName'))
        used.add(name.casefold())
        colors = row.get('colors')
        if not isinstance(colors,list) or not 1<=len(colors)<=12 or any(not isinstance(c,str) or not c.strip() or len(c)>40 for c in colors):
            raise ProfileError(tr('badColors'))
        row = editor_profile(row)
        if row.get('species') not in ('dog','cat') or row.get('size') not in ('small','medium','large') or type(row.get('allowed')) is not bool:
            raise ProfileError(tr('badChoice'))
        pet = dict(name=name,species=row['species'],size=row['size'],colors=[c.strip() for c in colors],
                   description=text('description',600),allowed=row['allowed'])
        for field,folder,exts,default in [('avatar','pet_images',{'.png','.jpg','.jpeg'},''),
                ('enter_wav','sounds',{'.wav'},'unauthorized_entry.wav'),('exit_wav','sounds',{'.wav'},'approved_exit.wav')]:
            filename=row.get(field) or default
            if not filename: continue
            if not isinstance(filename,str) or Path(filename).suffix.lower() not in exts or not media_file(root,folder,filename):
                raise ProfileError(tr('missingMedia',field=tr(field)))
            if folder=='sounds': wav_pcm(media_file(root,folder,filename))
            pet[field]=filename
        pets.append(pet)
    return pets


def cue_paths(root, pet):
    paths = []
    for field, default in [('enter_wav', 'unauthorized_entry.wav'), ('exit_wav', 'approved_exit.wav')]:
        filename = pet.get(field, default)
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith('.wav'):
            raise ValueError('Expected a WAV filename')
        path = media_file(root,'sounds',filename) or root/'sounds'/filename
        if not path.is_file() and filename != default:
            print(f'[pet_guard] {pet["name"]}: missing {filename}; using generic {default}', flush=True)
            path = root / 'sounds' / default
        paths.append(path)
    return paths
