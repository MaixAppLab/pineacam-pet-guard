"""On-device theme, controls, pet cards and preview overlays."""
from math import isqrt
from pathlib import Path
import json
import os
import tempfile
import wave

from . import paths
from .audio import wav_pcm
from .i18n import STRINGS, tr
from .traits import editor_profile
from .paths import BUTTON_TOP, DRAW_BOTTOM, HEADER_HEIGHT, HEIGHT, WIDTH
from .profiles import PROFILE_LOCK, cue_paths, effective_pets, media_file, permission_overrides, profile_path, save_managed_profiles


EXIT_BUTTON = (4, 2, 104, 36)
STAY_BUTTON = (48, 310, 248, 56)
CONFIRM_EXIT_BUTTON = (344, 310, 248, 56)


def hit_button(x, y, rect):
    left, top, width, height = rect
    return left <= x < left + width and top <= y < top + height


class DeviceTheme:
    """Small native drawing vocabulary shared by the editor, preview and cards."""
    def __init__(self, image):
        rgb = image.Color.from_rgb
        self.paper = rgb(245,245,238); self.card = rgb(255,254,250)
        self.forest = rgb(25,62,54); self.ink = rgb(23,60,52); self.sub = rgb(83,108,97)
        self.leaf = rgb(155,217,183); self.warm = rgb(243,186,145); self.line = rgb(217,223,212)
        self.muted = rgb(224,227,217); self.dim = rgb(92,99,90); self.green = rgb(38,105,76)

    def panel(self, c, x,y,w,h,color,r=8):
        c.draw_rect(x+r,y,w-2*r,h,color,-1)
        c.draw_rect(x,y+r,w,h-2*r,color,-1)
        for cx in (x+r,x+w-r-1):
            for cy in (y+r,y+h-r-1):
                c.draw_circle(cx,cy,r,color,-1)

    def text(self,c,x,y,value,color=None,wrap=False):
        c.draw_string(x,y,str(value),self.ink if color is None else color,font='pet',wrap=wrap)

    def button(self,c,x,y,w,h,label,style):
        bg,fg = {'primary':(self.green,self.card),'secondary':(self.leaf,self.forest),
                 'disabled':(self.muted,self.dim),'working':(self.warm,self.ink),
                 'stop':(self.forest,self.leaf)}[style]
        self.panel(c,x,y,w,h,bg)
        width = sum(12 if ord(ch)<128 else 22 for ch in label)
        self.text(c,x+max(6,(w-width)//2),y+(h-24)//2,label,fg)


def device_controls(ready, drawing, can_confirm, armed, busy, available, blocker=''):
    if drawing:
        return [(tr('redraw'),'working','redraw'),
                (tr('confirm'),'primary','confirm') if can_confirm else ('','hidden',None),
                (tr('cancel'),'secondary','cancel')]
    if armed:
        # Keep Stop on the right without making the preview on the left tappable.
        return [('', 'hidden', None), (tr('stop'), 'stop', 'toggle')]
    edit = (tr('busy'),'disabled',None) if busy else (
        tr('resetZone') if ready else tr('draw'),'secondary','draw')
    if ready and available and not busy:
        guard = (tr('start'),'primary','toggle')
    else:
        guard = (tr('drawFirst') if not ready else (tr(blocker or 'checkConfig') if not available else tr('wait')),'disabled',None)
    return [edit,guard]


class PetSettings:
    """One paged, opaque pet card; edits only the active profile's allowed boolean."""
    def __init__(self, root):
        self.root = root
        self.path = profile_path(root)
        self.permissions = paths.DATA / 'permissions.json'
        self.pets = [editor_profile(p) for p in effective_pets(self.path, self.permissions)]
        if not self.pets or any(not isinstance(p, dict) or not isinstance(p.get('name'), str)
                                or type(p.get('allowed')) is not bool for p in self.pets):
            raise ValueError('Invalid profiles')
        self.index = 0
        self.menu = False
        self.notice = ''
        self.dirty = True

    @property
    def pet(self):
        return self.pets[self.index]

    def set_allowed(self, value, sounds):
        with PROFILE_LOCK:
            return self._set_allowed(value, sounds)

    def _set_allowed(self, value, sounds):
        if self.path != profile_path(self.root):
            raise ValueError('Profile changed; reopen settings')
        data = json.loads(self.path.read_text(encoding='utf-8'))
        name = self.pet['name']
        matches = [p for p in data['pets'] if p['name'] == name]
        if len(matches) != 1:
            raise ValueError('Profile changed')
        cues = None if value else cue_paths(self.root, matches[0])
        if cues:
            for path in cues:
                wav_pcm(path)
        if self.path == paths.DATA/'profiles.json':
            matches[0]['allowed'] = value
            save_managed_profiles(data['pets'])
            self.pet['allowed'] = value
            if cues is None: sounds.pop(name,None)
            else: sounds[name]=cues
            return
        values = permission_overrides(self.permissions)
        values[name] = value
        self.permissions.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile('w', dir=self.permissions.parent, encoding='utf-8', delete=False) as out:
                temp = out.name
                json.dump(values, out, ensure_ascii=False, indent=2)
                out.write('\n'); out.flush(); os.fsync(out.fileno())
            os.replace(temp, self.permissions)
            directory = os.open(self.permissions.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temp and os.path.exists(temp):
                os.unlink(temp)
        if permission_overrides(self.permissions).get(name) is not value:
            raise ValueError('Permission read-back mismatch')
        self.pet['allowed'] = value
        if value:
            sounds.pop(name, None)
        else:
            sounds[name] = cues
        print(f'[pet_guard] Permission verified: {name} allowed={value} path={self.permissions.resolve()}', flush=True)

    def tap(self, x, y, sounds):
        self.dirty = True
        if x >= 520 and y < 56:
            return 'back'
        if self.menu:
            self.menu = False
            if 390 <= x < 620 and 285 <= y < 381:
                try:
                    self.set_allowed(y < 333, sounds)
                    self.notice = tr('saved')
                except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
                    print(f'[pet_guard] Permission not verified: {self.permissions.resolve()} ({type(error).__name__})', flush=True)
                    self.notice = tr('notSaved')
            return
        if 390 <= x < 620 and 234 <= y < 283:
            self.menu = True
        elif y >= 422:
            if x < 170 and self.index > 0:
                self.index -= 1
                self.notice = ''
            elif x >= 470 and self.index+1 < len(self.pets):
                self.index += 1
                self.notice = ''

    def avatar(self, canvas, image, fmt):
        name = self.pet['name']
        folder = (self.root / 'pet_images').resolve()
        filenames = [self.pet['avatar']] if self.pet.get('avatar') else [name+ext for ext in ('.jpg','.png','.jpeg')]
        for filename in filenames:
            if not isinstance(filename, str) or Path(filename).name != filename:
                continue
            path = media_file(self.root,'pet_images',filename)
            if path is None:
                continue
            try:
                thumb = image.load(str(path)).resize(144,144,image.Fit.FIT_COVER)
                if thumb.format() != fmt:
                    thumb = thumb.to_format(fmt)
                canvas.draw_image(24,72,thumb)
                # Mask the square's corners with the card colour. Use pixel
                # centres and integer spans; never modify the source photo.
                background = image.Color.from_rgb(255,254,250)
                for row in range(144):
                    span = isqrt(144**2 - (2*row + 1 - 144)**2)
                    inset = (144-span)//2
                    if inset:
                        canvas.draw_rect(24,72+row,inset,1,background,-1)
                        canvas.draw_rect(168-inset,72+row,inset,1,background,-1)
                return
            except (OSError, RuntimeError, AttributeError, ValueError):
                continue
        # Draw a default paw avatar locally; no bundled or network image needed.
        mint = image.Color.from_rgb(54,100,78)
        canvas.draw_circle(96,144,71,image.Color.from_rgb(220,233,217),-1)
        for x,y,r in [(96,159,29),(56,131,10),(80,112,11),(109,112,11),(133,131,10)]:
            canvas.draw_circle(x,y,r,mint,-1)

    def render(self, image, fmt, saving=False):
        t = DeviceTheme(image)
        c = image.Image(WIDTH,HEIGHT,fmt,bg=t.paper)
        t.button(c,520,4,112,48,tr('back'),'secondary')
        t.button(c,*EXIT_BUTTON,tr('exit'),'secondary')
        t.panel(c,12,60,616,168,t.card,12)
        self.avatar(c,image,fmt)
        p = self.pet
        t.text(c,190,75,p['name']); t.text(c,190,116,tr('profileLine',species=STRINGS.get(p.get('species'),''),size=STRINGS.get(p.get('size'),'')),t.sub)
        t.text(c,190,158,tr('colorLine',colors=', '.join(map(str,p.get('colors',[])))),t.sub,True)
        t.panel(c,12,232,616,55,t.card,12); t.text(c,24,247,tr('permission'))
        permission = tr('allow') if p['allowed'] else tr('deny')
        t.button(c,390,234,230,49,tr('saving') if saving else permission,
                 'working' if self.menu or saving else 'secondary')
        t.panel(c,12,302,616,78,t.card,12)
        t.text(c,24,312,tr('descLine',description=p.get('description','')),t.sub,True)
        c.draw_rect(0,383,WIDTH,97,t.paper,-1); t.text(c,24,390,self.notice,t.sub)
        t.button(c,8,422,160,52,tr('previous'),'disabled' if self.index == 0 else 'secondary')
        t.button(c,472,422,160,52,tr('next'),'disabled' if self.index+1 == len(self.pets) else 'secondary')
        t.text(c,286,438,f'{self.index+1} / {len(self.pets)}',t.sub)
        if self.menu and not saving:
            for i,value in enumerate((True,False)):
                chosen = p['allowed'] is value
                t.button(c,390,285+48*i,230,48,tr('allow') if value else tr('deny'),
                         'primary' if chosen else 'secondary')
        return c


def overlay(image, fmt, message, playing, detector_status, armed, api_status=None,
            editor_state=(False, False, None), available=True, working=False, dragging=False, blocker=''):
    """Create the transparent status layer shown above the camera preview."""
    canvas = image.Image(
        WIDTH,
        HEIGHT,
        fmt,
        bg=image.Color.from_rgba(0, 0, 0, 0),
    )
    paint_controls(canvas, image, message, playing, detector_status, armed, api_status,
                   editor_state, available, working, dragging, blocker)
    return canvas


def paint_controls(canvas, image, message, playing, detector_status, armed, api_status,
                   editor_state, available, working, dragging, blocker=''):
    """Draw directly on the RGB preview in MaixVision, or on the display overlay."""
    t = DeviceTheme(image)
    canvas.draw_rect(0, 0, WIDTH, HEADER_HEIGHT, t.forest, -1)
    ready, drawing, rect = editor_state
    title = (tr('preview') if dragging else tr('drag')) if drawing else (tr('guardOn') if armed else tr('idle'))
    t.button(canvas,*EXIT_BUTTON,tr('exit'),'secondary')
    t.text(canvas,118,8,title,t.card)
    badge = (tr('saveFailed') if drawing and message == 'save_error' else tr('audioError') if message == 'wav_error' else
             tr('playing') if playing else api_status or tr('apiReady'))
    attention = working or playing or message in ('save_error','wav_error') or badge not in (tr('apiReady'),tr('apiIdle'))
    t.text(canvas,310,8,badge,t.warm if attention else t.leaf)
    t.button(canvas,532,2,104,36,tr('settings'),'disabled' if dragging else 'secondary')
    controls = device_controls(ready,drawing,bool(rect) and not dragging,armed,working or playing,available,blocker)
    width = WIDTH//len(controls)
    for i,(label,style,_) in enumerate(controls):
        if style != 'hidden':
            t.button(canvas,4+i*width,BUTTON_TOP,width-8,48,label,style)
    if drawing:
        cyan = t.leaf
        canvas.draw_rect(2,HEADER_HEIGHT,WIDTH-4,DRAW_BOTTOM-HEADER_HEIGHT,cyan,2)
        if rect and rect[2] > rect[0] and rect[3] > rect[1]:
            l,t,r,b = rect
            canvas.draw_rect(l,t,r-l,b-t,cyan,3)
            for x,y in ((l,t),(r,t),(l,b),(r,b)):
                canvas.draw_rect(max(0,min(WIDTH-8,x-4)),y-4,8,8,cyan,-1)


def exit_page(image, fmt, armed=False, drawing=False, waiting=False):
    """Opaque confirmation/shutdown screen on the same display channel."""
    t = DeviceTheme(image)
    canvas = image.Image(WIDTH,HEIGHT,fmt,bg=t.paper)
    t.panel(canvas,24,108,592,284,t.card,12)
    t.text(canvas,48,132,tr('exiting' if waiting else 'exitTitle'))
    key = 'exitWait' if waiting else 'exitGuard' if armed else 'exitDrawing' if drawing else 'exitTitle'
    t.text(canvas,48,186,tr(key),t.sub,True)
    if not waiting:
        t.button(canvas,*STAY_BUTTON,tr('stay'),'secondary')
        t.button(canvas,*CONFIRM_EXIT_BUTTON,tr('exit'),'primary')
    return canvas


def draw_detections(frame, tracks, image, zone):
    """Draw local YOLO results directly on the camera frame."""
    if zone:
        l, t, r, b = zone
        frame.draw_rect(l, t, r-l, b-t, image.Color.from_rgb(255, 208, 30), 2)
    for pet in tracks:
        item = pet.box
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        color = image.Color.from_rgb(155, 217, 183) if item['label'] == 'cat' else image.Color.from_rgb(243, 186, 145)
        frame.draw_rect(x, y, w, h, color, 3)
        # Boxes at the edge may be narrower than the center marker.
        mw, mh = min(6,w), min(5,h)
        frame.draw_rect(x+(w-mw)//2, y+h-mh, mw, mh, color, -1)
        state = tr('zone' if pet.present else 'outside')
        label = pet.name if pet.name != 'unknown' or pet.candidate == 'unknown' else f'{pet.candidate}?'
        if label == 'unknown': label = tr('unknown')
        text = f'#{pet.number} {label} {state} {item["score"]:.2f}'
        frame.draw_string(x, max(4, y - 24), text, color, font="pet", wrap=False)
