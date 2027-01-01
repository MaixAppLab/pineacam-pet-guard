"""Small append-only statistics journal, independent of camera and MAP."""
import json
import logging
import os
import threading
import time
import uuid
from pathlib import Path


class Statistics:
    def __init__(self, path, wall=time.time, clock=time.monotonic):
        self.path, self.wall, self.clock = Path(path), wall, clock
        self.lock = threading.Lock()
        self.active = None
        self.open_visits = {}
        self.error = False
        self.tail_checked = False

    def _event(self, kind, **fields):
        row = dict(session=self.active, time=self.wall(), elapsed=max(0,self.clock()-self.started), kind=kind, **fields)
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self.path.open('a+b') as f:
                if not self.tail_checked and f.tell():
                    f.seek(-1, os.SEEK_END)
                    if f.read(1) != b'\n':
                        f.write(b'\n')  # isolate an interrupted append
                self.tail_checked = True
                f.write((json.dumps(row, ensure_ascii=False)+'\n').encode())
                f.flush()
                if kind == 'stop':
                    os.fsync(f.fileno())
            self.error = False
        except OSError:
            if not self.error:
                logging.getLogger('pet_guard').warning('Statistics journal unavailable')
            self.error = True
            self.tail_checked = False

    def start(self):
        with self.lock:
            if self.active is not None:
                return
            self.active = uuid.uuid4().hex
            self.started = self.clock()
            self._event('start')

    def _close(self, track, reason):
        visit, name, duration, _ = self.open_visits.pop(track)
        self._event('visit_end', visit=visit, track=track.number, pet=name, seconds=duration, reason=reason)

    def observe(self, tracks, visible, now):
        with self.lock:
            if self.active is None:
                return
            for p in list(self.open_visits):
                if p not in tracks or not p.inside:
                    self._close(p, 'track lost' if p not in tracks else 'outside')
                elif p not in visible or not p.present:
                    self.open_visits[p][3] = None  # don't bill occluded time
            for p in visible:
                if not p.inside or not p.present:
                    continue
                if p not in self.open_visits:
                    visit = uuid.uuid4().hex
                    self.open_visits[p] = [visit,p.name,0.0,now]
                    self._event('visit_start', visit=visit, track=p.number, pet=p.name)
                item = self.open_visits[p]
                # Attribute initially unknown visits once confirmed; split on a
                # changed known name rather than relabelling historical time.
                if p.name != 'unknown' and p.name != item[1]:
                    if item[1] != 'unknown':
                        self._close(p,'identity changed')
                        item = [uuid.uuid4().hex,p.name,0.0,now]
                        self.open_visits[p] = item
                        self._event('visit_start', visit=item[0], track=p.number, pet=p.name)
                    else:
                        item[1] = p.name
                        self._event('identified', visit=item[0], track=p.number, pet=p.name)
                if item[3] is not None and 0 <= now-item[3] <= .5:
                    item[2] += now-item[3]
                item[3] = now

    def cue(self, name, kind):
        with self.lock:
            if self.active is not None:
                self._event('warning' if kind == 'enter' else 'praise', pet=name)

    def stop(self, reason):
        with self.lock:
            if self.active is None:
                return
            for p in list(self.open_visits):
                self._close(p, reason)
            self._event('stop', reason=reason)
            self.active = None

    def reset(self):
        with self.lock:
            if self.active is not None:
                return False
            self.path.unlink(missing_ok=True)
            self.tail_checked = self.error = False
            return True

    def report(self):
        # Pin file and byte count under lock. Aggregate outside it so browser
        # requests don't block the tracking loop while scanning the history.
        with self.lock:
            active = self.active
            elapsed = self.clock()-self.started if active else 0
            live = {v[0]:v[2] for v in self.open_visits.values()}
            error = self.error
            try:
                f = self.path.open('rb')
            except FileNotFoundError:
                f = None
            sessions, skipped = {}, 0
            size = os.fstat(f.fileno()).st_size if f else 0
        if f:
            with f:
                while f.tell() < size:
                    raw = f.readline(size-f.tell())
                    try:
                        row = json.loads(raw)
                        sid, kind, ts = row['session'], row['kind'], row['time']
                        if kind == 'start':
                            sessions[sid] = dict(id=sid,start=ts,end=None,seconds=None,status='interrupted',events=[],visits={})
                        s = sessions[sid]
                        if kind == 'stop':
                            state = 'interrupted' if row.get('reason') in ('app interrupted','app failure') else 'completed'
                            s.update(end=ts,seconds=row['elapsed'],status=state)
                        elif kind == 'visit_start':
                            s['visits'][row['visit']] = dict(pet=row['pet'],seconds=None)
                        elif kind in ('identified','visit_end'):
                            v = s['visits'][row['visit']]; v['pet'] = row['pet']
                            if kind == 'visit_end': v['seconds'] = row['seconds']
                        s['events'].append(row)
                    except (ValueError, KeyError, TypeError):
                        skipped += 1
        totals = {}
        def bucket(table, name):
            return table.setdefault(name, dict(visits=0, seconds=0, warnings=0, praise=0))
        for s in sessions.values():
            if s['id'] == active: s.update(status='active',seconds=elapsed)
            s['pets'] = {}
            for vid,v in s.pop('visits').items():
                pet = bucket(s['pets'],v['pet']); pet['visits'] += 1
                pet['seconds'] += v['seconds'] if v['seconds'] is not None else live.get(vid,0)
            for event in s['events']:
                if event['kind'] in ('warning','praise'):
                    bucket(s['pets'],event['pet'])['warnings' if event['kind']=='warning' else 'praise'] += 1
            for name, values in s['pets'].items():
                dest = bucket(totals,name)
                for k,v in values.items(): dest[k] += v
        return dict(armed=active is not None, sessions=list(reversed(sessions.values())), pets=totals,
                    seconds=sum(s['seconds'] or 0 for s in sessions.values()), skipped=skipped,error=error)
