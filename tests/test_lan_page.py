import http.client
import socket
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from petguard import config, i18n, paths, profiles, ui
from urllib.parse import urlsplit

from petguard.server import lan_page
from petguard.statistics import Statistics


class LanPageTests(unittest.TestCase):
    def test_key_editor_add_replace_and_access_controls(self):
        with tempfile.TemporaryDirectory() as d, patch.object(paths,'DATA',Path(d)), \
                patch.dict('os.environ',{},clear=True), patch.object(config,'KEY_REV',0):
            stats = Statistics(Path(d)/'journal')
            # Serve the real page, then isolate credentials from the developer's .env.
            with lan_page('127.0.0.1',0,stats) as url, patch.object(paths,'ROOT',Path(d)/'app'):
                def call(payload=None, origin=None, host=None, route='/api/key'):
                    conn = http.client.HTTPConnection('127.0.0.1',urlsplit(url).port,timeout=2)
                    headers = {'Origin':origin or url.rstrip('/'),'Content-Type':'application/json'}
                    if host:
                        headers['Host'] = host
                    try:
                        conn.request('GET' if payload is None else 'POST',route,
                                     None if payload is None else json.dumps(payload),headers)
                        result = conn.getresponse()
                        raw = result.read()
                        for secret in (b'first-secret', b'second-secret'):
                            self.assertNotIn(secret,raw)
                        return result.status,raw
                    finally:
                        conn.close()
                self.assertIn(b'href="/config"',call(route='/')[1])
                self.assertIn(b'type="password"',call(route='/config')[1])
                self.assertFalse(json.loads(call()[1])['configured'])
                add = dict(key='first-secret',revision=0)
                self.assertEqual(call(add,origin='http://other')[0],403)
                self.assertEqual(call(add,origin='http://other',host='other')[0],403)
                with patch('petguard.server.LanPageHandler.local_key_access',return_value=False):
                    self.assertEqual(call(add)[0],403)
                self.assertEqual(call(dict(key='Bearer wrong',revision=0))[0],400)
                self.assertEqual(call(add)[0],200)
                self.assertEqual(config.load_key(),'first-secret')
                self.assertTrue(json.loads(call()[1])['configured'])
                self.assertEqual(call(add)[0],409)
                change = dict(key='second-secret',revision=1)
                stats.start()
                self.assertEqual(call(change)[0],409)
                stats.stop('test')
                with patch.dict('os.environ',PET_GUARD_API_KEY='first-secret'):
                    self.assertTrue(json.loads(call()[1])['managed'])
                    self.assertEqual(call(change)[0],403)
                self.assertEqual(call(change)[0],200)
                self.assertEqual(config.load_key(),'second-secret')
                self.assertEqual(config.KEY_REV,2)
                self.assertEqual((paths.DATA/'.env').stat().st_mode & 0o777,0o600)
                self.assertEqual(call(route='/.env')[0],404)

    def test_settings_crud_defaults_uploads_and_conflicts(self):
        with tempfile.TemporaryDirectory() as d, patch.object(paths, 'DATA',Path(d)/'data'):
            root=Path(d)/'app'; (root/'config').mkdir(parents=True); (root/'sounds').mkdir()
            wav=(Path(__file__).resolve().parents[1]/'sounds/unauthorized_entry.wav').read_bytes()
            for name in ('unauthorized_entry.wav','approved_exit.wav'): (root/'sounds'/name).write_bytes(wav)
            dog=dict(name='Dog',species='dog',size='small',colors=['tan'],allowed=True,description='Tan coat')
            (root/'config/pets.json').write_text(json.dumps({'pets':[dog]})); stats=Statistics(Path(d)/'journal')
            with lan_page('127.0.0.1',0,stats,root) as url:
                def call(route,body=None,kind=None):
                    c=http.client.HTTPConnection('127.0.0.1',urlsplit(url).port,timeout=2)
                    try:
                        headers={'Origin':url.rstrip('/'),'Content-Type':'application/json'}
                        if kind: headers.update({'X-Pet-Media':kind,'Content-Type':'application/octet-stream'})
                        c.request('GET' if body is None else 'POST',route,body if kind or body is None else json.dumps(body),headers)
                        r=c.getresponse(); return r.status,r.read()
                    finally: c.close()
                self.assertEqual(call('/settings')[0],200)
                payload=json.loads(call('/api/pets')[1]);rev=payload['revision']
                cat=dict(dog,name='Cat',species='cat'); post=lambda rows,version:call('/api/pets',{'pets':rows,'revision':version})
                self.assertEqual(post([dict(dog,description='   ')],rev)[0],400)
                self.assertEqual(post([dog,dog],rev)[0],400)
                self.assertEqual(call('/api/media',b'broken','wav')[0],400)
                status,raw=call('/api/media',wav,'wav'); self.assertEqual(status,200);cat['enter_wav']=json.loads(raw)['filename']
                status,raw=call('/api/media',b'\x89PNG\r\n\x1a\nexample','avatar');self.assertEqual(status,200);cat['avatar']=json.loads(raw)['filename']
                self.assertEqual(post([dog,cat],rev)[0],200);self.assertEqual(post([dog],rev)[0],409)
                current=json.loads(call('/api/pets')[1]);self.assertEqual(current['pets'][1]['exit_wav'],'approved_exit.wav')
                address=json.loads(call('/api/stats')[1])['profiles']['Cat']['avatar'];self.assertEqual(call(address)[0],200)
                page=ui.PetSettings(root);page.set_allowed(False,{})
                current=json.loads(call('/api/pets')[1]);self.assertFalse(current['pets'][0]['allowed'])
                self.assertFalse(json.loads(call('/api/guard-state')[1])['armed'])
                stats.start()
                self.assertTrue(json.loads(call('/api/guard-state')[1])['armed'])
                self.assertEqual(post([cat],current['revision'])[0],409)
                self.assertEqual(call('/api/media',wav,'wav')[0],409)
                self.assertEqual(json.loads(call('/api/pets')[1])['revision'],current['revision'])
                stats.stop('test')
                self.assertFalse(json.loads(call('/api/guard-state')[1])['armed'])
                self.assertEqual(post([dict(cat,description='Updated')],current['revision'])[0],200)
                self.assertEqual(list(json.loads(call('/api/stats')[1])['profiles']),['Cat'])
            self.assertEqual(profiles.web_profiles(root)[0][0]['description'],'Updated')
    def test_avatar_allowlist_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root/'config').mkdir(); folder=root/'pet_images'; folder.mkdir()
            (folder/'cat.jpg').write_bytes(b'\xff\xd8\xffexample')
            (folder/'link.png').symlink_to(root/'config/pets.json')
            profiles = [{'name':'cat','species':'cat'},{'name':'dog','species':'dog','avatar':'../config/pets.json'},
                        {'name':'other','species':'dog','avatar':'link.png'}]
            (root/'config/pets.json').write_text(json.dumps({'pets':profiles}))
            stats = Statistics(root/'history'); stats.start(); stats.cue('unknown','enter'); stats.stop('disarmed'); stats.start()
            with lan_page('127.0.0.1',0,stats,root) as url:
                def get(path):
                    client=http.client.HTTPConnection('127.0.0.1',urlsplit(url).port,timeout=2)
                    try:
                        client.request('GET',path); r=client.getresponse(); return r.status,r.getheader('Content-Type'),r.read()
                    finally: client.close()
                info=json.loads(get('/api/stats')[2]); self.assertNotIn('unknown',info['pets'])
                self.assertEqual([s['status'] for s in info['sessions']],['active','completed'])
                for s in info['sessions']:
                    self.assertNotIn('unknown',s['pets']); self.assertNotIn('events',s)
                self.assertIsNone(info['profiles']['dog']['avatar']); self.assertIsNone(info['profiles']['other']['avatar'])
                route=info['profiles']['cat']['avatar']; self.assertEqual(get(route),(200,'image/jpeg',b'\xff\xd8\xffexample'))
                self.assertEqual(get('/pet_images/cat.jpg')[0],404); self.assertEqual(get('/avatars/../config/pets.json')[0],404)

    def test_routes_and_shutdown(self):
        with lan_page('127.0.0.1', 0) as url:
            port = urlsplit(url).port
            for method, path, expected in [('GET','/',200), ('HEAD','/',200),
                                            ('GET','/.env',404), ('POST','/reset',404)]:
                client = http.client.HTTPConnection('127.0.0.1',port,timeout=2)
                try:
                    client.request(method,path)
                    response = client.getresponse()
                    self.assertEqual(response.status,expected)
                    body = response.read()
                    if method == 'GET' and path == '/':
                        self.assertIn(i18n.tr('statistics').encode(),body)
                        self.assertEqual(response.getheader('Cache-Control'),'no-store')
                    if method == 'HEAD':
                        self.assertEqual(body,b'')
                finally:
                    client.close()
        with self.assertRaises(OSError):
            socket.create_connection(('127.0.0.1',port),timeout=1)

    def test_port_collision_is_nonfatal(self):
        with lan_page('127.0.0.1',0) as url:
            with lan_page('127.0.0.1',urlsplit(url).port) as status:
                self.assertEqual(status,'LAN: unavailable')

    def test_stats_and_confirmed_reset(self):
        with tempfile.TemporaryDirectory() as d:
            stats = Statistics(Path(d)/'events.jsonl')
            with lan_page('127.0.0.1',0,stats) as url:
                port = urlsplit(url).port
                def call(method, route, body=None, origin=None):
                    c = http.client.HTTPConnection('127.0.0.1',port,timeout=2)
                    headers = {'Content-Type':'application/json','Origin':origin or url.rstrip('/')}
                    try:
                        c.request(method,route,body,headers); r=c.getresponse(); return r.status,r.read()
                    finally: c.close()
                stats.start(); stats.cue('dog','enter')
                self.assertEqual(call('POST','/api/reset','{"confirm":true}')[0],409)
                details=json.loads(call('GET','/api/stats')[1]); self.assertEqual(details['pets']['dog']['warnings'],1)
                stats.stop('disarmed')
                self.assertEqual(call('POST','/api/reset','{"confirm":true}','http://other')[0],403)
                self.assertEqual(call('POST','/api/reset','{}')[0],400)
                self.assertEqual(call('POST','/api/reset','{"confirm":true}')[0],204)
                self.assertEqual(json.loads(call('GET','/api/stats')[1])['sessions'],[])
