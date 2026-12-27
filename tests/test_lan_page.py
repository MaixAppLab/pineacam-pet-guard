import http.client
import socket
import unittest
import json
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from main import lan_page
from guard_stats import Statistics


class LanPageTests(unittest.TestCase):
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
                        self.assertIn(b'Guard statistics',body)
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