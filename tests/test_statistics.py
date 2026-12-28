import tempfile
import unittest
from pathlib import Path
from petguard.statistics import Statistics


class Pet:
    inside = present = True
    name = 'unknown'
    number = 4


class StatisticsTests(unittest.TestCase):
    def test_lifecycle_attribution_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            now = [0.0]; path = Path(d)/'history.jsonl'
            s = Statistics(path,lambda: 1000+now[0],lambda:now[0]); p = Pet()
            s.start(); s.observe([p],[p],0); now[0]=.4; p.name='cat'; s.observe([p],[p],.4)
            self.assertEqual(s.report()['pets']['cat']['seconds'],.4)
            now[0]=1; s.observe([p],[],1); now[0]=2; s.observe([],[],2); s.stop('disarmed')
            restarted = Statistics(path); report = restarted.report(); period = report['sessions'][0]
            self.assertEqual((period['start'],period['end'],period['seconds']),(1000,1002,2))
            self.assertEqual(report['pets']['cat'],dict(visits=1,seconds=.4,warnings=0,praise=0))
            self.assertEqual(period['events'][-2]['reason'],'track lost')
            restarted.start(); restarted.cue('dog','enter'); restarted.cue('dog','exit')
            report=Statistics(path).report(); interrupted=report['sessions'][0]
            self.assertEqual(interrupted['status'],'interrupted'); self.assertIsNone(interrupted['end'])
            self.assertEqual(report['pets']['dog']['praise'],1)

    def test_partial_last_line_and_empty_period(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'history.jsonl';path.write_bytes(b'{"broken":')
            s=Statistics(path);s.start();s.stop('settings opened');r=s.report()
            self.assertEqual(r['skipped'],1);self.assertEqual(len(r['sessions']),1);self.assertEqual(r['pets'],{})
