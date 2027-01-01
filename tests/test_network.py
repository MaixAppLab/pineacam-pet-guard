import json
import socket
import ssl
import threading
import unittest
from unittest.mock import MagicMock, patch

from petguard import guard, i18n, network, paths, runtime, vision


HOST = ('api.modelbest.cn', 443)
ANSWER = [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('198.18.1.2', 443))]


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.resolver = network.MapResolver()

    def test_lookup_wait_bounded_single_pending_then_recovered(self):
        release = threading.Event()

        def slow(*args, **kwargs):
            release.wait(5)
            return ANSWER

        with patch.object(socket, 'getaddrinfo', side_effect=slow) as dns:
            try:
                for _ in range(3):
                    with self.assertRaises(socket.gaierror):
                        self.resolver.resolve(HOST, .01)
            finally:
                release.set()
            self.assertEqual(self.resolver.resolve(HOST, 1), ANSWER)
            dns.assert_called_once()

    def test_cache_expiry_and_failure_recovery(self):
        with patch.object(network.time, 'monotonic', return_value=1) as clock, \
                patch.object(socket, 'getaddrinfo', side_effect=[socket.gaierror(), ANSWER, ANSWER]) as dns:
            with self.assertRaises(socket.gaierror):
                self.resolver.resolve(HOST, 1)
            for now in (1, 59, 61):
                clock.return_value = now
                self.assertEqual(self.resolver.resolve(HOST, 1), ANSWER)
            self.assertEqual(dns.call_count, 3)

    def test_real_http_client_preserves_hostname_and_drops_failed_cache(self):
        context = ssl.create_default_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        with patch.object(vision, 'MAP_RESOLVER', self.resolver), \
                patch.object(vision, 'tls_context', return_value=context), \
                patch.object(socket, 'getaddrinfo', return_value=ANSWER), \
                patch.object(socket, 'socket') as tcp, \
                patch.object(context, 'wrap_socket', side_effect=ssl.SSLError('test')) as wrap, \
                patch.object(vision.http.client.HTTPSConnection, 'request') as post:
            self.assertEqual(vision.identify(b'jpeg', 'key', ('text', {})), ([], 'TLS error'))
            tcp.return_value.connect.assert_called_once_with(ANSWER[0][-1])
            self.assertEqual(wrap.call_args.kwargs['server_hostname'], HOST[0])
            self.assertIsNone(self.resolver.cached)
            post.assert_not_called()

    def test_address_fallback(self):
        first, second = MagicMock(), MagicMock()
        first.connect.side_effect = ConnectionRefusedError()
        with patch.object(socket, 'getaddrinfo', return_value=ANSWER * 2), \
                patch.object(socket, 'socket', side_effect=[first, second]):
            self.assertIs(self.resolver.connect(HOST, 4), second)
            first.close.assert_called_once()

    def test_only_pre_upload_failures_get_short_cap(self):
        with patch.object(guard, 'NativeByteTracker'):
            policy = guard.Guard({})
        for status, cap in [('DNS error', 10), ('Connection error', 10), ('Timeout (connect)', 10),
                            ('Network error', 60), ('Timeout (response)', 60), ('HTTP 503', 60)]:
            policy.scene_failures = 6
            policy.api_outcome(status, 100)
            self.assertEqual(policy.scene_retry, 100 + cap)
            self.assertEqual(policy.scene_status, status)
        policy.api_outcome('', 200)
        self.assertEqual((policy.scene_status, policy.scene_retry), ('', 0))

    def test_retry_labels_fit_header(self):
        catalog = json.loads((paths.ROOT/'config/i18n.json').read_text())
        for strings in catalog.values():
            with patch.object(i18n, 'STRINGS', strings):
                for status in ['DNS error', 'TLS error', 'Network error', 'Timeout (connect)',
                               'HTTP 401', 'HTTP 403', 'HTTP 429 retry_after=120']:
                    label = runtime.retry_label(status, 120)
                    self.assertIn('120', label)
                    self.assertNotEqual(label, i18n.tr('apiRetry', s=120))
                    self.assertLessEqual(sum(12 if ord(c)<128 else 22 for c in label), 222)